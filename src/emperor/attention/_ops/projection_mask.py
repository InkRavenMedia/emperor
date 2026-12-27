"""Resolve token visibility before a learned projection can save hidden data."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.attention._runtime import MultiHeadAttentionInputs


class ProjectionMask:
    """Per-call hard exclusions on sequence-major rows, before and after projection."""

    def __init__(
        self,
        inputs: MultiHeadAttentionInputs,
        *,
        shared_queries: bool,
        statistic_roles: set[str],
        extra_slots: bool,
        narrow: bool,
    ) -> None:
        padding = inputs.key_padding_mask
        self.source_padding = None if padding is None else padding.isneginf().T
        self.query_padding = self.source_padding if shared_queries else None
        if inputs.query_padding_mask is not None:
            self.query_padding = inputs.query_padding_mask.T
        self.narrow = narrow
        self.statistic_roles = statistic_roles
        # A chunk is blocked whenever any valid member is hidden. Only
        # synthetic bias and zero slots can keep a fully hidden row live.
        self.hidden, empty = self.__visibility(
            inputs.query,
            inputs.attention_mask,
            self.source_padding,
            extra_slots,
        )
        self.inactive = self.query_padding
        # For shared rows with padding alone, an empty source already
        # implies that every query in that example is padded.
        padding_only = shared_queries and inputs.attention_mask is None
        if empty is not None and not padding_only:
            self.inactive = empty if self.inactive is None else self.inactive | empty
        # Static context may have a different length to the placeholders.
        self.dynamic_hidden = (
            None
            if inputs.static_key is not None and inputs.static_value is not None
            else self.hidden
        )
        self.aliased = (
            self.dynamic_hidden
            if not padding_only
            and (inputs.query is inputs.key or inputs.query is inputs.value)
            else None
        )

    @staticmethod
    def __visibility(
        query: Tensor, pair: Tensor | None, padded: Tensor | None, extra_slots: bool
    ) -> tuple[Tensor | None, Tensor | None]:
        length, batch = query.shape[:2]
        if pair is None:
            if padded is None or extra_slots:
                return padded, None
            return padded, padded.all(dim=0).expand(length, batch)
        # A row or column stays live if any head or expert can use it.
        scores = pair.detach().reshape(-1, length, pair.size(-1))
        if padded is not None and not extra_slots:
            if scores.size(0) > 1:
                scores = scores.reshape(batch, -1, length, pair.size(-1)).amax(1)
            blocked = scores.isneginf() | padded.T[:, None, :]
            return blocked.all(dim=1).T, blocked.all(dim=2).T
        columns = scores.amax(dim=1)
        if columns.size(0) > 1:
            columns = columns.reshape(batch, -1, pair.size(-1)).amax(1)
        hidden = columns.isneginf().expand(batch, -1).T
        if extra_slots:
            return hidden if padded is None else hidden | padded, None
        rows = scores.amax(dim=2)
        if rows.size(0) > 1:
            rows = rows.reshape(batch, -1, length).amax(1)
        return hidden, rows.isneginf().expand(batch, -1).T

    @staticmethod
    def __expand(mask: Tensor, tensor: Tensor) -> Tensor:
        return mask.view(*mask.shape, *([1] * (tensor.ndim - 2)))

    def __clean_query(self, query: Tensor, inactive: Tensor | None) -> Tensor:
        # Keep a finite query when its own K/V column is excluded. Its dot
        # products with other keys and their derivatives can still be live.
        discard = None
        if inactive is not None:
            discard = self.__expand(inactive, query)
            if not self.narrow:
                # Preserve legacy full-precision padded reads on ordinary inputs.
                limit = (torch.finfo(query.dtype).max / query.size(-1)) ** 0.5
                discard = discard & ~(query.abs() <= limit)
        # A controller can keep a finite row for its statistics, even if it
        # has no score edges. Non-finite features on that row are still hidden.
        hidden = self.aliased
        if self.inactive is not None and inactive is not self.inactive:
            hidden = self.inactive if hidden is None else hidden | self.inactive
        if hidden is not None:
            invalid = self.__expand(hidden, query) & ~query.isfinite()
            discard = invalid if discard is None else discard | invalid
        return query if discard is None else query.masked_fill(discard, 0)

    def __clean_static(
        self, inputs: MultiHeadAttentionInputs
    ) -> MultiHeadAttentionInputs:
        key, value = inputs.static_key, inputs.static_value
        selected = key if key is not None else value
        if self.hidden is None or selected is None:
            return inputs
        heads = selected.size(0) // self.hidden.size(1)
        mask = self.hidden.T.repeat_interleave(heads, dim=0).unsqueeze(-1)
        return replace(
            inputs,
            static_key=None if key is None else key.masked_fill(mask, 0),
            static_value=None if value is None else value.masked_fill(mask, 0),
        )

    def __clean_source(
        self, tensor: Tensor, hidden: Tensor, keep_active: bool
    ) -> Tensor:
        mask = hidden.unsqueeze(-1)
        if keep_active and hidden is not self.source_padding:
            # Pair masks govern edges. A finite, unpadded source can still
            # contribute its own routing loss or balancing statistics.
            mask = mask & ~tensor.isfinite()
            if self.source_padding is not None:
                mask = mask | self.source_padding.unsqueeze(-1)
        return tensor.masked_fill(mask, 0)

    def before(
        self, inputs: MultiHeadAttentionInputs, *, query_supplies_source: bool
    ) -> MultiHeadAttentionInputs:
        inputs = self.__clean_static(inputs)
        roles = self.statistic_roles
        # The sampler or a child controller may still need the query row
        # even when every outgoing score edge is excluded.
        inactive = (
            self.inactive
            if roles.isdisjoint(("query", "qkv", "score"))
            else self.query_padding
        )
        hidden = self.dynamic_hidden
        if query_supplies_source and inactive is not None and inactive is not hidden:
            # Fused QKV and expert routing need this row for any live K/V.
            # Keep the shared padding mask intact for the row-only fast path.
            inactive = None if hidden is None else inactive & hidden
        query = self.__clean_query(inputs.query, inactive)
        key, value = inputs.key, inputs.value
        if hidden is not None:
            keep_key = "key" in roles or "key_value" in roles
            keep_value = "value" in roles
            key = self.__clean_source(key, hidden, keep_key)
            value = (
                key
                if inputs.key is value and keep_key == keep_value
                else self.__clean_source(value, hidden, keep_value)
            )
        return replace(inputs, query=query, key=key, value=value)

    def after(
        self, projections: MultiHeadAttentionInputs, *, token_queries: bool
    ) -> MultiHeadAttentionInputs:
        # Clear bias and unsafe projected values as well as the raw inputs.
        query, key, value = projections.query, projections.key, projections.value
        if token_queries:
            inactive = (
                self.query_padding if "score" in self.statistic_roles else self.inactive
            )
            query = self.__clean_query(query, inactive)
        if self.dynamic_hidden is not None:
            key = key.masked_fill(self.__expand(self.dynamic_hidden, key), 0)
            value = value.masked_fill(self.__expand(self.dynamic_hidden, value), 0)
        return replace(projections, query=query, key=key, value=value)
