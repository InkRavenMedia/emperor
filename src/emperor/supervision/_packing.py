"""Batch operations on encoder results, layer state and recurrent history."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, cast

import torch
from torch import Tensor


@dataclass(frozen=True)
class Batch:
    rows: int
    axis: int = 0
    selection: Tensor | slice | None = None

    @classmethod
    def take(
        cls, state: Any, rows: int, selection: Tensor | slice, axis: int = 0
    ) -> Any:
        return cls(rows, axis, selection).map_state((state,))

    @classmethod
    def append(cls, state: Any, rows: int, copies: list[Any], axis: int = 0) -> Any:
        return cls(rows, axis).map_state((state, *copies))

    def map_state(self, values: tuple[Any, ...], name: str = "") -> Any:
        """Preserve scalar losses, counters and shared attention grids exactly once."""
        first = values[0]
        if isinstance(first, Tensor):
            if name in ("attention_mask", "target_attention_mask") and first.ndim == 2:
                return first
            dim = (
                0
                if name.endswith("padding_mask")
                or first.ndim < 2
                or (first.ndim == 2 and not name)
                else self.axis
            )
            if first.ndim > dim and first.size(dim) == self.rows:
                if isinstance(self.selection, Tensor):
                    return first.index_select(dim, self.selection)
                if self.selection is not None:
                    return first[(slice(None),) * dim + (self.selection,)]
                return torch.cat(values, dim)
            return first
        if isinstance(first, (tuple, list)):
            items = [
                self.map_state(tuple(v[i] for v in values))
                for i in range(len(cast("list[Any] | tuple[Any,...]", first)))
            ]
            if isinstance(first, list):
                return items
            return (
                type(values[0])(*items)
                if hasattr(values[0], "_fields")
                else tuple(items)
            )
        if is_dataclass(first) and not isinstance(first, type):
            result = copy(first)
            for field in fields(first):
                if not hasattr(first, field.name) or field.name in (
                    "loss",
                    "auxiliary_losses",
                ):
                    continue
                children = tuple(getattr(v, field.name) for v in values)
                object.__setattr__(
                    result,
                    field.name,
                    self.map_state(children, field.name),
                )
            return result
        return first
