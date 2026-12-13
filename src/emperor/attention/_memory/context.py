"""Reduce each sequence chunk to one context for the memory generator."""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from emperor.attention._memory.config import AttentionSourceMemoryConfig
from emperor.attention._memory.validation import AttentionSourceMemoryValidator
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    GroupingConfig,
)
from emperor.nn import Module

if TYPE_CHECKING:

    class _GroupedTokens(Protocol):
        @property
        def grouped_members(self) -> Tensor: ...

    class _MemoryGrouper(Protocol):
        def split(self, rows: Tensor, *, sequence_length: int) -> _GroupedTokens: ...

        def summarize(self, members: Tensor, valid_members: Tensor) -> Tensor: ...


class MemoryContext(Module):
    VALIDATOR = AttentionSourceMemoryValidator

    def __init__(self, cfg: AttentionSourceMemoryConfig, embedding_dim: int) -> None:
        super().__init__()
        self.cfg: AttentionSourceMemoryConfig = cfg
        self.VALIDATOR.validate_context_config(self.cfg)
        self.embedding_dim: int = embedding_dim
        self.grouping_config = cast(GroupingConfig, self.cfg.grouping_config)
        self.chunk_size = cast(int, self.grouping_config.chunk_size)
        self.grouper = self.__build_grouper()

    def __build_grouper(self) -> "_MemoryGrouper":
        grouping_config = replace(
            self.grouping_config,
            scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            sequence_length=1,
            input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
            feature_dim=self.embedding_dim,
        )
        return cast("_MemoryGrouper", grouping_config.build())

    def forward(
        self, source: Tensor, skip_mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        sequence_length, batch_size, _ = source.shape
        num_context_chunks = (sequence_length + self.chunk_size - 1) // self.chunk_size
        grouped_tokens = self.__group_source_tokens(source)
        valid_members = self.__group_valid_members(
            source, skip_mask, num_context_chunks
        )
        context_embeddings, valid_context_mask = self.__summarize_valid_chunks(
            grouped_tokens, valid_members
        )
        return (
            context_embeddings.reshape(
                batch_size, num_context_chunks, self.embedding_dim
            ),
            valid_context_mask.reshape(batch_size, num_context_chunks),
        )

    def __group_source_tokens(self, source: Tensor) -> Tensor:
        sequence_length, _, feature_dim = source.shape
        sequence_token_rows = source.transpose(0, 1).reshape(-1, feature_dim)
        context_grouping_plan = self.grouper.split(
            sequence_token_rows, sequence_length=sequence_length
        )
        return context_grouping_plan.grouped_members

    def __group_valid_members(
        self, source: Tensor, skip_mask: Tensor | None, num_context_chunks: int
    ) -> Tensor:
        sequence_length, batch_size, _ = source.shape
        if skip_mask is None:
            valid_token_mask = torch.ones(
                (batch_size, sequence_length), dtype=torch.bool, device=source.device
            )
        else:
            valid_token_mask = (
                skip_mask.reshape(sequence_length, batch_size).transpose(0, 1).bool()
            )
        tail_padding_length = num_context_chunks * self.chunk_size - sequence_length
        if tail_padding_length:
            valid_token_mask = F.pad(
                valid_token_mask, (0, tail_padding_length), value=False
            )
        return valid_token_mask.reshape(
            batch_size * num_context_chunks, self.chunk_size
        )

    def __summarize_valid_chunks(
        self, grouped_tokens: Tensor, valid_members: Tensor
    ) -> tuple[Tensor, Tensor]:
        valid_context_mask = valid_members.any(dim=1)
        context_embeddings = grouped_tokens.new_zeros(
            (grouped_tokens.size(0), self.embedding_dim)
        )
        if valid_context_mask.any():
            context_embeddings[valid_context_mask] = self.grouper.summarize(
                grouped_tokens[valid_context_mask], valid_members[valid_context_mask]
            )
        return context_embeddings, valid_context_mask
