from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from torch import Tensor, nn

if TYPE_CHECKING:
    from emperor.nn import SoftSlotRouting


@dataclass(eq=False)
class SparseAttentionRouting:
    probabilities: Tensor
    indices: Tensor
    skip_mask: Tensor | None
    active_rows: Tensor | None = None

    def restore_rows(self, compact: Tensor, row_count: int) -> Tensor:
        """Restore sequence-major token rows after routing only valid queries."""
        if self.active_rows is None:
            return compact
        restored = compact.new_zeros((row_count, *compact.shape[1:]))
        return restored.index_copy_(0, self.active_rows, compact)


@dataclass(eq=False)
class AttentionProjectionState:
    routing: SparseAttentionRouting | SoftSlotRouting | None = None
    auxiliary_loss: Tensor | None = None
    active_rows: dict[nn.Module, tuple[Tensor, int]] | None = None
    shared_queries: bool = False

    def add_loss(self, loss: Tensor | None) -> None:
        if loss is None:
            return
        if self.auxiliary_loss is None:
            self.auxiliary_loss = loss
        else:
            self.auxiliary_loss = self.auxiliary_loss + loss


@dataclass(frozen=True, eq=False, kw_only=True)
class MultiHeadAttentionInputs:
    query: Tensor
    key: Tensor
    value: Tensor
    key_padding_mask: Tensor | None = None
    attention_mask: Tensor | None = None
    static_key: Tensor | None = None
    static_value: Tensor | None = None
    query_padding_mask: Tensor | None = None
    query_attention_mask: Tensor | None = None
    runtime_layout: AttentionRuntimeLayout | None = None
    merged_attention_mask: Tensor | None = None
    projection_state: AttentionProjectionState = field(
        default_factory=AttentionProjectionState, repr=False
    )


@dataclass(frozen=True)
class AttentionRuntimeLayout:
    batch_size: int
    target_sequence_length: int
    source_sequence_length: int
    input_was_batched: bool = True
    input_was_batch_first: bool = False
    source_extension_count: int = 0

    def branch_count(self, num_heads: int) -> int:
        return self.batch_size * num_heads

    def with_source_extension(self, count: int = 1) -> AttentionRuntimeLayout:
        return replace(
            self,
            source_sequence_length=self.source_sequence_length + count,
            source_extension_count=self.source_extension_count + count,
        )

    @property
    def real_source_sequence_length(self) -> int:
        return self.source_sequence_length - self.source_extension_count


__all__ = [
    "AttentionProjectionState",
    "AttentionRuntimeLayout",
    "SparseAttentionRouting",
    "MultiHeadAttentionInputs",
]
