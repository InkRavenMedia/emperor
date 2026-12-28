from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class LocalValidator:
    @staticmethod
    def validate_projection(hidden: Tensor, size: int, selected: Tensor | None) -> None:
        if hidden.size(0) != (size if selected is None else selected.numel()):
            raise ValueError(
                "This projection changed row identities. Select the enclosing aligned block."
            )

    @staticmethod
    def validate_layout(hidden: Tensor, count: int, path: str) -> None:
        if hidden.ndim != 3 or hidden.shape[0] != count:
            raise ValueError(
                f"{path} requires batch-first hidden states for local supervision."
            )

    @staticmethod
    def validate_recurrence(state: object, fields: tuple[str, ...], path: str) -> None:
        if not fields or not all(hasattr(state, name) for name in fields):
            raise ValueError(f"{path} does not expose a maskable recurrent input.")

    @staticmethod
    def validate_slot_layout(hidden: Tensor, sequence_first: bool) -> None:
        if sequence_first or hidden.ndim != 3:
            raise ValueError(
                "Slot guidance requires batch-first, batched compressed tokens."
            )

    @staticmethod
    def validate_owner(owner: object) -> None:
        from torch import nn

        if not isinstance(owner, nn.Module):
            raise ValueError("A local replay requires a module-owned block.")
