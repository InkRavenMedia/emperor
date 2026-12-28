from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Protocol

    class _BorrowedTensor(Protocol):
        def matches_saved_bytes(self) -> bool: ...


class RecurrentRuntimeValidator:
    @staticmethod
    def validate_repeatable_map(unchanged: bool) -> None:
        if not unchanged:
            raise ValueError(
                "A repeatable map cannot draw random values or modify registered buffers during a probe."
            )

    @staticmethod
    def validate_checkpoint_scalar(value: object) -> None:
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise TypeError(
                f"Unsupported recurrent checkpoint setting {type(value).__name__}."
            )

    @staticmethod
    def validate_borrowed_context(borrowed: Mapping[str, _BorrowedTensor]) -> None:
        for name, saved in borrowed.items():
            if not saved.matches_saved_bytes():
                raise ValueError(f"Recurrent transition modified {name} in place.")

    @staticmethod
    def validate_branched_handoff(plan: object) -> None:
        from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
            RecurrentSmoothHandoffExecutionPlan,
        )

        if not isinstance(plan, RecurrentSmoothHandoffExecutionPlan):
            raise ValueError(
                "a depth handoff requires a transitioning iteration schedule"
            )
