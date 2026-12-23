from typing import Protocol, TypeVar, runtime_checkable

from torch import Tensor

StateT = TypeVar("StateT")


@runtime_checkable
class HaltingInterface(Protocol[StateT]):
    def update_halting_state(  # pragma: no cover
        self,
        previous_state: StateT | None,
        model_hidden_state: Tensor,
    ) -> tuple[StateT, Tensor]: ...

    def finalize_weighted_accumulation(  # pragma: no cover
        self,
        state: StateT,
        current_hidden: Tensor,
    ) -> tuple[Tensor, Tensor]: ...
