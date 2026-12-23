from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import Tensor

from emperor.layers._composition.residual.config import ResidualConfig
from emperor.layers._composition.residual.validation import (
    ResidualConnectionValidator,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.layers._state import LayerState


class ResidualState(ABC):
    @abstractmethod
    def fork(self) -> ResidualState:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement branch-local state forking."
        )


class ResidualConnectionAbstract(Module, ABC):
    VALIDATOR = ResidualConnectionValidator

    def __init__(
        self,
        cfg: ResidualConfig,
        overrides: ResidualConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg: ResidualConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.residual_dim: int | None = self.cfg.residual_dim

    def new_state(self, initial_source: Tensor) -> ResidualState | None:
        return None

    def apply_to_layer_state(
        self,
        state: LayerState,
        previous: Tensor,
    ) -> LayerState:
        applied_residual = self(
            state.hidden,
            previous,
            residual_state=state.residual_state,
        )
        state.hidden = applied_residual
        return state

    @abstractmethod
    def forward(
        self,
        current: Tensor,
        previous: Tensor,
        residual_state: ResidualState | None = None,
    ) -> Tensor:
        pass
