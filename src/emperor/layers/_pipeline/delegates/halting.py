from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from emperor.layers._pipeline.delegates.validation import LayerHaltingDelegateValidator
from emperor.layers._state import (
    LayerState,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.halting import (
        AdaptiveComputationTime,
        AdaptiveComputationTimeState,
        HaltingInterface,
        HaltingStateBase,
    )
    from emperor.layers._config import LayerConfig


class LayerHaltingDelegate(Module):
    VALIDATOR = LayerHaltingDelegateValidator

    def __init__(
        self,
        cfg: LayerConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate(self)
        self.config = self.cfg.halting_config
        self.output_dim: int = self.cfg.output_dim

        self.model: HaltingInterface[HaltingStateBase] | None = self.__build_model()
        self.is_terminal = False

    def __build_model(self) -> HaltingInterface[HaltingStateBase] | None:
        model = self._build_from_config(
            self.config,
            input_dim=self.output_dim,
        )
        self.VALIDATOR.validate_built_halting_model_interface(model)
        return cast("HaltingInterface[HaltingStateBase] | None", model)

    def bind_shared(self, model: HaltingInterface[HaltingStateBase]) -> None:
        self.model = model

    def mark_as_terminal_layer(self) -> None:
        self.is_terminal = True

    def should_skip(self, state: LayerState) -> bool:
        if self.model is None or state.halting_state is None:
            return False
        return self.all_items_halted(state.halting_state)

    @staticmethod
    def all_items_halted(halting_state: HaltingStateBase | None) -> bool:
        if halting_state is None or halting_state.halt_mask is None:
            return False
        return bool(halting_state.halt_mask.all().item())

    def update_answer(
        self,
        previous: HaltingStateBase | None,
        output: LayerState,
        final_step: bool,
        *,
        batch_first: bool = True,
    ) -> tuple[HaltingStateBase, Tensor]:
        model = self.model
        assert model is not None
        if getattr(model, "supports_forced_remainder", False):
            padding = getattr(
                output,
                "key_padding_mask",
                getattr(output, "target_key_padding_mask", None),
            )
            valid = None
            if padding is not None:
                valid = ~padding if padding.dtype == torch.bool else ~padding.isneginf()
                if not batch_first and output.hidden.ndim == 3:
                    valid = valid.transpose(0, 1)
            return cast("AdaptiveComputationTime", model).update_halting_state(
                cast("AdaptiveComputationTimeState | None", previous),
                output.hidden,
                final_step=final_step,
                valid=valid,
            )
        return model.update_halting_state(previous, output.hidden)

    def apply_halting(self, state: LayerState) -> LayerState:
        model = self.model
        if model is None:
            return state

        halting_state, halting_output = self.update_answer(
            state.halting_state, state, self.is_terminal
        )
        state.halting_state = halting_state
        if self.is_terminal or self.all_items_halted(halting_state):
            state.hidden, state.loss = self.finalize_accumulation(
                halting_state, state.hidden, state.loss
            )
        else:
            state.hidden = halting_output
        return state

    def finalize_accumulation(
        self,
        halting_state: HaltingStateBase | None,
        hidden: Tensor,
        loss: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        model = self.model
        if model is None or halting_state is None:
            return hidden, loss
        hidden, halting_loss = model.finalize_weighted_accumulation(
            halting_state, hidden
        )
        if halting_loss.ndim:
            from emperor.supervision import SupervisionContext

            task = SupervisionContext.task_state(halting_loss, halting_loss.size(0))
            if task is None:
                return hidden, loss
            halting_loss = task
        auxiliary_loss = LayerState.reduce_auxiliary_loss(halting_loss)
        return hidden, LayerState.sum_losses(loss, auxiliary_loss)
