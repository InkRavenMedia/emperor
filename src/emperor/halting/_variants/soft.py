from dataclasses import dataclass, field, replace
from itertools import islice
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.halting._base import HaltingBase, HaltingStateBase
from emperor.halting._config import HaltingHiddenStateModeOptions
from emperor.halting._validation import SoftHaltingValidator
from emperor.layers import LayerStackConfig, LayerState

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from emperor.halting._config import HaltingConfig
    from emperor.layers import LayerStack


@dataclass(kw_only=True)
class SoftHaltingState(HaltingStateBase):
    raw_hidden: Tensor
    output_hidden: Tensor
    accumulated_hidden: Tensor
    continuation_probability: Tensor
    halt_mask: Tensor
    valid_mask: Tensor
    step_count: Tensor
    log_continuation: Tensor
    accumulated_ponder_cost: Tensor
    halt_probability: Tensor
    gate_input: Tensor | None
    gate_logits: Tensor | None
    advanced_mask: Tensor
    log_mass_delta: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )


@dataclass(frozen=True, kw_only=True)
class _SoftPreparedStep:
    accumulated_hidden: Tensor
    continuation_probability: Tensor
    halt_mask: Tensor
    valid_mask: Tensor
    step_count: Tensor
    log_continuation: Tensor
    accumulated_ponder_cost: Tensor
    halt_probability: Tensor
    gate_input: Tensor | None
    gate_logits: Tensor | None
    advanced_mask: Tensor
    log_mass_delta: Tensor | None = None

    def masked_gate_diagnostics(self, gate_mask: Tensor) -> "_SoftPreparedStep":
        return replace(
            self,
            gate_input=self.__mask_rows(self.gate_input, gate_mask),
            gate_logits=self.__mask_rows(self.gate_logits, gate_mask),
        )

    @staticmethod
    def __mask_rows(value: Tensor | None, gate_mask: Tensor) -> Tensor | None:
        if value is None:
            return None
        while gate_mask.dim() < value.dim():
            gate_mask = gate_mask.unsqueeze(-1)
        return value.masked_fill(~gate_mask, 0.0)


class SoftHalting(HaltingBase[SoftHaltingState]):
    VALIDATOR = SoftHaltingValidator
    supports_minimum_step_delay = True

    def __init__(
        self,
        cfg: "HaltingConfig | ModelConfig",
        overrides: "HaltingConfig | None" = None,
    ) -> None:
        super().__init__()
        config = getattr(cfg, "halting_config", cfg)
        self.cfg: HaltingConfig = self._override_config(config, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim: int = self.cfg.input_dim
        self.threshold: float = self.cfg.threshold
        self.min_steps: int = self.cfg.min_steps
        self.ponder_cost_weight: float = self.cfg.ponder_cost_weight
        self.dropout_probability: float | None = self.cfg.dropout_probability
        self.hidden_state_mode: HaltingHiddenStateModeOptions = (
            self.cfg.hidden_state_mode
        )
        self.halting_gate_config: LayerStackConfig | None = self.cfg.halting_gate_config

        self._gate = self.__build_gate()
        self.__initialize_output_projection()

    def __build_gate(self) -> nn.Module:
        dropout_probability = (
            0.0 if self.dropout_probability is None else self.dropout_probability
        )
        if self.halting_gate_config is None:
            return nn.Sequential(
                nn.Linear(self.input_dim, self.input_dim, bias=True),
                nn.GELU(),
                nn.Dropout(dropout_probability),
                nn.Linear(self.input_dim, 2, bias=False),
            )
        overrides = type(self.halting_gate_config)(input_dim=self.input_dim)
        return self.halting_gate_config.build(overrides=overrides)

    def __initialize_output_projection(self) -> None:
        if isinstance(self._gate, nn.Sequential):
            nn.init.zeros_(self._gate[-1].weight)
            return
        stack = cast("LayerStack", self._gate)
        self._zero_gate_parameters(stack[-1].model)

    def __compute_gate_logits(self, hidden: Tensor) -> Tensor:
        if isinstance(self._gate, nn.Sequential):
            return self._gate(hidden)

        original_shape = hidden.shape
        flat_hidden = hidden.reshape(-1, original_shape[-1])
        state = LayerState(hidden=flat_hidden)
        stack = cast("LayerStack", self._gate)
        for layer in islice(stack, len(stack) - 1):
            state = layer(state)
        dropout_probability = (
            0.0 if self.dropout_probability is None else self.dropout_probability
        )
        state.hidden = F.dropout(
            state.hidden,
            p=dropout_probability,
            training=self.training,
        )
        logits = stack[-1](state).hidden
        return logits.reshape(*original_shape[:-1], 2)

    def update_halting_state(
        self,
        previous_state: SoftHaltingState | None,
        model_hidden_state: Tensor,
    ) -> tuple[SoftHaltingState, Tensor]:
        self.VALIDATOR.validate_hidden_tensor(
            model_hidden_state,
            self.input_dim,
        )
        update_mask = torch.ones(
            model_hidden_state.shape[:-1],
            dtype=torch.bool,
            device=model_hidden_state.device,
        )
        if previous_state is None:
            prepared = self.__prepare_initial_step(
                model_hidden_state,
                update_mask,
                update_mask,
            )
            state = self.__complete_step(
                prepared,
                None,
                model_hidden_state,
                update_mask,
            )
            return state, state.output_hidden

        self.VALIDATOR.validate_tensor_shape(
            model_hidden_state,
            previous_state.raw_hidden.shape,
            "model_hidden_state",
        )
        DistributedForward.check_conditional(self._gate)
        if self.__next_step_remains_below_minimum(previous_state):
            state = self.__advance_dormant_step(
                previous_state,
                model_hidden_state,
            )
            state.update_bound = previous_state.update_bound + 1
            return state, state.output_hidden

        previously_advanced = previous_state.advanced_mask.bool()
        prepared = self.__prepare_later_step(
            previous_state,
            previous_state.raw_hidden,
            previously_advanced,
        )
        prepared = prepared.masked_gate_diagnostics(previously_advanced)
        computation_mask = ~previously_advanced | (
            prepared.continuation_probability >= (1.0 - self.threshold)
        )
        candidate = self.__preserve_uncomputed_hidden(
            model_hidden_state,
            previous_state.raw_hidden,
            computation_mask,
        )
        state = self.__complete_step(
            prepared,
            previous_state,
            candidate,
            update_mask,
        )
        state.update_bound = previous_state.update_bound + 1
        return state, state.output_hidden

    def __next_step_remains_below_minimum(
        self,
        previous_state: SoftHaltingState,
    ) -> bool:
        accumulation_start_index = self.min_steps - 1
        if not previous_state.step_count.numel():
            return True
        if accumulation_start_index <= 1:
            return False
        next_step_count = previous_state.step_count + 1
        return bool((next_step_count < accumulation_start_index).all().item())

    @staticmethod
    def __advance_dormant_step(
        previous_state: SoftHaltingState,
        model_hidden_state: Tensor,
    ) -> SoftHaltingState:
        return replace(
            previous_state,
            raw_hidden=model_hidden_state,
            output_hidden=model_hidden_state,
            step_count=previous_state.step_count + 1,
            gate_input=None,
            gate_logits=None,
        )

    def __prepare_initial_step(
        self,
        raw_hidden: Tensor,
        valid_mask: Tensor,
        update_mask: Tensor,
    ) -> _SoftPreparedStep:
        leading_shape = raw_hidden.shape[:-1]
        count_dtype = (
            torch.long
            if raw_hidden.dtype in (torch.float16, torch.bfloat16)
            else raw_hidden.dtype
        )
        return _SoftPreparedStep(
            accumulated_hidden=torch.zeros_like(raw_hidden),
            continuation_probability=valid_mask.to(raw_hidden.dtype),
            halt_mask=torch.zeros_like(valid_mask),
            valid_mask=valid_mask,
            step_count=raw_hidden.new_zeros(leading_shape, dtype=count_dtype),
            log_continuation=raw_hidden.new_zeros(leading_shape),
            accumulated_ponder_cost=raw_hidden.new_zeros(leading_shape),
            halt_probability=raw_hidden.new_zeros(leading_shape),
            gate_input=None,
            gate_logits=None,
            advanced_mask=update_mask,
        )

    def __prepare_later_step(
        self,
        previous_state: SoftHaltingState,
        raw_hidden: Tensor,
        update_mask: Tensor,
    ) -> _SoftPreparedStep:
        logits = self.__compute_gate_logits(raw_hidden)
        depth = (
            previous_state.step_count if logits.is_cpu else previous_state.update_bound
        )
        gate_logits = self._log_gate_probabilities(logits, depth)
        candidate_log_continuation, log_halt_probability, delta = self._log_gate_masses(
            gate_logits,
            previous_state.log_continuation,
            previous_state.log_mass_delta,
            hidden_dtype=raw_hidden.dtype,
        )
        if delta is not None:
            previous_delta = previous_state.log_mass_delta
            delta = torch.where(
                update_mask.unsqueeze(-1),
                delta,
                0 if previous_delta is None else previous_delta,
            )
        halt_probability = log_halt_probability.exp().masked_fill(~update_mask, 0.0)
        log_continuation = torch.where(
            update_mask,
            candidate_log_continuation,
            previous_state.log_continuation,
        )
        remaining = log_continuation.exp()
        continuation_probability = remaining.masked_fill(
            remaining < (1.0 - self.threshold), 0.0
        )
        continuation_probability = torch.where(
            update_mask,
            continuation_probability,
            previous_state.continuation_probability,
        ).contiguous()
        updated_step_count = torch.where(
            update_mask,
            previous_state.step_count + 1,
            previous_state.step_count,
        )
        optional_previous_step_index = (
            previous_state.step_count - (self.min_steps - 1)
        ).clamp_min(0)
        accumulated_hidden = previous_state.accumulated_hidden + self.weight_hidden(
            raw_hidden, halt_probability, delta, gate_dtype=logits.dtype
        )
        step_cost = self._ponder_step_cost(
            halt_probability, log_halt_probability, optional_previous_step_index
        )
        return _SoftPreparedStep(
            accumulated_hidden=accumulated_hidden,
            continuation_probability=continuation_probability,
            halt_mask=(
                previous_state.halt_mask
                | (update_mask & (continuation_probability < (1.0 - self.threshold)))
            ),
            valid_mask=previous_state.valid_mask,
            step_count=updated_step_count,
            log_continuation=log_continuation,
            log_mass_delta=delta,
            accumulated_ponder_cost=previous_state.accumulated_ponder_cost + step_cost,
            halt_probability=halt_probability,
            gate_input=raw_hidden,
            gate_logits=gate_logits.to(logits.dtype),
            advanced_mask=previous_state.advanced_mask | update_mask,
        )

    def __complete_step(
        self,
        prepared: _SoftPreparedStep,
        previous_state: SoftHaltingState | None,
        candidate: Tensor,
        update_mask: Tensor,
    ) -> SoftHaltingState:
        if previous_state is None:
            output_hidden = candidate
        else:
            blended_hidden = (
                prepared.accumulated_hidden
                + self.weight_hidden(
                    candidate,
                    prepared.continuation_probability,
                    prepared.log_mass_delta,
                    continuation=True,
                    gate_dtype=prepared.gate_logits.dtype
                    if prepared.gate_logits is not None
                    else None,
                )
            ).type_as(previous_state.output_hidden)
            frozen_mask = prepared.continuation_probability < (1.0 - self.threshold)
            output_hidden = torch.where(
                frozen_mask.unsqueeze(-1),
                previous_state.output_hidden,
                blended_hidden,
            )
            output_hidden = torch.where(
                update_mask.unsqueeze(-1),
                output_hidden,
                previous_state.output_hidden,
            )
        state = SoftHaltingState(
            raw_hidden=candidate,
            output_hidden=output_hidden,
            accumulated_hidden=prepared.accumulated_hidden,
            continuation_probability=prepared.continuation_probability,
            halt_mask=prepared.halt_mask,
            valid_mask=prepared.valid_mask,
            step_count=prepared.step_count,
            log_continuation=prepared.log_continuation,
            accumulated_ponder_cost=prepared.accumulated_ponder_cost,
            halt_probability=prepared.halt_probability,
            gate_input=prepared.gate_input,
            gate_logits=prepared.gate_logits,
            advanced_mask=prepared.advanced_mask,
        )

        if prepared.log_mass_delta is not None:
            state.log_mass_delta = prepared.log_mass_delta
        return state

    def finalize_weighted_accumulation(
        self,
        state: SoftHaltingState,
        current_hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_hidden_tensor(
            current_hidden,
            self.input_dim,
            "current_hidden",
        )
        self.VALIDATOR.validate_tensor_shape(
            current_hidden,
            state.raw_hidden.shape,
            "current_hidden",
        )
        valid_weight = state.valid_mask & state.advanced_mask
        from emperor.supervision import SupervisionContext

        groups = SupervisionContext.groups_for(valid_weight.size(0))
        if groups is not None:
            valid_weight = valid_weight & (groups == 0).reshape(
                -1, *([1] * (valid_weight.ndim - 1))
            )
        optional_step_count = (state.step_count - (self.min_steps - 1)).clamp_min(0)
        remaining_cost = self._ponder_step_cost(
            state.continuation_probability,
            state.log_continuation,
            optional_step_count,
        )
        loss_by_position = (
            state.accumulated_ponder_cost + remaining_cost
        ) * valid_weight
        count = valid_weight.sum().clamp_min(1)
        raw_ponder_loss = loss_by_position.sum() / count
        if loss_by_position.dtype == torch.float16:
            wide_mean = loss_by_position.sum(dtype=torch.float32) / count
            raw_ponder_loss = torch.where(
                raw_ponder_loss.isfinite(), raw_ponder_loss, wide_mean.half()
            )
        accumulation_dtype = state.output_hidden.dtype
        if state.gate_logits is not None:
            accumulation_dtype = torch.promote_types(
                accumulation_dtype, state.gate_logits.dtype
            )
        return state.output_hidden, self._finalize_ponder_cost(
            state, raw_ponder_loss, accumulation_dtype
        )

    @staticmethod
    def __preserve_uncomputed_hidden(
        candidate: Tensor,
        previous_hidden: Tensor,
        computation_mask: Tensor,
    ) -> Tensor:
        return torch.where(
            computation_mask.unsqueeze(-1),
            candidate,
            previous_hidden,
        )
