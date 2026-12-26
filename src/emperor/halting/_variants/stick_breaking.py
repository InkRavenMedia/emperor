from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.halting._base import HaltingBase, HaltingStateBase
from emperor.halting._config import HaltingHiddenStateModeOptions
from emperor.halting._validation import StickBreakingValidator
from emperor.layers import Layer, LayerStack, LayerStackConfig

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from emperor.halting._config import HaltingConfig


@dataclass
class StickBreakingState(HaltingStateBase):
    halt_mask: Tensor = field(
        metadata={
            "help": (
                "Boolean mask indicating which tokens have accumulated enough "
                "halt probability to stop computing"
            )
        },
    )
    log_continuation: Tensor = field(
        metadata={
            "help": (
                "Log of the remaining stick length after all breaks so far; "
                "the cumulative log probability of not yet having halted"
            )
        },
    )
    accumulated_hidden: Tensor = field(
        metadata={
            "help": (
                "Weighted sum of hidden states accumulated so far, where each "
                "step contributes proportionally to its halt probability"
            )
        },
    )
    output_hidden: Tensor = field(
        metadata={
            "help": (
                "Hidden state returned by the halting mechanism after applying "
                "its hidden-state mode and halted-position masking"
            )
        },
    )
    accumulated_halt_probabilities: Tensor = field(
        metadata={
            "help": (
                "Total halt probability spent across all steps so far; halting "
                "is triggered when this exceeds the threshold"
            )
        },
    )
    step_count: int | Tensor = field(
        metadata={
            "help": (
                "Current step index, used to compute the expected number of "
                "steps for regularisation"
            )
        },
    )
    accumulated_ponder_cost: Tensor = field(
        metadata={
            "help": (
                "Running sum of halt_prob * step across all steps; used to "
                "compute the expected computation depth"
            )
        },
    )
    step_mass: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    log_mass_delta: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    gate_dtype: torch.dtype | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def hidden_dtype(self, hidden: Tensor) -> torch.dtype:
        return torch.promote_types(hidden.dtype, self.gate_dtype or hidden.dtype)


class StickBreaking(HaltingBase[StickBreakingState]):
    VALIDATOR = StickBreakingValidator
    supports_minimum_step_delay = True

    def __init__(
        self,
        cfg: "HaltingConfig | ModelConfig",
        overrides: "HaltingConfig | None" = None,
    ):
        super().__init__()
        config = getattr(cfg, "halting_config", cfg)
        self.cfg: HaltingConfig = self._override_config(config, overrides)
        self.VALIDATOR.validate(self)

        self.input_dim: int = self.cfg.input_dim
        self.threshold: float = self.cfg.threshold
        self.min_steps: int = self.cfg.min_steps
        self.ponder_cost_weight: float = self.cfg.ponder_cost_weight
        self.halting_gate_config: LayerStackConfig = self.cfg.halting_gate_config
        self.hidden_state_mode: HaltingHiddenStateModeOptions = (
            self.cfg.hidden_state_mode
        )

        self.halting_gate_model = self.__build_halting_gate_model()
        self.__init_gate_weights()

    def __build_halting_gate_model(self) -> "Layer | LayerStack":
        override = type(self.halting_gate_config)(input_dim=self.input_dim)
        return self.halting_gate_config.build(overrides=override)

    def __init_gate_weights(self) -> None:
        output_layer = (
            self.halting_gate_model[-1]
            if isinstance(self.halting_gate_model, LayerStack)
            else self.halting_gate_model
        )
        self._zero_gate_parameters(output_layer.model)

    def update_halting_state(
        self,
        previous_state: StickBreakingState | None,
        model_hidden_state: Tensor,
    ) -> tuple[StickBreakingState, Tensor]:
        self.VALIDATOR.validate_hidden_tensor(
            model_hidden_state,
            self.input_dim,
        )
        if previous_state is None:
            state = self.__initialize_first_step(model_hidden_state)
        else:
            state = self.__advance_step(previous_state, model_hidden_state)
            state.update_bound = previous_state.update_bound + 1
        return state, state.output_hidden

    def __initialize_first_step(
        self,
        model_hidden_state: Tensor,
    ) -> StickBreakingState:
        if self.min_steps > 1:
            return self.__dormant_state(model_hidden_state, step_count=0)
        return self.__init_state(
            self.__compute_gate_logits(model_hidden_state),
            model_hidden_state,
            step_count=0,
        )

    def __advance_step(
        self,
        previous_state: StickBreakingState,
        model_hidden_state: Tensor,
    ) -> StickBreakingState:
        if self.min_steps == 1:
            return self.__update_state(
                previous_state,
                self.__compute_gate_logits(model_hidden_state),
                model_hidden_state,
            )

        updated_step_count = previous_state.step_count + 1
        accumulation_start_index = self.min_steps - 1
        if isinstance(updated_step_count, Tensor):
            return self.__advance_row_steps(
                previous_state, model_hidden_state, updated_step_count
            )
        if updated_step_count < accumulation_start_index:
            return self.__dormant_state(
                model_hidden_state,
                step_count=updated_step_count,
            )

        gate_logits = self.__compute_gate_logits(model_hidden_state)
        if previous_state.step_count < accumulation_start_index:
            return self.__init_state(
                gate_logits,
                model_hidden_state,
                step_count=updated_step_count,
            )
        return self.__update_state(
            previous_state,
            gate_logits,
            model_hidden_state,
        )

    def __advance_row_steps(
        self,
        previous_state: StickBreakingState,
        model_hidden_state: Tensor,
        updated_step_count: Tensor,
    ) -> StickBreakingState:
        # With one counter per row, a rank may skip the entire gate.
        DistributedForward.check_conditional(self.halting_gate_model)
        eligible_mask = updated_step_count >= self.min_steps - 1
        dormant_state = self.__dormant_state(
            model_hidden_state, step_count=updated_step_count
        )
        if not bool(eligible_mask.any().item()):
            return dormant_state
        updated_state = self.__update_state(
            previous_state,
            self.__compute_gate_logits(model_hidden_state),
            model_hidden_state,
        )
        if updated_state.log_mass_delta is not None:
            dormant_state.log_mass_delta = torch.zeros_like(
                updated_state.log_mass_delta
            )
        for name, updated_value in vars(updated_state).items():
            if not isinstance(updated_value, Tensor):
                continue
            row_mask = eligible_mask
            while row_mask.dim() < updated_value.dim():
                row_mask = row_mask.unsqueeze(-1)
            setattr(
                updated_state,
                name,
                torch.where(row_mask, updated_value, getattr(dormant_state, name)),
            )
        return updated_state

    @staticmethod
    def __dormant_state(
        model_hidden_state: Tensor,
        *,
        step_count: int | Tensor,
    ) -> StickBreakingState:
        leading_zeros = model_hidden_state.new_zeros(model_hidden_state.shape[:-1])
        state = StickBreakingState(
            halt_mask=leading_zeros.bool(),
            log_continuation=leading_zeros,
            accumulated_hidden=torch.zeros_like(model_hidden_state),
            output_hidden=model_hidden_state,
            accumulated_halt_probabilities=leading_zeros,
            step_count=step_count,
            accumulated_ponder_cost=model_hidden_state.new_zeros(()),
        )
        state.step_mass = leading_zeros
        return state

    def __compute_gate_logits(self, hidden_state: Tensor) -> Tensor:
        original_shape = hidden_state.shape
        flat = hidden_state.reshape(-1, original_shape[-1])
        logits = self.halting_gate_model.forward_hidden(flat)
        logits = logits.reshape(*original_shape[:-1], 2)
        if self.training:
            logits = logits + torch.randn_like(logits)
        return logits

    def __init_state(
        self,
        gate_logits: Tensor,
        model_hidden_state: Tensor,
        *,
        step_count: int,
    ) -> StickBreakingState:
        log_continuation, log_halting, delta = self._log_gate_masses(
            self._log_gate_probabilities(gate_logits),
            hidden_dtype=model_hidden_state.dtype,
        )
        halting_probability = torch.exp(log_halting)
        halt_mask = halting_probability >= self.threshold
        weighted_hidden = self.weight_hidden(
            model_hidden_state, halting_probability, delta, gate_dtype=gate_logits.dtype
        )
        output_hidden = self.__output_hidden_for_mode(
            weighted_hidden, model_hidden_state, gate_logits.dtype
        )
        state = StickBreakingState(
            halt_mask=halt_mask,
            log_continuation=log_continuation,
            accumulated_hidden=weighted_hidden,
            output_hidden=output_hidden,
            accumulated_halt_probabilities=halting_probability,
            step_count=step_count,
            accumulated_ponder_cost=model_hidden_state.new_zeros(()),
        )
        state.step_mass = halting_probability
        state.gate_dtype = gate_logits.dtype
        if delta is not None:
            state.log_mass_delta = delta
        return state

    def __update_state(
        self,
        previous_state: StickBreakingState,
        gate_logits: Tensor,
        model_hidden_state: Tensor,
    ) -> StickBreakingState:
        updated_step_count = previous_state.step_count + 1
        depth = (
            previous_state.step_count
            if gate_logits.is_cpu
            else previous_state.update_bound
        )
        log_continuation, log_halting, delta = self._log_gate_masses(
            self._log_gate_probabilities(gate_logits, depth),
            previous_state.log_continuation,
            previous_state.log_mass_delta,
            hidden_dtype=model_hidden_state.dtype,
        )
        halting_probability = log_halting.exp().masked_fill(previous_state.halt_mask, 0)
        accumulated_halting_probability = (
            previous_state.accumulated_halt_probabilities + halting_probability
        )
        halt_mask = accumulated_halting_probability >= self.threshold
        weighted_hidden = self.weight_hidden(
            model_hidden_state, halting_probability, delta, gate_dtype=gate_logits.dtype
        )
        updated_accumulated_hidden = previous_state.accumulated_hidden + weighted_hidden
        output_hidden = self.__output_hidden_for_mode(
            updated_accumulated_hidden, model_hidden_state, gate_logits.dtype
        )
        output_hidden = self.__preserve_previous_output_hidden(
            previous_state.output_hidden,
            output_hidden,
            previous_state.halt_mask,
        )
        optional_step_index = updated_step_count - (self.min_steps - 1)
        step_contribution = self._ponder_step_cost(
            halting_probability, log_halting, optional_step_index
        )
        updated_accumulated_ponder_cost = (
            previous_state.accumulated_ponder_cost + step_contribution
        )
        state = StickBreakingState(
            halt_mask=halt_mask,
            log_continuation=log_continuation,
            accumulated_hidden=updated_accumulated_hidden,
            output_hidden=output_hidden,
            accumulated_halt_probabilities=accumulated_halting_probability,
            step_count=updated_step_count,
            accumulated_ponder_cost=updated_accumulated_ponder_cost,
        )
        state.step_mass = halting_probability
        state.gate_dtype = gate_logits.dtype
        if delta is not None:
            state.log_mass_delta = delta
        return state

    def __output_hidden_for_mode(
        self,
        accumulated_hidden: Tensor,
        model_hidden_state: Tensor,
        gate_dtype: torch.dtype,
    ) -> Tensor:
        if self.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            return accumulated_hidden.to(
                torch.promote_types(model_hidden_state.dtype, gate_dtype)
            )
        return model_hidden_state

    def __preserve_previous_output_hidden(
        self,
        previous_output_hidden: Tensor,
        candidate_output_hidden: Tensor,
        halt_mask: Tensor,
    ) -> Tensor:
        while halt_mask.dim() < candidate_output_hidden.dim():
            halt_mask = halt_mask.unsqueeze(-1)
        return torch.where(halt_mask, previous_output_hidden, candidate_output_hidden)

    def finalize_weighted_accumulation(
        self,
        state: StickBreakingState,
        current_hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_hidden_tensor(
            current_hidden,
            self.input_dim,
            "current_hidden",
        )
        self.VALIDATOR.validate_tensor_shape(
            current_hidden,
            state.accumulated_hidden.shape,
            "current_hidden",
        )
        remaining_probabilities = 1 - state.accumulated_halt_probabilities
        remaining_probabilities = remaining_probabilities.masked_fill(
            state.halt_mask, 0.0
        )
        weighted_remaining_hidden = self.weight_hidden(
            current_hidden, remaining_probabilities, None, gate_dtype=state.gate_dtype
        )
        soft_halted_hidden = (state.accumulated_hidden + weighted_remaining_hidden).to(
            state.hidden_dtype(current_hidden)
        )
        next_optional_step_index = state.step_count - (self.min_steps - 1) + 1
        if isinstance(next_optional_step_index, Tensor):
            next_optional_step_index = next_optional_step_index.clamp_min(0)
        else:
            next_optional_step_index = max(0, next_optional_step_index)
        remaining_step_contribution = self._ponder_step_cost(
            remaining_probabilities, state.log_continuation, next_optional_step_index
        )
        raw_ponder_loss = state.accumulated_ponder_cost + remaining_step_contribution
        # With row-aligned steps the initial cost shares the hidden dtype.
        # A scalar initial cost instead adopts the gate dtype under autocast.
        accumulation_dtype = (
            state.hidden_dtype(state.output_hidden)
            if isinstance(state.step_count, Tensor)
            else state.gate_dtype or remaining_probabilities.dtype
        )
        if isinstance(state.step_count, Tensor):
            # Keep each row representable until the route averages live beams.
            loss = self._apply_ponder_cost_weight(state, raw_ponder_loss)
            return soft_halted_hidden, loss.to(accumulation_dtype)
        return soft_halted_hidden, self._finalize_ponder_cost(
            state, raw_ponder_loss, accumulation_dtype
        )
