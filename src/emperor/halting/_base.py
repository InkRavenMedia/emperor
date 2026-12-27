import math
from abc import ABC
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.halting._config import HaltingHiddenStateModeOptions
from emperor.halting._interface import HaltingInterface
from emperor.nn import Module

StateT = TypeVar("StateT")


@dataclass
class HaltingStateBase:
    halt_mask: Tensor | None = field(default=None, init=False)
    output_hidden: Tensor = field(init=False, repr=False)
    accumulated_hidden: Tensor = field(init=False, repr=False)
    continuation_probability: Tensor = field(init=False, repr=False)
    valid_mask: Tensor = field(init=False, repr=False)
    advanced_mask: Tensor = field(init=False, repr=False)
    step_indices: Tensor = field(init=False, repr=False)
    raw_ponder_loss: Tensor = field(init=False, repr=False)
    update_bound: int = field(default=0, init=False, repr=False, compare=False)


class HaltingBase(Module, HaltingInterface[StateT], Generic[StateT], ABC):
    _LOG_GRADIENT_SCALE = 1024.0
    hidden_state_mode: HaltingHiddenStateModeOptions
    ponder_cost_weight: float

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def implements_halting_interface(cls) -> bool:
        return (
            issubclass(cls, HaltingInterface)
            and cls.update_halting_state is not HaltingBase.update_halting_state
            and cls.finalize_weighted_accumulation
            is not HaltingBase.finalize_weighted_accumulation
        )

    def update_halting_state(
        self,
        previous_state: StateT | None,
        model_hidden_state: Tensor,
    ) -> tuple[StateT, Tensor]:
        raise NotImplementedError

    def finalize_weighted_accumulation(
        self,
        state: StateT,
        current_hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    @staticmethod
    def _zero_gate_parameters(gate: nn.Module) -> None:
        for parameter in gate.parameters():
            nn.init.zeros_(parameter)

    @staticmethod
    def _log_gate_probabilities(logits: Tensor, depth: int | Tensor = 0) -> Tensor:
        if logits.dtype == torch.float64:
            return F.log_softmax(logits, dim=-1)
        if logits.dtype == torch.float32:
            if isinstance(depth, Tensor):
                depth = int(depth.max().item()) if depth.numel() else 0
            if depth < 1024:
                return F.log_softmax(logits, dim=-1)
        pair = logits.float() if logits.is_mps else logits.double()
        return -F.softplus(pair.flip(-1) - pair)

    def _log_gate_masses(
        self,
        log_gates: Tensor,
        previous_log: Tensor | None = None,
        previous_delta: Tensor | None = None,
        *,
        hidden_dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        masses = log_gates
        if previous_log is not None:
            masses = previous_log.unsqueeze(-1) + log_gates
        if not self._needs_scaled_gradients(hidden_dtype):
            continuation, halt = masses.unbind(-1)
            return continuation, halt, None

        scale = self._LOG_GRADIENT_SCALE
        gap = log_gates.flip(-1) - log_gates
        scaled = -F.softplus(gap * scale, beta=1 / scale)
        saturated = scaled.isneginf() | scaled.eq(0)
        delta = (scaled - scaled.detach()).masked_fill(saturated, 0)
        if previous_delta is not None:
            delta = previous_delta[..., :1] + delta
        elif previous_log is not None:
            initial = previous_log - previous_log.detach()
            delta = (
                initial.masked_fill(previous_log.isneginf(), 0).unsqueeze(-1) * scale
                + delta
            )

        change = (delta / scale).to(masses.dtype)
        continuation, halt = (masses.detach() + change).unbind(-1)
        return continuation, halt, delta

    def _ponder_step_cost(
        self, probability: Tensor, log_probability: Tensor, step: int | Tensor
    ) -> Tensor:
        cost = probability * step
        if self.ponder_cost_weight <= 1:
            return cost
        limits = torch.finfo(probability.dtype)
        safe_step = int(limits.max * (1 - limits.eps) / self.ponder_cost_weight)
        if self.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            safe_step //= 4
        if safe_step >= torch.iinfo(torch.long).max:
            return cost
        if isinstance(step, int) and step <= safe_step:
            return cost

        delta = self.__log_mass_delta(probability, log_probability)
        slope = log_probability.detach().exp() * step
        if self.ponder_cost_weight > limits.max:
            delta = delta.float() if delta.is_mps else delta.double()
            return cost.detach() + slope * delta.expm1()
        stable = cost.detach() + slope * delta.expm1()
        if isinstance(step, int):
            return stable
        return torch.where(step > safe_step, stable, cost)

    @staticmethod
    def __log_mass_delta(probability: Tensor, log_probability: Tensor) -> Tensor:
        return (log_probability - log_probability.detach()).masked_fill(
            probability == 0, 0
        )

    @classmethod
    def weight_hidden(
        cls,
        hidden: Tensor,
        probability: Tensor,
        log_mass_delta: Tensor | None,
        *,
        continuation: bool = False,
        gate_dtype: torch.dtype | None = None,
    ) -> Tensor:
        weight = probability.unsqueeze(-1)
        while weight.dim() < hidden.dim():
            weight = weight.unsqueeze(-1)
        if log_mass_delta is not None:
            weight = weight.detach()
        weighted = weight * hidden
        if (
            weighted.dtype == torch.float64
            and hidden.dtype != torch.float64
            and gate_dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            weighted = weighted.float()
        if log_mass_delta is None:
            return weighted
        delta = log_mass_delta[..., 0 if continuation else 1]
        scale = cls._LOG_GRADIENT_SCALE
        multiplier = (delta / scale).to(weighted.dtype).exp().reshape_as(weight)
        direct = weighted * multiplier

        shifted = F.celu(delta - scale * math.log(2), alpha=scale)
        change = (shifted - shifted.detach()).reshape_as(weight)
        dtype = torch.promote_types(weighted.dtype, shifted.dtype)
        factor = weighted.to(dtype) * (2 / scale)
        scaled = weighted + (factor * change).to(weighted.dtype)
        return torch.where(weighted.abs() <= 1 / scale, direct, scaled)

    def _needs_scaled_gradients(self, hidden_dtype: torch.dtype) -> bool:
        return (
            self.ponder_cost_weight > 1
            and self.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED
            and self.ponder_cost_weight >= math.sqrt(torch.finfo(hidden_dtype).max)
        )

    def _finalize_ponder_cost(
        self,
        state: HaltingStateBase,
        raw_ponder_loss: Tensor,
        accumulation_dtype: torch.dtype,
    ) -> Tensor:
        loss = self._apply_ponder_cost_weight(state, raw_ponder_loss)
        if raw_ponder_loss.dtype != accumulation_dtype:
            state.raw_ponder_loss = state.raw_ponder_loss.to(accumulation_dtype)
            return loss.to(accumulation_dtype)
        return loss

    def _apply_ponder_cost_weight(
        self,
        state: HaltingStateBase,
        raw_ponder_loss: Tensor,
    ) -> Tensor:
        state.raw_ponder_loss = raw_ponder_loss
        return raw_ponder_loss * self.ponder_cost_weight
