from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any, Self, cast

import torch
from torch import Tensor

from emperor.monitoring import MonitorMethodBindings
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.halting._base import HaltingBase, HaltingStateBase


class HaltingUsageTracker(Module):
    _DYNAMIC_BUFFER_NAMES = ("last_survival", "last_ponder_cost")
    last_step_count: Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("last_survival", torch.zeros(0))
        self.register_buffer("last_ponder_cost_mean", torch.zeros(()))
        self.register_buffer("last_ponder_cost_std", torch.zeros(()))
        self.register_buffer("last_ponder_cost", torch.zeros(0))
        count_dtype = torch.promote_types(torch.get_default_dtype(), torch.float32)
        self.register_buffer("last_step_count", torch.zeros((), dtype=count_dtype))
        self.register_buffer("last_halted_fraction", torch.zeros(()))
        self.register_buffer("last_accumulated_halt_prob_mean", torch.zeros(()))
        self.register_buffer("last_remaining_mass_mean", torch.zeros(()))
        self.register_buffer("last_ponder_loss", torch.zeros(()))
        self.register_buffer(
            "last_raw_ponder_loss",
            torch.zeros(()),
            persistent=False,
        )
        self.register_buffer(
            "last_effective_ponder_loss",
            torch.zeros(()),
            persistent=False,
        )
        self._survival_stage: list[HaltingStateBase] = []

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        # A model-wide cast can round a completed count before the next forward.
        count = self.last_step_count
        # PyTorch leaves the transform argument untyped in the base method.
        cast(Self, super())._apply(fn, recurse)
        if self.last_step_count.dtype in (torch.float16, torch.bfloat16):
            self.last_step_count = count.to(
                device=self.last_step_count.device, dtype=torch.float32
            )
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        for buffer_name in self._DYNAMIC_BUFFER_NAMES:
            saved_buffer = state_dict.get(f"{prefix}{buffer_name}")
            current_buffer = getattr(self, buffer_name)
            if (
                isinstance(saved_buffer, Tensor)
                and saved_buffer.shape != current_buffer.shape
            ):
                setattr(
                    self,
                    buffer_name,
                    current_buffer.new_empty(saved_buffer.shape),
                )
        count_name = f"{prefix}last_step_count"
        count = state_dict.get(count_name)
        if isinstance(count, Tensor) and count.dtype in (torch.float16, torch.bfloat16):
            # Older checkpoints saved a rounded scalar but one survival per step.
            survival = state_dict.get(f"{prefix}last_survival")
            restored = count.float()
            if count.ndim == 0 and isinstance(survival, Tensor) and survival.ndim == 1:
                depth = restored.new_full((), survival.numel())
                restored = torch.where(count == depth.to(count), depth, restored)
            state_dict[count_name] = restored
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def begin_forward(self) -> None:
        self._survival_stage = []

    def record_step(self, halting_state: "HaltingStateBase") -> None:
        self._survival_stage.append(halting_state)

    def record_final(
        self,
        ponder_loss: Tensor | None,
        halting_state: "HaltingStateBase",
    ) -> None:
        self.last_step_count.fill_(float(len(self._survival_stage)))
        try:
            self.__commit_survival()
            self.__record_final_scalars(ponder_loss, halting_state)
        finally:
            self._survival_stage = []

    def __compute_alive_fraction(self, halting_state: "HaltingStateBase") -> Tensor:
        halt_mask = halting_state.halt_mask
        valid_mask = getattr(halting_state, "valid_mask", None)
        if valid_mask is not None:
            valid_count = valid_mask.sum()
            if not bool(valid_count.item()):
                reference = getattr(
                    halting_state,
                    "continuation_probability",
                    self.last_survival,
                )
                return reference.detach().new_zeros(())
            if halt_mask is not None:
                alive = valid_mask & ~halt_mask
                return (alive.float().sum() / valid_count).detach()
        if halt_mask is not None:
            return (~halt_mask).float().mean().detach()
        continuation = getattr(halting_state, "continuation_probability", None)
        if continuation is not None:
            return continuation.detach().float().clamp(0.0, 1.0).mean()
        return self.last_survival.new_ones(())

    def __commit_survival(self) -> None:
        if self._survival_stage:
            self.last_survival = torch.stack(
                [
                    self.__compute_alive_fraction(state)
                    .to(self.last_survival)
                    .reshape(())
                    for state in self._survival_stage
                ]
            )
        else:
            self.last_survival = self.last_survival.new_zeros(0)

    def __record_final_scalars(
        self,
        ponder_loss: Tensor | None,
        halting_state: "HaltingStateBase",
    ) -> None:
        self.__clear_optional_final_metrics()

        valid_mask = getattr(halting_state, "valid_mask", None)
        ponder_cost = getattr(halting_state, "accumulated_ponder_cost", None)
        if ponder_cost is not None:
            cost = ponder_cost.detach().float()
            if valid_mask is not None and cost.dim() > 0:
                cost = cost[valid_mask]
            else:
                cost = cost.reshape(-1)
            self.last_ponder_cost = cost.reshape(-1)
            if cost.numel() > 0:
                self.last_ponder_cost_mean.copy_(cost.mean())
                self.last_ponder_cost_std.copy_(cost.std(unbiased=False))
            else:
                self.last_ponder_cost_mean.zero_()
                self.last_ponder_cost_std.zero_()

        halt_mask = halting_state.halt_mask
        if halt_mask is not None:
            if valid_mask is None:
                self.last_halted_fraction.copy_(halt_mask.float().mean())
            else:
                valid_count = valid_mask.sum()
                if bool(valid_count.item()):
                    halted_count = (halt_mask & valid_mask).sum()
                    self.last_halted_fraction.copy_(halted_count / valid_count)
                else:
                    self.last_halted_fraction.zero_()

        accumulated = getattr(halting_state, "accumulated_halt_probabilities", None)
        if accumulated is None:
            log_continuation = getattr(halting_state, "log_continuation", None)
            if isinstance(log_continuation, Tensor):
                accumulated = 1.0 - log_continuation.exp()
        if accumulated is not None:
            acc = accumulated.detach().float()
            selected_halt_mask = halt_mask
            if valid_mask is not None:
                acc = acc[valid_mask]
                if halt_mask is not None:
                    selected_halt_mask = halt_mask[valid_mask]
            if acc.numel() == 0:
                self.last_accumulated_halt_prob_mean.zero_()
                self.last_remaining_mass_mean.zero_()
            else:
                self.last_accumulated_halt_prob_mean.copy_(acc.mean())
                remaining = 1.0 - acc
                if selected_halt_mask is not None:
                    remaining = remaining.masked_fill(selected_halt_mask, 0.0)
                self.last_remaining_mass_mean.copy_(remaining.mean())

        if ponder_loss is not None:
            effective_ponder_loss = self.__reduce_observed_ponder_loss(
                ponder_loss,
                valid_mask,
            )
            self.last_ponder_loss.copy_(effective_ponder_loss)
            self.last_effective_ponder_loss.copy_(effective_ponder_loss)
            raw_ponder_loss = getattr(
                halting_state,
                "raw_ponder_loss",
                ponder_loss,
            )
            self.last_raw_ponder_loss.copy_(
                self.__reduce_observed_ponder_loss(
                    raw_ponder_loss,
                    valid_mask,
                )
            )

    @staticmethod
    def __reduce_observed_ponder_loss(
        ponder_loss: Tensor,
        valid_mask: Tensor | None,
    ) -> Tensor:
        observed_ponder_loss = ponder_loss.detach().float()
        if (
            isinstance(valid_mask, Tensor)
            and observed_ponder_loss.dim() > 0
            and observed_ponder_loss.shape[0] == valid_mask.shape[0]
            and valid_mask.dim() <= observed_ponder_loss.dim()
        ):
            selected_mask = valid_mask.bool()
            while selected_mask.dim() < observed_ponder_loss.dim():
                selected_mask = selected_mask.unsqueeze(-1)
            if all(
                selected_size in (1, observed_size)
                for selected_size, observed_size in zip(
                    selected_mask.shape,
                    observed_ponder_loss.shape,
                    strict=True,
                )
            ):
                selected_mask = selected_mask.expand_as(observed_ponder_loss)
                selected_count = selected_mask.sum().clamp_min(1)
                observed_ponder_loss = (
                    observed_ponder_loss.masked_fill(
                        ~selected_mask,
                        0.0,
                    ).sum()
                    / selected_count
                )
        return observed_ponder_loss.mean()

    def __clear_optional_final_metrics(self) -> None:
        self.last_ponder_cost = self.last_ponder_cost.new_zeros(0)
        self.last_ponder_cost_mean.zero_()
        self.last_ponder_cost_std.zero_()
        self.last_halted_fraction.zero_()
        self.last_accumulated_halt_prob_mean.zero_()
        self.last_remaining_mass_mean.zero_()
        self.last_ponder_loss.zero_()
        self.last_raw_ponder_loss.zero_()
        self.last_effective_ponder_loss.zero_()

    def reset(self) -> None:
        self.last_survival = self.last_survival.new_zeros(0)
        self.last_ponder_cost = self.last_ponder_cost.new_zeros(0)
        self.last_ponder_cost_mean.zero_()
        self.last_ponder_cost_std.zero_()
        self.last_step_count.zero_()
        self.last_halted_fraction.zero_()
        self.last_accumulated_halt_prob_mean.zero_()
        self.last_remaining_mass_mean.zero_()
        self.last_ponder_loss.zero_()
        self.last_raw_ponder_loss.zero_()
        self.last_effective_ponder_loss.zero_()
        self._survival_stage = []


@dataclass
class _HandoffObservation:
    tracker: HaltingUsageTracker
    steps: list["HaltingStateBase"] = field(default_factory=list)
    final: tuple[Tensor, "HaltingStateBase"] | None = None

    def __call__(self) -> None:
        if self.final is None:
            return
        self.tracker.begin_forward()
        try:
            for state in self.steps:
                self.tracker.record_step(state)
            self.tracker.record_final(*self.final)
        except BaseException:
            # A callback may interrupt publication before record_final can
            # clear its Python staging list. The runtime guard restores buffers.
            self.tracker.begin_forward()
            raise


class _HaltingAttachment:
    def __init__(self, halting_model: "HaltingBase[Any]", tracker: HaltingUsageTracker):
        self.halting_model = halting_model
        self.tracker = tracker
        self.bindings = MonitorMethodBindings(halting_model)

    def install(self) -> None:
        self.bindings.observe("update_halting_state", self.__update)
        self.bindings.observe("finalize_weighted_accumulation", self.__finalize)

    def __new_observation(self) -> _HandoffObservation:
        return _HandoffObservation(self.tracker)

    def __update(
        self,
        original: Callable[..., tuple["HaltingStateBase", Tensor]],
        /,
        previous_state: "HaltingStateBase | None",
        *args: object,
        **kwargs: object,
    ) -> tuple["HaltingStateBase", Tensor]:
        observation = self.bindings.pending_observation(self.__new_observation)
        if observation is None and previous_state is None:
            self.tracker.begin_forward()
        state, hidden = original(previous_state, *args, **kwargs)
        if observation is None:
            self.tracker.record_step(state)
        else:
            # A separate target starts a fresh chain. A nested target extends
            # the source chain, including the state at its provisional readout.
            if previous_state is None:
                observation.steps.clear()
            observation.final = None
            observation.steps.append(state)
        return state, hidden

    def __finalize(
        self,
        original: Callable[..., tuple[Tensor, Tensor]],
        /,
        state: "HaltingStateBase",
        *args: object,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        hidden, ponder_loss = original(state, *args, **kwargs)
        observation = self.bindings.pending_observation(self.__new_observation)
        if observation is None:
            self.tracker.record_final(ponder_loss, state)
        else:
            observation.final = ponder_loss, state
        return hidden, ponder_loss


class HaltingUsageTrackerManager:
    TRACKER_MODULE_NAME = "_usage_tracker"

    def __init__(self):
        self._attachments: list[_HaltingAttachment] = []

    def attach(self, halting_model: "HaltingBase[Any]") -> HaltingUsageTracker:
        existing_tracker = getattr(halting_model, self.TRACKER_MODULE_NAME, None)
        if existing_tracker is not None:
            return existing_tracker

        self.__validate_supported_interface(halting_model)
        halting_state_tensor = next(
            chain(halting_model.parameters(), halting_model.buffers()),
            None,
        )
        tracker_device = getattr(halting_state_tensor, "device", torch.device("cpu"))
        tracker = HaltingUsageTracker().to(device=tracker_device)
        attachment = _HaltingAttachment(halting_model, tracker)
        try:
            attachment.install()
            halting_model.add_module(self.TRACKER_MODULE_NAME, tracker)
        except Exception:
            attachment.bindings.restore()
            raise
        self._attachments.append(attachment)
        return tracker

    @staticmethod
    def supports(halting_model: "HaltingBase[Any]") -> bool:
        return type(halting_model).implements_halting_interface()

    @classmethod
    def __validate_supported_interface(cls, halting_model: "HaltingBase[Any]") -> None:
        if cls.supports(halting_model):
            return
        strategy_type = type(halting_model)
        raise TypeError(
            f"{strategy_type.__name__} does not implement the supported halting "
            "interface: update_halting_state and "
            "finalize_weighted_accumulation"
        )

    def detach(self, halting_model: "HaltingBase[Any]") -> None:
        attachment = next(
            (a for a in self._attachments if a.halting_model is halting_model),
            None,
        )
        if attachment is None:
            return
        attachment.bindings.restore()
        if self.TRACKER_MODULE_NAME in halting_model._modules:
            del halting_model._modules[self.TRACKER_MODULE_NAME]
        self._attachments.remove(attachment)
