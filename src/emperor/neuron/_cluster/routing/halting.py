import copy
import math
from typing import TYPE_CHECKING, Protocol, cast, get_args

import torch
from torch import Tensor

from emperor.halting import (
    AdaptiveComputationTime,
    AdaptiveComputationTimeState,
    HaltingHiddenStateModeOptions,
    StickBreaking,
)

if TYPE_CHECKING:
    from emperor.halting import HaltingBase, HaltingStateBase, StoppingSession


class _RouteFields(Protocol):
    raw_hidden: Tensor
    step_count: Tensor
    accumulated_ponder_cost: Tensor


class NeuronHaltingLifecycle:
    @staticmethod
    def stop_tensor_routes(
        session: "StoppingSession | None",
        hidden: Tensor,
        active: Tensor,
        final: Tensor,
        *,
        final_step: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        if session is None:
            return active, final, None
        if final_step and not session.needs_final:
            return active, final, session.halted
        stopped = session.update(hidden, active)
        return active & ~stopped, final | stopped, stopped

    @classmethod
    def update(
        cls,
        halting_model: "HaltingBase[HaltingStateBase] | None",
        previous_state: "HaltingStateBase | None",
        current_hidden: Tensor,
        weighted_candidate: Tensor,
        update_mask: Tensor,
        *,
        final_step: bool = False,
    ) -> "tuple[HaltingStateBase | None, Tensor]":
        if halting_model is None or not bool(update_mask.any().item()):
            return previous_state, weighted_candidate

        halting_input = torch.where(
            update_mask.unsqueeze(-1),
            weighted_candidate,
            current_hidden,
        )
        prepared_previous_state = cls.__copy_previous_state(previous_state)
        if isinstance(halting_model, AdaptiveComputationTime):
            if prepared_previous_state is not None and not isinstance(
                prepared_previous_state, AdaptiveComputationTimeState
            ):
                raise TypeError("Expected adaptive computation time state.")
            act = cast(AdaptiveComputationTime, halting_model)
            halting_state, continuation_hidden = act.update_halting_state(
                prepared_previous_state,
                halting_input,
                valid=update_mask,
                final_step=final_step,
            )
        else:
            halting_state, continuation_hidden = halting_model.update_halting_state(
                prepared_previous_state,
                halting_input,
            )
        has_native_continuation = hasattr(halting_state, "continuation_probability")
        if prepared_previous_state is not None:
            halting_state = cls.__merge_state_row_updates(
                prepared_previous_state,
                halting_state,
                update_mask,
            )
        if not has_native_continuation:
            cls.__record_continuation_probability(
                halting_state, halting_input, update_mask
            )
        cls.__record_route_metadata(
            halting_state,
            prepared_previous_state,
            halting_input,
            update_mask,
        )
        if (
            getattr(halting_model, "hidden_state_mode", None)
            == HaltingHiddenStateModeOptions.RAW
        ):
            continuation_hidden = weighted_candidate
        continuation_hidden = torch.where(
            update_mask.unsqueeze(-1), continuation_hidden, weighted_candidate
        )
        return halting_state, continuation_hidden

    @staticmethod
    def __copy_previous_state(
        previous_state: "HaltingStateBase | None",
    ) -> "HaltingStateBase | None":
        if previous_state is None:
            return None
        return copy.copy(previous_state)

    @classmethod
    def __merge_state_row_updates(
        cls,
        previous_state: "HaltingStateBase",
        updated_state: "HaltingStateBase",
        update_mask: Tensor,
    ) -> "HaltingStateBase":
        for attribute_name, previous_value in vars(previous_state).items():
            if not hasattr(updated_state, attribute_name):
                setattr(updated_state, attribute_name, previous_value)

        for attribute_name, updated_value in vars(updated_state).items():
            previous_value = getattr(previous_state, attribute_name, None)
            if not cls.__is_row_aligned_tensor(updated_value, update_mask):
                continue
            if previous_value is None and cls.__is_optional_tensor_field(
                previous_state,
                attribute_name,
            ):
                previous_value = torch.zeros_like(updated_value)
            if not isinstance(previous_value, Tensor):
                raise ValueError(
                    "Halting row-aligned state must retain its tensor schema and "
                    "shape across sparse Neuron updates."
                )
            if previous_value.dim() == 0:
                previous_value = previous_value.expand_as(updated_value)
            if previous_value.shape != updated_value.shape:
                raise ValueError(
                    "Halting row-aligned state must retain its tensor schema and "
                    "shape across sparse Neuron updates."
                )
            expanded_update_mask = update_mask
            while expanded_update_mask.dim() < updated_value.dim():
                expanded_update_mask = expanded_update_mask.unsqueeze(-1)
            setattr(
                updated_state,
                attribute_name,
                torch.where(
                    expanded_update_mask,
                    updated_value,
                    previous_value,
                ),
            )
        return updated_state

    @staticmethod
    def __is_row_aligned_tensor(value: object, update_mask: Tensor) -> bool:
        return (
            isinstance(value, Tensor)
            and value.dim() >= 1
            and value.shape[0] == update_mask.shape[0]
        )

    @staticmethod
    def __is_optional_tensor_field(state: object, attribute_name: str) -> bool:
        for state_type in type(state).__mro__:
            annotation = getattr(state_type, "__annotations__", {}).get(attribute_name)
            annotation_members = get_args(annotation)
            if Tensor in annotation_members and type(None) in annotation_members:
                return True
        return False

    @classmethod
    def __record_route_metadata(
        cls,
        halting_state: "HaltingStateBase",
        previous_state: "HaltingStateBase | None",
        halting_input: Tensor,
        update_mask: Tensor,
    ) -> None:
        cls.__record_advanced_rows(
            halting_state, previous_state, halting_input, update_mask
        )
        cls.__record_step_indices(halting_state, previous_state, update_mask)
        cls.__expand_scalar_ponder_cost(halting_state, update_mask)

    @staticmethod
    def __record_advanced_rows(
        halting_state: "HaltingStateBase",
        previous_state: "HaltingStateBase | None",
        halting_input: Tensor,
        update_mask: Tensor,
    ) -> None:
        previous_advanced_mask = (
            previous_state.advanced_mask
            if previous_state is not None and hasattr(previous_state, "advanced_mask")
            else torch.zeros_like(update_mask)
        )
        advanced_mask = previous_advanced_mask | update_mask
        halting_state.valid_mask = advanced_mask
        halting_state.advanced_mask = advanced_mask

        previous_raw_hidden = getattr(previous_state, "raw_hidden", halting_input)
        raw_hidden = torch.where(
            update_mask.unsqueeze(-1),
            halting_input,
            previous_raw_hidden,
        )
        cast(_RouteFields, halting_state).raw_hidden = raw_hidden

    @staticmethod
    def __record_continuation_probability(
        halting_state: "HaltingStateBase",
        halting_input: Tensor,
        update_mask: Tensor,
    ) -> None:
        log_continuation = getattr(halting_state, "log_continuation", None)
        if isinstance(log_continuation, Tensor):
            halting_state.continuation_probability = log_continuation.exp()
        elif not hasattr(halting_state, "continuation_probability"):
            halting_state.continuation_probability = update_mask.to(halting_input.dtype)

    @staticmethod
    def __record_step_indices(
        halting_state: "HaltingStateBase",
        previous_state: "HaltingStateBase | None",
        update_mask: Tensor,
    ) -> None:
        step_count = getattr(halting_state, "step_count", None)
        if step_count is not None:
            if not isinstance(step_count, Tensor) or step_count.dim() == 0:
                step_count = torch.full(
                    update_mask.shape,
                    int(step_count),
                    dtype=torch.long,
                    device=update_mask.device,
                )
            cast(_RouteFields, halting_state).step_count = step_count
            halting_state.step_indices = step_count
        else:
            previous_step_indices = (
                previous_state.step_indices
                if previous_state is not None
                and hasattr(previous_state, "step_indices")
                else torch.zeros_like(update_mask, dtype=torch.long)
            )
            halting_state.step_indices = (
                previous_step_indices
                if previous_state is None
                else previous_step_indices + update_mask.to(torch.long)
            )

    @staticmethod
    def __expand_scalar_ponder_cost(
        halting_state: "HaltingStateBase",
        update_mask: Tensor,
    ) -> None:
        accumulated_ponder_cost = getattr(
            halting_state,
            "accumulated_ponder_cost",
            None,
        )
        if (
            isinstance(accumulated_ponder_cost, Tensor)
            and accumulated_ponder_cost.dim() == 0
        ):
            expanded = accumulated_ponder_cost.expand(update_mask.shape).clone()
            cast(_RouteFields, halting_state).accumulated_ponder_cost = expanded

    @classmethod
    def finalize(
        cls,
        halting_model: "HaltingBase[HaltingStateBase]",
        halting_state: "HaltingStateBase",
        current_hidden: Tensor,
        beam_path_probabilities: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        finalized_hidden, ponder_loss = halting_model.finalize_weighted_accumulation(
            halting_state,
            getattr(halting_state, "raw_hidden", current_hidden),
        )
        reduced_ponder_loss = cls.__reduce_ponder_loss(
            ponder_loss,
            beam_path_probabilities,
            halting_model,
            halting_state,
        )
        if type(halting_model) is StickBreaking:
            halting_state.raw_ponder_loss = halting_state.raw_ponder_loss.to(
                ponder_loss.dtype
            )
        return finalized_hidden, reduced_ponder_loss

    @staticmethod
    def __reduce_ponder_loss(
        ponder_loss: Tensor,
        beam_path_probabilities: Tensor | None,
        halting_model: "HaltingBase[HaltingStateBase]",
        halting_state: "HaltingStateBase",
    ) -> Tensor:
        if ponder_loss.dim() == 0:
            return ponder_loss
        advanced_mask = getattr(halting_state, "advanced_mask", None)
        if advanced_mask is None or ponder_loss.shape[0] != advanced_mask.shape[0]:
            raise ValueError(
                "Vector Neuron ponder loss requires an aligned advanced mask."
            )
        valid_slot_mask = advanced_mask.bool()
        if beam_path_probabilities is not None:
            if ponder_loss.shape[0] != beam_path_probabilities.shape[0]:
                raise ValueError(
                    "Vector Neuron ponder loss requires aligned beam path "
                    "probabilities."
                )
            positive_finite_path_mask = torch.isfinite(beam_path_probabilities) & (
                beam_path_probabilities > 0
            )
            valid_slot_mask = valid_slot_mask & positive_finite_path_mask

        while valid_slot_mask.dim() < ponder_loss.dim():
            valid_slot_mask = valid_slot_mask.unsqueeze(-1)
        valid_slot_mask = valid_slot_mask.expand_as(ponder_loss)
        valid_slot_count = valid_slot_mask.sum().clamp_min(1)
        valid_ponder_loss = ponder_loss.masked_fill(~valid_slot_mask, 0.0)
        if ponder_loss.dtype == torch.float16 and ponder_loss.numel() > 65_504:
            total = valid_ponder_loss.sum(dtype=torch.float32)
            mean = (total / valid_slot_count).half()
        else:
            mean = valid_ponder_loss.sum() / valid_slot_count.to(ponder_loss.dtype)
        if not ponder_loss.is_floating_point() or ponder_loss.numel() <= 1:
            return mean
        result = mean.detach()
        if result.device.type == "cpu" and math.isfinite(float(result)):
            return mean

        dtype = torch.float64 if ponder_loss.dtype == torch.float64 else torch.float32
        if type(halting_model) is StickBreaking and (
            halting_model.ponder_cost_weight > 1 or ponder_loss.dtype == torch.float16
        ):
            # Even a single weighted row can overflow before averaging. Only
            # the built-in gate promises that these raw costs give its loss.
            raw = halting_state.raw_ponder_loss.detach().masked_fill(
                ~valid_slot_mask, 0
            )
            if not raw.is_mps:
                dtype = torch.float64
            raw_mean = raw.sum(dtype=dtype) / valid_slot_count
            recovered = raw_mean * halting_model.ponder_cost_weight
        else:
            # Scaling by a power of two keeps even a mean of max values in
            # range. The original 1/count derivative is safe on sparse beams.
            scale = 1 << (ponder_loss.numel() - 1).bit_length()
            scaled = valid_ponder_loss.detach().div_(scale)
            recovered = scaled.sum(dtype=dtype) / (valid_slot_count.to(dtype) / scale)
        torch.where(result.isfinite(), result, recovered.to(result.dtype), out=result)
        return mean

    @staticmethod
    def halt_mask(halting_state: "HaltingStateBase | None") -> Tensor | None:
        if halting_state is None or halting_state.halt_mask is None:
            return None
        halt_mask = halting_state.halt_mask.bool()
        if halt_mask.dim() == 1:
            return halt_mask
        return halt_mask.reshape(halt_mask.shape[0], -1).all(dim=1)

    @classmethod
    def halt_mask_tensor(
        cls,
        halting_state: "HaltingStateBase | None",
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        halt_mask = cls.halt_mask(halting_state)
        if halt_mask is None:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        return halt_mask

    @staticmethod
    def gather_state_rows(
        halting_state: "HaltingStateBase | None",
        row_indices: Tensor,
        usable_mask: Tensor | None = None,
    ) -> "HaltingStateBase | None":
        if halting_state is None:
            return None
        gathered_state = copy.copy(halting_state)
        selected_row_count = row_indices.shape[0]
        for attribute_name, attribute_value in vars(halting_state).items():
            if (
                isinstance(attribute_value, Tensor)
                and attribute_value.dim() >= 1
                and attribute_value.shape[0] == selected_row_count
            ):
                setattr(
                    gathered_state,
                    attribute_name,
                    attribute_value.index_select(0, row_indices),
                )
        if usable_mask is not None:
            gathered_state.valid_mask = gathered_state.valid_mask & usable_mask
            gathered_state.advanced_mask = gathered_state.advanced_mask & usable_mask
        return gathered_state
