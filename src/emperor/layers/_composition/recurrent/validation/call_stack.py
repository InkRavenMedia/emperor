from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.call_stack.config import (
    CallStackRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.call_stack.state import (
    CallStackSnapshot,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class CallStackValidator(ReasoningValidator):
    CONFIG = CallStackRecurrentConfig
    ROLE_FIELDS = ("controller_config", "frame_config", "actuator_config")
    OPTIONAL_FIELDS = {*ReasoningValidator.OPTIONAL_FIELDS, *ROLE_FIELDS}
    PROJECTION_VALIDATOR = RecurrentProjectionValidator

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(CallStackRecurrentConfig, cfg)
        for key in ("max_stack_depth", "max_stack_elements"):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        width = cast(int, config.output_dim)
        if width * max(4, width, cast(int, config.max_stack_depth) + 1) > cast(
            int, config.max_stack_elements
        ):
            raise ValueError("A stack or projection exceeds max_stack_elements.")
        if type(config.pooled_frames_flag) is not bool:
            raise TypeError("pooled_frames_flag must be a boolean.")
        cls.validate_finite(
            "teacher_forcing_probability", config.teacher_forcing_probability
        )
        if not 0 <= cast(float, config.teacher_forcing_probability) <= 1:
            raise ValueError("teacher_forcing_probability must be in [0,1].")
        cls.validate_finite("action_loss_weight", config.action_loss_weight)
        if cast(float, config.action_loss_weight) < 0:
            raise ValueError("action_loss_weight must be nonnegative.")
        for key in cls.ROLE_FIELDS:
            template = getattr(config, key)
            if template is not None:
                cls.PROJECTION_VALIDATOR.validate_template(
                    template, width, 4 if key == "controller_config" else width
                )
        if config.halting_config is not None or config.stopping_config is not None:
            raise ValueError(
                "Disable external halting and stopping. The stack controller owns STOP."
            )
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Smooth iteration growth cannot blend different discrete call traces."
            )
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "A history-dependent residual bypasses the suspended frames."
            )
        for visit in ConfigurationVisit.walk(config, "call_stack"):
            cls.validate_processor(visit)

    @staticmethod
    def validate_processor(visit: ConfigurationVisit) -> None:
        config = visit.config
        if getattr(config, "causal_attention_mask_flag", False) or hasattr(
            config, "cross_attention_config"
        ):
            raise ValueError(
                "The per-example controller requires a noncausal processor."
            )
        for key in (
            "memory_config",
            "compression_config",
            "sequence_expansion_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(config, key, None) is not None:
                raise ValueError(
                    f"Disable {visit.path}.{key} to preserve independent stack frames and sites."
                )
        if getattr(config, "capacity_factor", None):
            raise ValueError(
                f"Disable {visit.path}.capacity_factor to prevent cross-example routing."
            )

    @staticmethod
    def validate_layout(
        config: CallStackRecurrentConfig,
        first: Tensor,
        padding: Tensor | None,
        causal: bool,
    ) -> None:
        if first.ndim not in (2, 3) or not first.is_floating_point():
            raise ValueError("Call stack requires floating vectors or sequences.")
        if causal:
            raise ValueError(
                "A graph-level stack controller cannot preserve causal visibility."
            )
        if padding is not None and padding.device != first.device:
            raise ValueError("Stack masks and inputs must share a device.")
        frame = (
            first.size(0) * first.size(-1)
            if config.pooled_frames_flag
            else first.numel()
        )
        if frame * (cast(int, config.max_stack_depth) + 1) > cast(
            int, config.max_stack_elements
        ):
            raise ValueError(
                "The allocated frames, including the sentinel, exceed max_stack_elements."
            )

    @staticmethod
    def validate_task(
        first: Tensor,
        steps: int,
        hints: object,
        write_mask: object,
        training: bool,
    ) -> None:
        axes = (first.size(0), steps)
        if hints is not None:
            if not training:
                raise ValueError(
                    "action_hints are training-only. Omit labels during evaluation."
                )
            if (
                not isinstance(hints, Tensor)
                or hints.dtype != torch.long
                or hints.shape != axes
                or hints.device != first.device
                or ((hints < -1) | (hints > CallStackSnapshot.STOP)).any()
            ):
                raise ValueError(
                    "action_hints must be int64 [batch, max_steps] on the input device with entries from -1 to 3."
                )
        if write_mask is not None and (
            not isinstance(write_mask, Tensor)
            or write_mask.dtype != torch.bool
            or write_mask.shape != (*axes, *first.shape[1:-1])
            or write_mask.device != first.device
        ):
            raise ValueError(
                "write_mask must be boolean [batch, max_steps, ...sites] on the input device."
            )

    @staticmethod
    def validate_decision(logits: Tensor) -> None:
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite call-stack controller logits.")

    @staticmethod
    def validate_forced_actions(
        hints: Tensor, forced: Tensor, depth: Tensor, full: Tensor
    ) -> None:
        if (forced & (hints == CallStackSnapshot.PUSH) & full).any():
            raise ValueError(
                "Forced PUSH causes stack overflow. Increase max_stack_depth or correct the trace."
            )
        if (forced & (hints == CallStackSnapshot.STOP) & (depth != 0)).any():
            raise ValueError("Forced STOP requires a return to the root frame first.")
