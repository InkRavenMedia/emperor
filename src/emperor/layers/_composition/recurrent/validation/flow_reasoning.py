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
from emperor.layers._composition.recurrent.variants.flow_reasoning.config import (
    FlowReasoningRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.flow_reasoning.state import (
    FlowReasoningLayerState,
)

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig
    from emperor.layers._state import LayerState


class FlowReasoningValidator(ReasoningValidator):
    CONFIG = FlowReasoningRecurrentConfig
    PROJECTION_VALIDATOR = RecurrentProjectionValidator
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "field_projection_config",
        "belief_projection_config",
        "time_projection_config",
        "solution_head_config",
        "use_package_decoder_flag",
    }

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(FlowReasoningRecurrentConfig, cfg)
        for key in (
            "solution_classes",
            "belief_updates_per_interval",
            "max_denoiser_calls",
            "max_solution_elements",
        ):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        classes = cast(int, config.solution_classes)
        width = cast(int, config.output_dim)
        if classes < 2:
            raise ValueError("solution_classes must be at least two.")
        calls = cast(int, config.max_steps) * cast(
            int, config.belief_updates_per_interval
        )
        if calls > cast(int, config.max_denoiser_calls):
            raise ValueError("Interval and belief counts exceed max_denoiser_calls.")
        if classes * width > cast(int, config.max_solution_elements):
            raise ValueError("Vocabulary projection exceeds max_solution_elements.")
        if (
            config.use_package_decoder_flag is not None
            and type(config.use_package_decoder_flag) is not bool
        ):
            raise TypeError("use_package_decoder_flag must be a boolean.")
        if config.use_package_decoder_flag and config.solution_head_config is not None:
            raise ValueError(
                "Disable use_package_decoder_flag to supply solution_head_config."
            )
        for template, source, target in (
            (config.field_projection_config, classes, width),
            (config.belief_projection_config, classes, width),
            (config.time_projection_config, 1, width),
            (config.solution_head_config, width, classes),
        ):
            if template is not None:
                cls.PROJECTION_VALIDATOR.validate_template(template, source, target)
        if config.smooth_iteration_growth_flag:
            raise ValueError(
                "Disable smooth iteration growth. Distinct flow horizons require different time grids."
            )
        if config.stopping_config is not None or config.halting_config is not None:
            raise ValueError(
                "Flow reasoning must reach its clean endpoint. Disable halting and stopping_config."
            )
        for visit in ConfigurationVisit.walk(config.block_config, "block_config"):
            if getattr(visit.config, "causal_attention_mask_flag", False):
                raise ValueError("Whole-answer flow requires noncausal attention.")

    @staticmethod
    def validate_decoder_binding(use_package_decoder: bool, decoder: object) -> None:
        if not use_package_decoder:
            raise ValueError(
                "Binding a decoder requires use_package_decoder_flag=True."
            )
        if not callable(decoder):
            raise ValueError("Bind the package solution decoder for this flow call.")

    @staticmethod
    def validate_problem(
        state: LayerState, classes: int, maximum: int, causal: bool
    ) -> None:
        hidden = state.hidden
        if hidden.ndim not in (2, 3) or not hidden.is_floating_point():
            raise ValueError(
                "Flow reasoning expects floating [B,D] or [B,L,D] hidden features."
            )
        if causal:
            raise ValueError("Whole-answer flow cannot use a causal prefix.")
        if hidden.numel() // hidden.size(-1) * classes > maximum:
            raise ValueError("Answer field exceeds max_solution_elements.")
        if not isinstance(state, FlowReasoningLayerState):
            return
        noise = cast(object, state.initial_noise)
        if noise is not None and (
            not isinstance(noise, Tensor)
            or noise.shape != (*hidden.shape[:-1], classes)
            or noise.device != hidden.device
            or not noise.is_floating_point()
            or not torch.isfinite(noise).all()
        ):
            raise ValueError(
                "initial_noise must be a finite floating tensor on the input device with one vector per answer position."
            )
        ids = state.known_ids
        mask = state.known_mask
        if (ids is None) != (mask is None):
            raise ValueError("Provide known_ids and known_mask together.")
        if ids is None or mask is None:
            return
        for key, value, dtype in (
            ("known_ids", ids, torch.long),
            ("known_mask", mask, torch.bool),
        ):
            if (
                not isinstance(cast(object, value), Tensor)
                or value.dtype != dtype
                or value.shape != hidden.shape[:-1]
                or value.device != hidden.device
            ):
                raise ValueError(
                    f"{key} must match the input positions and device and use {dtype}."
                )
        clues = ids[mask]
        if ((clues < 0) | (clues >= classes)).any():
            raise ValueError("Observed known_ids must lie in the solution alphabet.")

    @staticmethod
    def validate_padding(
        hidden: Tensor, padding: Tensor | None, known: Tensor | None
    ) -> None:
        if padding is None:
            return
        if padding.device != hidden.device or padding.shape != hidden.shape[:-1]:
            raise ValueError("Flow padding must match the answer positions and device.")
        if known is not None and (padding & known).any():
            raise ValueError("known_mask must exclude padded positions.")

    @staticmethod
    def validate_output(
        source: Tensor, hidden: Tensor, logits: object, classes: int
    ) -> None:
        if hidden.shape != source.shape:
            raise ValueError(
                "Flow processing must preserve aligned solution positions."
            )
        if not isinstance(logits, Tensor) or logits.shape != (
            *source.shape[:-1],
            classes,
        ):
            raise ValueError(
                "Solution decoder must return solution_classes logits per position."
            )
        if logits.device != source.device or not logits.is_floating_point():
            raise ValueError(
                "Solution decoder must return floating logits on the input device."
            )
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite solution decoder logits.")
