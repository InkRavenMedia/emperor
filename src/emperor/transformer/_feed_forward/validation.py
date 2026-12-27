from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import (
    AdaptiveGroupingTraversal,
    ConfigurationVisit,
    ValidatorBase,
)
from emperor.config import ConfigBase
from emperor.transformer._feed_forward.config import (
    FeedForwardConfig,
    SwiGLUFeedForwardConfig,
)

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig
    from emperor.transformer._feed_forward.variants.standard import FeedForward


class SwiGLUFeedForwardValidator:
    @staticmethod
    def validate_config(cfg: SwiGLUFeedForwardConfig) -> None:
        for name in ("input_dim", "output_dim", "hidden_dim"):
            value = getattr(cfg, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    @staticmethod
    def validate_input(features: object, input_dim: int) -> None:
        if (
            not isinstance(features, Tensor)
            or features.ndim < 2
            or not features.is_floating_point()
            or features.shape[-1] != input_dim
        ):
            raise ValueError(
                "SwiGLU requires floating features with the configured input width"
            )


class FeedForwardValidator(ValidatorBase):
    @staticmethod
    def validate_layer_template_type(config: object) -> None:
        if not isinstance(config, (FeedForwardConfig, SwiGLUFeedForwardConfig)):
            raise TypeError(
                "feed_forward_config must be FeedForwardConfig or SwiGLUFeedForwardConfig."
            )

    @staticmethod
    def validate_bound_template(
        bound: FeedForwardConfig | SwiGLUFeedForwardConfig, uses_soft_moe: bool
    ) -> None:
        from emperor.transformer._feed_forward.variants.standard import FeedForward
        from emperor.transformer._feed_forward.variants.swiglu import SwiGLUFeedForward

        if isinstance(bound, SwiGLUFeedForwardConfig):
            SwiGLUFeedForward.VALIDATOR.validate_config(bound)
            return
        FeedForward.VALIDATOR.validate_config(bound, uses_soft_moe=uses_soft_moe)

    @staticmethod
    def validate_soft_moe_template(
        template: object,
    ) -> None:
        from emperor.experts import SoftMixtureOfExpertsConfig

        if template is not None and not isinstance(
            template, SoftMixtureOfExpertsConfig
        ):
            raise TypeError(
                "Feed-forward soft_moe_config must be a SoftMixtureOfExpertsConfig."
            )

    @staticmethod
    def uses_soft_moe(config: object) -> bool:
        from emperor.experts import SoftMixtureOfExpertsConfig

        return any(
            isinstance(visit.config, SoftMixtureOfExpertsConfig)
            for visit in ConfigurationVisit.walk(config, "FeedForward")
        )

    @classmethod
    def validate(cls, model: "FeedForward") -> None:
        cls.validate_config(model.cfg, uses_soft_moe=model.uses_soft_moe)

    @classmethod
    def validate_config(cls, config: FeedForwardConfig, *, uses_soft_moe: bool) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig

        cls.validate_required_fields(config)
        cls.validate_dimensions(
            input_dim=cast(int, config.input_dim),
            output_dim=cast(int, config.output_dim),
        )
        cls._validate_stack_config_type(config.stack_config)
        cls._validate_mirrorable_stack_topology(config.stack_config)
        if uses_soft_moe and not isinstance(
            config.stack_config, MixtureOfExpertsModelConfig
        ):
            raise ValueError(
                "Soft MoE FeedForward requires a direct MixtureOfExpertsModelConfig, preserving sequence and mask ownership."
            )
        AdaptiveGroupingTraversal(
            config.stack_config, root="FeedForward.stack_config"
        ).validate_row_preservation()

    @staticmethod
    def _validate_stack_config_type(stack_config: ConfigBase | None) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

        if not isinstance(
            stack_config,
            (
                LayerStackConfig,
                MixtureOfExpertsModelConfig,
                RecurrentCompositionConfig,
            ),
        ):
            raise TypeError(
                "FeedForward.stack_config must be a LayerStackConfig, "
                "MixtureOfExpertsModelConfig, or RecurrentCompositionConfig, got "
                f"{type(stack_config).__name__}"
            )

    @classmethod
    def _validate_mirrorable_stack_topology(
        cls, stack_config: ConfigBase | None
    ) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

        if isinstance(stack_config, RecurrentCompositionConfig):
            if stack_config.missing_transition_config_fields():
                raise TypeError(
                    "FeedForward cannot mirror stack_config of type NoneType."
                )
            for transition_config in stack_config.transition_configs():
                cls._validate_mirrorable_stack_topology(transition_config)
            return
        if isinstance(stack_config, MixtureOfExpertsModelConfig):
            stack_config = stack_config.stack_config
        if not isinstance(stack_config, LayerStackConfig):
            raise TypeError(
                "FeedForward cannot mirror stack_config of type "
                f"{type(stack_config).__name__}."
            )

    @classmethod
    def validate_forward_inputs(cls, model: "FeedForward", input_batch: Tensor) -> None:
        if model.uses_soft_moe:
            cls._validate_slot_inputs(input_batch, model.input_dim)
            return
        if not model.grouping.enabled:
            return
        if input_batch.dim() not in (2, 3):
            raise ValueError(
                "Grouped FeedForward requires rank-two or rank-three input."
            )
        if input_batch.size(-1) != model.input_dim:
            raise ValueError(
                "Grouped FeedForward input feature dimension must match input_dim."
            )

    @staticmethod
    def _validate_slot_inputs(inputs: object, width: int) -> None:
        if (
            not isinstance(inputs, Tensor)
            or inputs.ndim != 3
            or inputs.size(-1) != width
        ):
            raise ValueError(
                "Soft MoE FeedForward requires rank-three sequence input with the configured feature dimension."
            )

    @staticmethod
    def validate_padding_layout(
        inputs: Tensor, padding_mask: object, batch_first: object
    ) -> None:
        if not isinstance(batch_first, bool):
            raise TypeError("Feed-forward batch_first must be Boolean.")
        if padding_mask is None:
            return
        if inputs.ndim != 3:
            raise ValueError("Masked FeedForward requires rank-three sequence input.")
        expected = inputs.shape[:2] if batch_first else (inputs.size(1), inputs.size(0))
        if (
            not isinstance(padding_mask, torch.Tensor)
            or padding_mask.shape != expected
            or padding_mask.device != inputs.device
        ):
            raise ValueError(
                "Feed-forward padding_mask must have shape [batch, tokens] on the input device."
            )
        if padding_mask.dtype != torch.bool:
            if not padding_mask.is_floating_point():
                raise TypeError(
                    "Feed-forward padding_mask must be Boolean or additive floating point."
                )
            if (padding_mask.isnan() | padding_mask.isposinf()).any():
                raise ValueError(
                    "Feed-forward additive padding masks cannot contain NaN or positive infinity."
                )

    @staticmethod
    def validate_soft_moe_stack(stack_config: object) -> None:
        from emperor.layers import LayerStackConfig

        if not isinstance(stack_config, LayerStackConfig):
            raise ValueError(
                "Soft MoE requires a direct feed-forward stack without recurrent wrappers."
            )

    @staticmethod
    def validate_complete_expert_stack(stack: "LayerStackConfig | None") -> None:
        if stack is None or stack.layer_config is None:
            raise ValueError("Soft MoE requires a complete expert stack.")

    @staticmethod
    def validate_mixture_layer(experts: object) -> None:
        from emperor.experts import MixtureOfExpertsConfig

        if not isinstance(experts, MixtureOfExpertsConfig):
            raise ValueError("Soft MoE requires a mixture of experts layer.")
