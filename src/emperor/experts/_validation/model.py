from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.compression import CompressionAxisOptions
from emperor.experts._config import (
    MixtureOfExpertsConfig,
    MixtureOfExpertsLayerConfig,
    SoftMixtureOfExpertsConfig,
    TokenMixtureOfExpertsConfig,
)
from emperor.experts._options import RoutingInitializationMode
from emperor.experts._validation.soft import SoftMoEValidator

if TYPE_CHECKING:
    from emperor.experts._base import MixtureOfExperts
    from emperor.experts._model import MixtureOfExpertsModel
    from emperor.experts._token import TokenMixtureOfExperts
    from emperor.experts._validation.mixture import MixtureOfExpertsValidator
    from emperor.layers import LayerStackConfig, LayerState


class MixtureOfExpertsModelValidator(ValidatorBase):
    SOFT_MOE_VALIDATOR = SoftMoEValidator

    @classmethod
    def validate_soft_forward_inputs(
        cls, model: "MixtureOfExpertsModel", state: "LayerState"
    ) -> None:
        cls.SOFT_MOE_VALIDATOR.validate_inputs(
            state.hidden, model.input_dim, getattr(state, "skip_mask", None)
        )
        if (
            getattr(state, "probabilities", None) is not None
            or getattr(state, "indices", None) is not None
        ):
            raise ValueError(
                "Soft MoE model cannot consume external routing probabilities or indices."
            )

    @staticmethod
    def validate_grouping_forward_inputs(
        model: "MixtureOfExpertsModel", hidden: Tensor, skip_mask: Tensor | None
    ) -> None:
        if not AdaptiveGroupingTraversal(
            model.cfg, root="MixtureOfExpertsModelConfig"
        ).paths():
            return
        owner = cast(
            "type[TokenMixtureOfExperts]", model.expert_config.registry_owner()
        )
        validator = owner.VALIDATOR
        validator.validate_skip_mask(hidden, skip_mask, hidden.size(0))
        validator.validate_grouping_skip_mask(model, skip_mask)

    @classmethod
    def validate(cls, model: "MixtureOfExpertsModel") -> None:
        cls.validate_cfg_type(model)
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls.validate_stack_config_type(model)
        cls.validate_stack_configuration(model)
        cls.validate_model_dimensions(model)
        cls.validate_stack_boundary_dimensions(model)
        cls.validate_expert_template(model.stack_config)
        layer = cast(MixtureOfExpertsLayerConfig, model.stack_config.layer_config)
        leaf = cast(MixtureOfExpertsConfig, layer.layer_model_config)
        cls.validate_expert_leaf_configuration(model.stack_config, leaf)
        if (
            isinstance(leaf, TokenMixtureOfExpertsConfig)
            and leaf.routing_initialization_mode == RoutingInitializationMode.SHARED
        ):
            owner = cast("type[TokenMixtureOfExperts]", leaf.registry_owner())
            owner.VALIDATOR.validate_sampler(leaf, input_dim=model.input_dim)
        if isinstance(leaf, SoftMixtureOfExpertsConfig):
            cls.SOFT_MOE_VALIDATOR.validate_no_controllers(model.stack_config)

    @classmethod
    def validate_cfg_type(cls, model: "MixtureOfExpertsModel") -> None:
        cls.validate_config_type(model.cfg)

    @staticmethod
    def validate_config_type(cfg: object) -> None:
        from emperor.experts._config import MixtureOfExpertsModelConfig

        if not isinstance(cfg, MixtureOfExpertsModelConfig):
            raise TypeError(
                "Configuration Error: `cfg` must be of type "
                "MixtureOfExpertsModelConfig, received type "
                f"{type(cfg).__name__}"
            )

    @staticmethod
    def validate_overrides_type(overrides: object) -> None:
        from emperor.experts._config import MixtureOfExpertsModelConfig

        if overrides is not None and not isinstance(
            overrides, MixtureOfExpertsModelConfig
        ):
            raise TypeError(
                "Configuration Error: `overrides` must be of type "
                "MixtureOfExpertsModelConfig or None, received type "
                f"{type(overrides).__name__}"
            )

    @staticmethod
    def validate_stack_config_type(model: "MixtureOfExpertsModel") -> None:
        from emperor.layers import LayerStackConfig

        stack_config = cast(object, model.stack_config)
        if not isinstance(stack_config, LayerStackConfig):
            raise TypeError(
                "Configuration Error: 'stack_config' must be of type "
                "LayerStackConfig, received type "
                f"{type(stack_config).__name__}"
            )

    @staticmethod
    def validate_stack_configuration(model: "MixtureOfExpertsModel") -> None:
        from emperor.layers import LayerStack

        LayerStack.VALIDATOR.validate_config(model.stack_config)

    @classmethod
    def validate_model_dimensions(cls, model: "MixtureOfExpertsModel") -> None:
        for name in ("input_dim", "output_dim"):
            cls.validate_positive_integer(name, getattr(model, name))

    @staticmethod
    def validate_positive_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"Configuration Error: '{name}' must be a positive integer, "
                f"received {value!r}."
            )

    @staticmethod
    def validate_stack_boundary_dimensions(model: "MixtureOfExpertsModel") -> None:
        for dimension_name in ("input_dim", "output_dim"):
            model_dimension = getattr(model, dimension_name)
            stack_dimension = getattr(model.stack_config, dimension_name)
            if model_dimension != stack_dimension:
                raise ValueError(
                    f"Configuration Error: model {dimension_name} must match "
                    f"stack_config.{dimension_name}, received {dimension_name}="
                    f"{model_dimension} and stack_config.{dimension_name}="
                    f"{stack_dimension}"
                )

    @staticmethod
    def validate_expert_template(stack: "LayerStackConfig") -> None:
        layer_config = stack.layer_config
        if not isinstance(layer_config, MixtureOfExpertsLayerConfig):
            raise TypeError(
                "Configuration Error: 'stack_config.layer_config' must be of type "
                "MixtureOfExpertsLayerConfig, received type "
                f"{type(layer_config).__name__}"
            )

        leaf_config = layer_config.layer_model_config
        if not isinstance(leaf_config, MixtureOfExpertsConfig):
            raise TypeError(
                "Configuration Error: "
                "'stack_config.layer_config.layer_model_config' must be of type "
                "MixtureOfExpertsConfig, received type "
                f"{type(leaf_config).__name__}"
            )

    @classmethod
    def validate_expert_leaf_configuration(
        cls,
        stack: "LayerStackConfig",
        leaf_config: MixtureOfExpertsConfig,
    ) -> None:
        leaf_owner = cast("type[MixtureOfExperts]", leaf_config.registry_owner())
        validator = cast(
            "type[MixtureOfExpertsValidator[MixtureOfExpertsConfig]]",
            leaf_owner.VALIDATOR,
        )
        processing = stack.processing_config()
        assert processing.layer_config is not None
        compression = processing.layer_config.compression_config
        for input_dim, output_dim in cls._resolve_layer_dimensions(processing):
            if (
                compression is not None
                and compression.axis is CompressionAxisOptions.FEATURE
            ):
                input_dim = output_dim = cast(int, compression.max_slots)
            validator.validate_config(
                leaf_config,
                input_dim=input_dim,
                output_dim=output_dim,
            )

    @staticmethod
    def _resolve_layer_dimensions(
        stack_config: "LayerStackConfig",
    ) -> tuple[tuple[int, int], ...]:
        from emperor.layers import MirroredLayerStackConfig

        input_dim = cast(int, stack_config.input_dim)
        hidden_dim = cast(int, stack_config.hidden_dim)
        output_dim = cast(int, stack_config.output_dim)
        num_layers = cast(int, stack_config.num_layers)
        if isinstance(stack_config, MirroredLayerStackConfig):
            hidden_pairs = ((hidden_dim, hidden_dim),) * (num_layers - 1)
            return (
                (input_dim, hidden_dim),
                *hidden_pairs,
                *hidden_pairs,
                (hidden_dim, output_dim),
            )

        dimensions: list[tuple[int, int]] = []
        requires_input_projection = input_dim != hidden_dim and num_layers > 1
        boundary_layer_count = 1
        if requires_input_projection:
            dimensions.append((input_dim, hidden_dim))
            boundary_layer_count = 2
        hidden_layer_count = num_layers - boundary_layer_count
        dimensions.extend(((hidden_dim, hidden_dim),) * hidden_layer_count)
        output_layer_input_dim = hidden_dim if num_layers > 1 else input_dim
        dimensions.append((output_layer_input_dim, output_dim))
        return tuple(dimensions)
