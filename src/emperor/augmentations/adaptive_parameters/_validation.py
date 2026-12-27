from copy import copy
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Protocol, cast

from torch.types import Tensor

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._decay.config import DecayConfig
from emperor.augmentations.adaptive_parameters._grouping.validation import (
    GroupingValidator,
)

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._augmentation import (
        AdaptiveParameterAugmentation,
    )
    from emperor.augmentations.adaptive_parameters._config import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.augmentations.adaptive_parameters._linear_adapter import (
        AdaptiveLinearLayer,
    )
    from emperor.augmentations.adaptive_parameters._weights.variants.diagonally_modulated_low_rank import (
        DiagonallyModulatedLowRankDynamicWeight,
    )
    from emperor.config import ConfigBase

    class _BankConfiguration(Protocol):
        bank_expansion_factor: object

        def registry_owner(self) -> type: ...


from emperor.augmentations.adaptive_parameters._weights.config import (
    MatrixWeightsMixtureConfig,
)


class AdaptiveLinearValidator(ValidatorBase):
    OPTIONAL_FIELDS = {"override_config"}

    @classmethod
    def validate(cls, model: "AdaptiveLinearLayer") -> None:
        cls.validate_config(
            cast("AdaptiveLinearLayerConfig", model.cfg),
            input_dim=model.input_dim,
            output_dim=model.output_dim,
        )

    @classmethod
    def validate_config(
        cls, cfg: "AdaptiveLinearLayerConfig", *, input_dim: int, output_dim: int
    ) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_dimensions(input_dim=input_dim, output_dim=output_dim)
        augmentation = cfg.adaptive_augmentation_config
        assert augmentation is not None
        owner: type[AdaptiveParameterAugmentation] = augmentation.registry_owner()
        validator = owner.VALIDATOR
        validator.validate_grouping_configuration(augmentation)
        cls._validate_adaptive_bias_consistency(cfg, augmentation)
        validator.validate_generator_templates(
            replace(augmentation, input_dim=input_dim, output_dim=output_dim)
        )

    @staticmethod
    def _validate_adaptive_bias_consistency(
        cfg: "AdaptiveLinearLayerConfig",
        adaptive_augmentation_config: "AdaptiveParameterAugmentationConfig",
    ) -> None:
        if cfg.bias_flag:
            return
        if adaptive_augmentation_config.bias_config is not None:
            raise ValueError(
                "bias_flag is False but adaptive_augmentation_config.bias_config "
                "is set; cannot apply a dynamic bias to a layer without bias."
            )

    @staticmethod
    def validate_input_is_2d(X: Tensor) -> None:
        if not isinstance(X, Tensor):
            raise TypeError(f"input must be a Tensor, received {type(X).__name__}.")
        if X.dim() != 2:
            raise ValueError(
                f"Input must be a 2D matrix (batch, input_dim), "
                f"got {X.dim()}D tensor with shape {X.shape}"
            )

    @staticmethod
    def validate_weight_context_count(
        input_batch: Tensor,
        weights: Tensor,
    ) -> None:
        if input_batch.shape[0] != weights.shape[0]:
            raise ValueError(
                "Dynamic weights context count must match affine input, "
                f"received {weights.shape[0]} and {input_batch.shape[0]}."
            )

    @staticmethod
    def validate_bias_context_count(
        input_batch: Tensor,
        bias: Tensor,
    ) -> None:
        if input_batch.shape[0] != bias.shape[0]:
            raise ValueError(
                "Dynamic bias context count must match affine input, "
                f"received {bias.shape[0]} and {input_batch.shape[0]}."
            )

    @staticmethod
    def validate_channel_sharing(
        augmentation: "AdaptiveParameterAugmentationConfig | None",
    ) -> None:
        if augmentation is None or not any(
            (
                augmentation.weight_config,
                augmentation.bias_config,
                augmentation.diagonal_config,
                augmentation.mask_config,
            )
        ):
            raise ValueError("Channel sharing requires adaptive parameter generation.")
        if augmentation.grouping_config is not None:
            raise ValueError(
                "Channel sharing conflicts with an explicit grouping_config."
            )


class AdaptiveGeneratorValidatorBase:
    @staticmethod
    def unsupported_config_fields(cfg: "ConfigBase") -> set[str]:
        return (
            vars(cfg).keys() - {field.name for field in fields(cfg)} - {"_passed_args"}
        )

    @staticmethod
    def validate_generator_depth(generator_depth: object) -> None:
        if type(generator_depth) is not int or generator_depth <= 0:
            raise ValueError(
                f"generator_depth must be a positive integer, received {generator_depth}."
            )

    @classmethod
    def validate_generator_config_fields(cls, cfg) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_dimensions(input_dim=cfg.input_dim, output_dim=cfg.output_dim)

    @staticmethod
    def validate_model_config(cfg) -> None:
        from emperor.layers import LayerStackConfig

        if not isinstance(cfg.model_config, LayerStackConfig):
            raise TypeError(
                "model_config must be a LayerStackConfig for "
                f"{type(cfg).__name__}, got {type(cfg.model_config).__name__}."
            )

    @classmethod
    def validate_generator_stack(cls, config) -> None:
        from emperor.layers import Layer, LayerStack, LayerStackConfig
        from emperor.linears import LinearLayer

        if not isinstance(config, LayerStackConfig):
            raise TypeError("Active generator must use a LayerStackConfig.")
        if config.registry_owner() is not LayerStack:
            raise ValueError("Active generator must use an ordinary LayerStack.")
        layer = config.layer_config
        if layer is None or layer.registry_owner() is not Layer:
            raise ValueError("Active generator must use ordinary feed-forward Layers.")
        if (
            layer.layer_model_config is None
            or layer.layer_model_config.registry_owner() is not LinearLayer
        ):
            raise ValueError("Active generator must wrap ordinary LinearLayer configs.")
        for owner in (config, layer):
            for name in (
                "gate_config",
                "halting_config",
                "memory_config",
                "shared_gate_config",
                "shared_halting_config",
                "shared_memory_config",
            ):
                if getattr(owner, name, None) is not None:
                    raise ValueError(f"Active generator does not support {name}.")
        if config.hidden_dim is not None and (
            type(config.hidden_dim) is not int or config.hidden_dim <= 0
        ):
            raise ValueError("Generator hidden_dim must be a positive integer.")

    @classmethod
    def validate_generator_model(cls, generator_model) -> None:
        from torch.nn import Sequential

        from emperor.layers import Layer, LayerStack

        if isinstance(generator_model, Layer):
            cls._validate_generator_layer(generator_model)
            return
        if isinstance(generator_model, (Sequential, LayerStack)):
            cls._validate_generator_sequence(generator_model)
            return
        raise TypeError(
            "Expected model_config.build(...) to return a Layer, Sequential, or "
            f"LayerStack, received {type(generator_model).__name__}."
        )

    @classmethod
    def _validate_generator_sequence(cls, generator_sequence) -> None:
        from emperor.layers import Layer

        for generator_layer in generator_sequence:
            if not isinstance(generator_layer, Layer):
                raise TypeError(
                    "Expected each generator sequence item to be a Layer, "
                    f"received {type(generator_layer).__name__}."
                )
            cls._validate_generator_layer(generator_layer)

    @staticmethod
    def _validate_generator_layer(generator_layer) -> None:
        from emperor.linears import LinearLayer

        if not isinstance(generator_layer.model, LinearLayer):
            raise TypeError(
                "Expected each generator Layer to wrap a LinearLayer, "
                f"received {type(generator_layer.model).__name__}."
            )

    @staticmethod
    def validate_decay_parameters(cfg) -> None:
        decay_config = cfg.decay_config
        if decay_config is None:
            return
        if not isinstance(decay_config, DecayConfig):
            raise TypeError("decay_config must be a DecayConfig instance.")
        decay_config.registry_owner().VALIDATOR.validate_config(decay_config)

    @staticmethod
    def validate_bank_expansion_factor(model: object) -> None:
        from emperor.augmentations.adaptive_parameters._options import (
            BankExpansionFactorOptions,
        )

        # Also validate a resolved config before its model allocates a bank.
        config = cast("_BankConfiguration", getattr(model, "cfg", model))
        factor = config.bank_expansion_factor
        owner = config.registry_owner().__name__
        if not isinstance(factor, BankExpansionFactorOptions):
            raise ValueError(
                f"{owner} requires bank_expansion_factor to be a "
                f"BankExpansionFactorOptions value, received {factor!r}."
            )
        if factor == BankExpansionFactorOptions.DISABLED:
            raise ValueError(
                f"{owner} requires bank_expansion_factor > 0, "
                f"received {factor}. "
                "Use FACTOR_OF_ONE, FACTOR_OF_TWO, FACTOR_OF_THREE, or "
                "FACTOR_OF_FOUR."
            )

    @staticmethod
    def validate_matrix_mixture_dimensions(cfg) -> None:
        for name in ("input_dim", "output_dim", "num_experts"):
            value = getattr(cfg, name)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, received {value!r}."
                )

    @classmethod
    def validate_matrix_mixture_owner_dimensions(
        cls, cfg, *, input_dim, output_dim
    ) -> None:
        cls.validate_matching_value("input_dim", cfg.input_dim, input_dim)
        cls.validate_matching_value("output_dim", cfg.output_dim, output_dim)

    @staticmethod
    def validate_matching_value(name, value, expected) -> None:
        if value is not None and (
            type(value) is not type(expected) or value != expected
        ):
            raise ValueError(f"{name} must match {expected!r}, received {value!r}.")

    @staticmethod
    def validate_matrix_mixture_context(model, context) -> None:
        if (
            not isinstance(context, Tensor)
            or context.ndim != 2
            or context.shape[-1] != model.input_dim
        ):
            raise ValueError(
                "Matrix mixture context must have shape [contexts, input_dim]."
            )

    @staticmethod
    def validate_input_batch(model, input_batch) -> None:
        if not isinstance(input_batch, Tensor):
            raise TypeError(
                f"input must be a Tensor, received {type(input_batch).__name__}."
            )
        if input_batch.dim() != 2:
            raise ValueError(
                f"{type(model).__name__} expects a 2D input tensor "
                "(batch_size, input_dim), received a "
                f"{input_batch.dim()}D tensor with shape {tuple(input_batch.shape)}."
            )
        if input_batch.shape[-1] != model.input_dim:
            raise ValueError(
                f"{type(model).__name__} input feature dimension must match input_dim, "
                f"received input_dim={model.input_dim} and input shape "
                f"{tuple(input_batch.shape)}."
            )

    @staticmethod
    def validate_weight_params(model, weight_params) -> None:
        if not isinstance(weight_params, Tensor):
            raise TypeError(
                "weight_params must be a Tensor, "
                f"received {type(weight_params).__name__}."
            )
        if weight_params.dim() not in {2, 3}:
            raise ValueError(
                "weight_params must be a 2D tensor (input_dim, output_dim) "
                "or a 3D tensor (batch_size, input_dim, output_dim), "
                f"received a {weight_params.dim()}D tensor with shape "
                f"{tuple(weight_params.shape)}."
            )
        expected_shape = (model.input_dim, model.output_dim)
        if tuple(weight_params.shape[-2:]) != expected_shape:
            raise ValueError(
                "weight_params trailing dimensions must match "
                "(input_dim, output_dim), "
                f"expected {expected_shape}, received shape "
                f"{tuple(weight_params.shape)}."
            )

    @classmethod
    def validate_batched_weight_params(cls, model, weight_params, input_batch) -> None:
        cls.validate_weight_params(model, weight_params)
        if weight_params.dim() == 3 and weight_params.shape[0] != input_batch.shape[0]:
            raise ValueError(
                "weight_params batch dimension must match input batch dimension, "
                f"received weight_params shape {tuple(weight_params.shape)} and "
                f"input shape {tuple(input_batch.shape)}."
            )

    @staticmethod
    def validate_bias_params(model, bias_params, input_batch=None) -> None:
        if bias_params is None:
            return
        if not isinstance(bias_params, Tensor):
            raise TypeError(
                "bias_params must be a Tensor when provided, "
                f"received {type(bias_params).__name__}."
            )
        if bias_params.dim() not in {1, 2}:
            raise ValueError(
                "bias_params must be a 1D tensor (output_dim) or a 2D tensor "
                "(batch_size, output_dim), received a "
                f"{bias_params.dim()}D tensor with shape {tuple(bias_params.shape)}."
            )
        if bias_params.shape[-1] != model.output_dim:
            raise ValueError(
                "bias_params feature dimension must match output_dim, "
                f"received output_dim={model.output_dim} and bias_params shape "
                f"{tuple(bias_params.shape)}."
            )
        if (
            input_batch is not None
            and bias_params.dim() == 2
            and bias_params.shape[0] != input_batch.shape[0]
        ):
            raise ValueError(
                "bias_params batch dimension must match input batch dimension, "
                f"received bias_params shape {tuple(bias_params.shape)} and "
                f"input shape {tuple(input_batch.shape)}."
            )


class AdaptiveParameterAugmentationValidator(
    AdaptiveGeneratorValidatorBase, GroupingValidator, ValidatorBase
):
    OPTIONAL_FIELDS = {
        "diagonal_config",
        "weight_config",
        "bias_config",
        "mask_config",
        "model_config",
        "grouping_config",
    }

    @classmethod
    def validate(cls, model: "AdaptiveParameterAugmentation") -> None:
        cfg = model.cfg
        cls.validate_grouping_configuration(cfg)
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls._validate_dimensions(model)
        cls._validate_model_config("model_config", model.model_config)
        cls._validate_sub_configs(model)

    @staticmethod
    def _validate_dimensions(model: "AdaptiveParameterAugmentation") -> None:
        for name in ("input_dim", "output_dim"):
            value = getattr(model, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer, received {value!r}."
                )

    @staticmethod
    def validate_matrix_mixture_configs(config, input_dim, output_dim) -> None:
        from emperor.augmentations.adaptive_parameters._biases.config import (
            MatrixBiasMixtureConfig,
        )

        for variant in (config.weight_config, config.bias_config):
            if not isinstance(
                variant, (MatrixWeightsMixtureConfig, MatrixBiasMixtureConfig)
            ):
                continue
            if variant.model_config is None:
                variant = copy(variant)
                variant.model_config = config.model_config
            variant_owner = variant.registry_owner()
            variant_owner.validate_owner_config(
                variant,
                input_dim=input_dim,
                output_dim=output_dim,
            )

    @staticmethod
    def grouping_child_boundaries(
        config: "AdaptiveParameterAugmentationConfig",
    ) -> dict[str, str]:
        if config.model_config is None:
            return {}
        from emperor.augmentations.adaptive_parameters._weights.config import (
            DiagonallyModulatedLowRankDynamicWeightConfig,
        )

        for child in (
            config.weight_config,
            config.bias_config,
            config.diagonal_config,
            config.mask_config,
        ):
            if child is None or getattr(child, "model_config", None) is not None:
                continue
            if (
                isinstance(child, DiagonallyModulatedLowRankDynamicWeightConfig)
                and not child.uses_factor_fallback()
            ):
                continue
            return {}
        return {"model_config": "inactive"}

    @classmethod
    def validate_generator_templates(
        cls, config: "AdaptiveParameterAugmentationConfig"
    ) -> None:
        cls._validate_model_config("model_config", config.model_config)
        cls._validate_sub_configs(config)

    @classmethod
    def _validate_sub_configs(
        cls,
        model: "AdaptiveParameterAugmentation | AdaptiveParameterAugmentationConfig",
    ) -> None:
        from emperor.augmentations.adaptive_parameters._config import (
            AdaptiveParameterAugmentationConfig,
        )

        cls.validate_matrix_mixture_configs(
            getattr(model, "cfg", model), model.input_dim, model.output_dim
        )
        from emperor.augmentations.adaptive_parameters._biases.config import (
            DynamicBiasConfig,
            MatrixBiasMixtureConfig,
        )
        from emperor.augmentations.adaptive_parameters._diagonals.config import (
            DynamicDiagonalConfig,
        )
        from emperor.augmentations.adaptive_parameters._masks.config import (
            AxisMaskConfig,
        )
        from emperor.augmentations.adaptive_parameters._weights.config import (
            DiagonallyModulatedLowRankDynamicWeightConfig,
            DynamicWeightConfig,
        )

        sub_configs = [
            ("weight_config", model.weight_config, DynamicWeightConfig),
            ("diagonal_config", model.diagonal_config, DynamicDiagonalConfig),
            ("bias_config", model.bias_config, DynamicBiasConfig),
            ("mask_config", model.mask_config, AxisMaskConfig),
        ]
        for name, config, expected_type in sub_configs:
            if config is None:
                continue
            if not isinstance(config, expected_type):
                raise TypeError(
                    f"{name} must be a {expected_type.__name__} instance, "
                    f"got {type(config).__name__}."
                )
            if isinstance(
                config, (MatrixWeightsMixtureConfig, MatrixBiasMixtureConfig)
            ):
                continue
            if isinstance(config, DiagonallyModulatedLowRankDynamicWeightConfig):
                weight_config = copy(config)
                weight_config.input_dim = model.input_dim
                weight_config.output_dim = model.output_dim
                weight_owner: type[DiagonallyModulatedLowRankDynamicWeight] = (
                    weight_config.registry_owner()
                )
                validator = weight_owner.VALIDATOR
                validator.validate_generator_config_fields(weight_config)
                validator.validate_active_models(weight_config, model.model_config)
                continue
            cls._validate_model_config(f"{name}.model_config", config.model_config)
            if config.model_config is None and model.model_config is None:
                raise ValueError(
                    f"{type(config).__name__} requires a model_config but none "
                    "was provided on the sub-config or the parent "
                    "AdaptiveParameterAugmentationConfig."
                )

            if isinstance(model, AdaptiveParameterAugmentationConfig):
                # Apply the same fallback and dimensions as __build_from_config
                # on a copy, before any of the affine parameters are allocated.
                bound = copy(config)
                bound.input_dim = model.input_dim
                bound.output_dim = model.output_dim
                if bound.model_config is None:
                    bound.model_config = model.model_config
                bound.registry_owner().VALIDATOR.validate_generator_config_fields(bound)
                if isinstance(bound, DynamicWeightConfig):
                    from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
                        DepthMappingLayerStack,
                    )

                    assert bound.model_config is not None
                    DepthMappingLayerStack.VALIDATOR.validate_source_stack_config(
                        bound.model_config
                    )

    @classmethod
    def validate_grouping_configuration(
        cls,
        config: "AdaptiveParameterAugmentationConfig",
    ) -> None:
        if cls.unsupported_config_fields(config):
            raise ValueError(
                "AdaptiveParameterAugmentationConfig contains unsupported fields; "
                "rebuild it using the current configuration schema."
            )
        grouping = config.grouping_config
        if grouping is None:
            return
        cls.validate_grouping_value(grouping)
        active_components = (
            config.diagonal_config,
            config.weight_config,
            config.bias_config,
            config.mask_config,
        )
        if not any(component is not None for component in active_components):
            raise ValueError(
                "enabled grouping requires at least one adaptive parameter component."
            )

    @classmethod
    def validate_grouping_expert_input(cls, config, *, path: str) -> None:
        from emperor.augmentations.adaptive_parameters._grouping.options import (
            AdaptiveParameterGroupingScopeOptions,
        )

        cls.validate_grouping_configuration(config)
        grouping = config.grouping_config
        if grouping is not None and (
            grouping.scope is not AdaptiveParameterGroupingScopeOptions.ROWS
            or grouping.chunk_size is None
        ):
            raise ValueError(
                "Routed expert adaptive grouping requires ROWS with chunk_size; "
                f"fixed-count and SEQUENCE grouping are unsupported. Found grouping at {path}."
            )

    @classmethod
    def validate_grouping_sequence_input(
        cls,
        config: "AdaptiveParameterAugmentationConfig",
        *,
        sequence_length: int,
        input_order: str,
        path: str,
    ) -> None:
        cls.validate_grouping_configuration(config)
        grouping = config.grouping_config
        if grouping is None:
            return
        if grouping.scope.name != "SEQUENCE":
            raise ValueError(
                f"{path} requires SEQUENCE grouping for token inputs; ROWS mixes samples."
            )
        if grouping.effective_sequence_length() != sequence_length:
            raise ValueError(
                f"{path} sequence_length={grouping.sequence_length} does not match actual sequence length {sequence_length}."
            )
        if grouping.input_order.name != input_order:
            raise ValueError(
                f"{path} input_order must be {input_order} for this input, received {grouping.input_order.name}."
            )

    @staticmethod
    def _validate_model_config(name: str, model_config: object) -> None:
        if model_config is None:
            return
        from emperor.layers import LayerStackConfig

        if not isinstance(model_config, LayerStackConfig):
            raise TypeError(
                f"{name} must be a LayerStackConfig when provided, "
                f"got {type(model_config).__name__}."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "AdaptiveParameterAugmentation",
        affine_transform_callback,
        weight_params,
        bias_params,
        input_batch,
    ) -> None:
        if not callable(affine_transform_callback):
            raise TypeError(
                "affine_transform_callback must be callable, "
                f"received {type(affine_transform_callback).__name__}."
            )
        cls.validate_input_batch(model, input_batch)
        if (
            model.grouping_config is not None
            and model.grouping_config.chunk_size is not None
            and not input_batch.is_floating_point()
        ):
            raise TypeError(
                "Adaptive parameter grouping requires floating-point input."
            )
        cls.validate_batched_weight_params(model, weight_params, input_batch)
        cls.validate_bias_params(model, bias_params, input_batch)

    @staticmethod
    def validate_grouped_base_parameters(
        weight_params: Tensor | None,
        bias_params: Tensor | None,
    ) -> None:
        if weight_params is not None and weight_params.dim() != 2:
            raise ValueError(
                "Adaptive parameter grouping requires shared two-dimensional base "
                "weights; row-specific base weights are not supported."
            )
        if bias_params is not None and bias_params.dim() != 1:
            raise ValueError(
                "Adaptive parameter grouping requires a shared one-dimensional base "
                "bias; row-specific base bias is not supported."
            )

    @classmethod
    def validate_grouped_forward_inputs(
        cls,
        weight_params: Tensor,
        bias_params: Tensor | None,
    ) -> None:
        cls.validate_grouped_base_parameters(weight_params, bias_params)

    @classmethod
    def validate_generated_parameters(
        cls,
        model: "AdaptiveParameterAugmentation",
        weights: Tensor,
        bias: Tensor | None,
        conditioning_input: Tensor,
    ) -> None:
        cls.validate_batched_weight_params(model, weights, conditioning_input)
        cls.validate_bias_params(model, bias, conditioning_input)
