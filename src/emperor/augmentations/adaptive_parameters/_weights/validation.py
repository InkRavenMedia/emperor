from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from torch.types import Tensor

from emperor._validation import ValidatorBase
from emperor.augmentations.adaptive_parameters._normalization.config import (
    WeightNormalizationConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationPositionOptions,
)
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveGeneratorValidatorBase,
)
from emperor.augmentations.adaptive_parameters._weights.options import (
    LowRankFactorSourceOptions,
)

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._weights.base import (
        DynamicWeightAbstract,
    )
    from emperor.augmentations.adaptive_parameters._weights.config import (
        DiagonallyModulatedLowRankDynamicWeightConfig,
        DynamicWeightConfig,
    )
    from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
        DepthMappingLayer,
    )
    from emperor.layers import LayerStackConfig

    class _NormalizationValidation(Protocol):
        def validate_config(self, cfg: WeightNormalizationConfig) -> None: ...

    class _NormalizationOwner(Protocol):
        VALIDATOR: _NormalizationValidation


class DynamicWeightValidator(AdaptiveGeneratorValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS = {"bank_expansion_factor", "decay_config", "normalization_config"}

    @classmethod
    def validate(cls, model: "DynamicWeightAbstract") -> None:
        cls.validate_generator_config_fields(model.cfg)
        cls.validate_model_config(model.cfg)

    @classmethod
    def validate_generator_config_fields(cls, cfg: "DynamicWeightConfig") -> None:
        super().validate_generator_config_fields(cfg)
        cls.validate_generator_depth(cfg.generator_depth)
        cls.validate_decay_parameters(cfg)
        cls.validate_normalization_config(cfg)
        cls.validate_variant_config(cfg)
        if cfg.normalization_config is not None:
            policy = replace(
                cfg.normalization_config, generator_depth=cfg.generator_depth
            )
            owner = cast("_NormalizationOwner", policy.registry_owner())
            owner.VALIDATOR.validate_config(policy)

    @staticmethod
    def validate_normalization_config(cfg) -> None:
        from .config import (
            BroadcastSumDynamicWeightConfig,
            HypernetworkDynamicWeightConfig,
            LayeredWeightedBankDynamicWeightConfig,
            LowRankDynamicWeightConfig,
            MatrixWeightsMixtureConfig,
            SoftWeightedBankDynamicWeightConfig,
        )

        normalization = cfg.normalization_config
        if normalization is None:
            if isinstance(cfg, BroadcastSumDynamicWeightConfig):
                raise ValueError(
                    "BroadcastSumDynamicWeight requires normalization_config "
                    "to normalize each depth matrix before summing."
                )
            return
        if not isinstance(normalization, WeightNormalizationConfig):
            raise TypeError(
                "normalization_config must be a WeightNormalizationConfig or None."
            )
        if isinstance(
            cfg,
            (
                LayeredWeightedBankDynamicWeightConfig,
                SoftWeightedBankDynamicWeightConfig,
                MatrixWeightsMixtureConfig,
            ),
        ):
            raise ValueError(
                f"{type(cfg).__name__} does not support normalization_config "
                f"(normalization_option={normalization.normalization_option!r})."
            )
        if not isinstance(
            cfg,
            (
                BroadcastSumDynamicWeightConfig,
                LowRankDynamicWeightConfig,
                HypernetworkDynamicWeightConfig,
            ),
        ):
            return
        position = normalization.normalization_position_option
        if (
            position is not None
            and position is not WeightNormalizationPositionOptions.DISABLED
        ):
            raise ValueError(
                f"{type(cfg).__name__} uses a fixed normalization stage; "
                "normalization_position_option must be DISABLED."
            )

    @classmethod
    def validate_variant_config(cls, cfg: "DynamicWeightConfig") -> None:
        from .config import (
            BroadcastSumDynamicWeightConfig,
            LayeredWeightedBankDynamicWeightConfig,
            LowRankDynamicWeightConfig,
            OuterProductDynamicWeightConfig,
            SoftWeightedBankDynamicWeightConfig,
        )

        if (
            isinstance(
                cfg,
                (
                    OuterProductDynamicWeightConfig,
                    BroadcastSumDynamicWeightConfig,
                    LowRankDynamicWeightConfig,
                ),
            )
            and cfg.share_generator_flag
        ):
            cls.validate_square_dimensions(cfg)
        if isinstance(
            cfg,
            (
                LayeredWeightedBankDynamicWeightConfig,
                SoftWeightedBankDynamicWeightConfig,
            ),
        ):
            cls.validate_bank_expansion_factor(cfg)

    @staticmethod
    def validate_square_dimensions(cfg: "DynamicWeightConfig") -> None:
        if cfg.input_dim != cfg.output_dim:
            raise ValueError(
                f"{cfg.registry_owner().__name__} with share_generator_flag=True "
                "requires input_dim == output_dim, "
                f"received input_dim={cfg.input_dim}, "
                f"output_dim={cfg.output_dim}."
            )


class ModulatedLowRankValidator(DynamicWeightValidator):
    OPTIONAL_FIELDS = {
        "decay_config",
        "normalization_config",
        "model_config",
        "input_factor_model_config",
        "output_factor_model_config",
    }

    @classmethod
    def validate_supported_fields(cls, cfg) -> None:
        if cls.unsupported_config_fields(cfg):
            raise ValueError("Modulated low-rank config contains unsupported fields.")

    @classmethod
    def validate(cls, model) -> None:
        cfg = cast("DiagonallyModulatedLowRankDynamicWeightConfig", model.cfg)
        cls.validate_supported_fields(cfg)
        cls.validate_generator_config_fields(cfg)
        cls.validate_active_models(cfg)

    @staticmethod
    def grouping_child_boundaries(
        config: "DiagonallyModulatedLowRankDynamicWeightConfig",
    ) -> dict[str, str]:
        if config.model_config is not None and not config.uses_factor_fallback():
            return {"model_config": "inactive"}
        return {}

    @classmethod
    def validate_active_models(
        cls,
        cfg: "DiagonallyModulatedLowRankDynamicWeightConfig",
        fallback: "LayerStackConfig | None" = None,
    ) -> None:
        if cfg.factor_source is LowRankFactorSourceOptions.SHARED_PARAMETER:
            cls.validate_learned_factor_config(cfg)
        else:
            cls.validate_generated_factor_configs(cfg, fallback)
        cls.validate_generator_stack(cfg.coefficient_model_config)
        assert cfg.coefficient_model_config is not None
        if cfg.coefficient_model_config.hidden_dim is None:
            raise ValueError(
                "coefficient_model_config.hidden_dim is required, received None"
            )

    @staticmethod
    def validate_learned_factor_config(cfg) -> None:
        if cfg.share_generator_flag:
            raise ValueError(
                "share_generator_flag=True requires factor_source=GENERATED."
            )
        for field in ("input_factor_model_config", "output_factor_model_config"):
            if getattr(cfg, field) is not None:
                raise ValueError(f"{field} is invalid for SHARED_PARAMETER.")

    @classmethod
    def validate_generated_factor_configs(cls, cfg, fallback) -> None:
        default_model = cfg.model_config
        if default_model is None:
            default_model = fallback
        if cfg.share_generator_flag:
            cls.validate_shared_factor_model_configs(cfg, default_model)
            return
        for factor_config in (
            cfg.input_factor_model_config,
            cfg.output_factor_model_config,
        ):
            if factor_config is None:
                factor_config = default_model
            cls.validate_generator_stack(factor_config)

    @classmethod
    def validate_shared_factor_model_configs(cls, cfg, default_model) -> None:
        if (
            cfg.input_factor_model_config is not None
            and cfg.output_factor_model_config is not None
            and cfg.input_factor_model_config != cfg.output_factor_model_config
        ):
            raise ValueError(
                "share_generator_flag=True requires matching input and output "
                "factor model configs when both are supplied."
            )
        if (
            cfg.input_factor_model_config is None
            and cfg.output_factor_model_config is None
        ):
            cls.validate_generator_stack(default_model)
            return
        for factor_config in (
            cfg.input_factor_model_config,
            cfg.output_factor_model_config,
        ):
            if factor_config is not None:
                cls.validate_generator_stack(factor_config)

    @classmethod
    def validate_forward_inputs(cls, model, weight_params, context) -> None:
        cls.validate_input_batch(model, context)
        cls.validate_batched_weight_params(model, weight_params, context)


class DepthMappingValidator(AdaptiveGeneratorValidatorBase, ValidatorBase):
    OPTIONAL_FIELDS: set[str] = set()

    @classmethod
    def validate(cls, model: "DepthMappingLayer") -> None:
        cls.validate_required_fields(model.cfg)
        cls.validate_field_types(model.cfg)
        cls.validate_dimensions(
            input_dim=model.cfg.input_dim,
            output_dim=model.cfg.output_dim,
        )
        cls.validate_generator_depth(model.cfg.generator_depth)

    @staticmethod
    def validate_input_is_2d(
        input_batch: Tensor,
        input_dim: int | None = None,
    ) -> None:
        if not isinstance(input_batch, Tensor):
            raise TypeError(
                "DepthMappingLayerStack input must be a Tensor, "
                f"received {type(input_batch).__name__}."
            )
        if input_batch.dim() != 2:
            raise ValueError(
                "DepthMappingLayerStack expects a 2D input tensor "
                "(batch_size, features), "
                f"received a {input_batch.dim()}D tensor with shape "
                f"{tuple(input_batch.shape)}."
            )
        if input_dim is not None and input_batch.shape[-1] != input_dim:
            raise ValueError(
                "DepthMappingLayerStack input feature dimension must match "
                "input_dim, "
                f"received input_dim={input_dim} and input shape "
                f"{tuple(input_batch.shape)}."
            )

    @classmethod
    def validate_source_stack_config(cls, model_config: "LayerStackConfig") -> None:
        cls.validate_inner_model_is_linear_layer_config(model_config)
        cls.validate_layer_config_has_no_gate_or_halting(model_config)

    @staticmethod
    def validate_inner_model_is_linear_layer_config(
        model_config: "LayerStackConfig",
    ) -> None:
        from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
            DepthMappingLayerConfig,
        )
        from emperor.linears import LinearLayerConfig

        if model_config.layer_config is None:
            raise ValueError("model_config.layer_config is required for depth mapping.")
        inner_config = model_config.layer_config.layer_model_config
        # Mapping copies only the base affine fields. Converting a specialized
        # layer would silently discard its computation and child settings.
        if type(inner_config) not in (LinearLayerConfig, DepthMappingLayerConfig):
            raise TypeError(
                "model_config.layer_config.layer_model_config must be a "
                "LinearLayerConfig, "
                f"received {type(inner_config).__name__}."
            )

    @staticmethod
    def validate_layer_config_has_no_gate_or_halting(
        model_config: "LayerStackConfig",
    ) -> None:
        layer_config = model_config.layer_config
        for owner, name in (
            (layer_config, "gate_config"),
            (model_config, "shared_gate_config"),
            (layer_config, "halting_config"),
            (model_config, "shared_halting_config"),
            (layer_config, "memory_config"),
            (model_config, "shared_memory_config"),
        ):
            if getattr(owner, name) is not None:
                raise ValueError(
                    f"DepthMappingLayerStack does not support {name}. Set {name} to None."
                )


class MatrixWeightsMixtureValidator(DynamicWeightValidator):
    @classmethod
    def validate(cls, model) -> None:
        cls.validate_initialization_config(model.cfg)

    @classmethod
    def validate_initialization_config(cls, cfg) -> None:
        if cls.unsupported_config_fields(cfg):
            raise ValueError(
                "Complete parameter bank config contains unsupported fields."
            )
        cls.validate_matrix_mixture_dimensions(cfg)
        cls.validate_field_types(cfg)
        cls.validate_normalization_config(cfg)
        cls.validate_decay_parameters(cfg)
        cls.validate_generator_stack(cfg.model_config)

    @classmethod
    def validate_forward_inputs(cls, model, weight_params, context) -> None:
        cls.validate_matrix_mixture_context(model, context)
        cls.validate_batched_weight_params(model, weight_params, context)
