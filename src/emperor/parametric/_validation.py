from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor

from emperor._validation import ValidatorBase
from emperor.compression import CompressionAxisOptions, CompressionConfig
from emperor.layers import Layer, LayerState
from emperor.parametric._config import (
    AdaptiveRouterOptions,
    ParametricLayerConfig,
    ParametricLayerHandlerConfig,
)
from emperor.parametric._mixtures.config import (
    AdaptiveMixtureConfig,
    GeneratorBiasMixtureConfig,
    GeneratorWeightsMixtureConfig,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    VectorWeightsMixtureConfig,
)
from emperor.parametric._mixtures.validation import ParametricDimensionValidator

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.parametric._handlers import (
        ParameterHandlerBase,
    )
    from emperor.parametric._layer import ParametricLayer

    class _AugmentationValidation(Protocol):
        def validate_grouping_configuration(
            self, config: AdaptiveParameterAugmentationConfig
        ) -> None: ...
        def validate_generator_templates(
            self, config: AdaptiveParameterAugmentationConfig
        ) -> None: ...

    class _AugmentationOwner(Protocol):
        VALIDATOR: _AugmentationValidation


class ParametricLayerValidator(ParametricDimensionValidator):
    OPTIONAL_FIELDS = {"bias_mixture_config"}

    @classmethod
    def validate(cls, model: "ParametricLayer") -> None:
        cls.validate_config(model.cfg)

    @classmethod
    def validate_config(cls, model: ParametricLayerConfig) -> None:
        cls.validate_required_fields(model)
        cls.validate_field_types(model)
        cls.validate_dimensions(
            input_dim=model.input_dim,
            output_dim=model.output_dim,
        )
        cls._validate_positive_integer("input_dim", model.input_dim)
        cls._validate_positive_integer("output_dim", model.output_dim)
        cls._validate_weight_mixture_config(model.weight_mixture_config)
        cls._validate_bias_mixture_config(model.bias_mixture_config)
        cls._validate_router_and_sampler_configs(model)
        cls._validate_routing_initialization_mode(model)
        cls._validate_sampler_matches_mixtures(model)
        cls._validate_router_matches_sampler(model)
        cls._validate_vector_shared_router(model)
        cls._validate_adaptive_augmentation_config(model)
        cls._validate_generator_routing(model)

    @staticmethod
    def validate_forward_inputs(input_batch: Tensor, expected_input_dim: int) -> None:
        if not isinstance(input_batch, Tensor):
            raise TypeError(
                f"input_batch must be a Tensor, received {type(input_batch).__name__}."
            )
        if input_batch.dim() != 2:
            raise ValueError(
                "Input must be a 2D matrix (batch, input_dim), "
                f"got {input_batch.dim()}D tensor with shape "
                f"{tuple(input_batch.shape)}."
            )
        if input_batch.shape[-1] != expected_input_dim:
            raise ValueError(
                "Input feature dimension must match input_dim, "
                f"received input_dim={expected_input_dim} and input shape "
                f"{tuple(input_batch.shape)}."
            )

    @staticmethod
    def _validate_weight_mixture_config(
        config: AdaptiveMixtureConfig | MatrixWeightsMixtureConfig,
    ) -> None:
        weight_configs = (
            VectorWeightsMixtureConfig,
            MatrixWeightsMixtureConfig,
            GeneratorWeightsMixtureConfig,
        )
        if not isinstance(config, weight_configs):
            raise TypeError(
                "weight_mixture_config must be a weight mixture config, "
                f"got {type(config).__name__}."
            )

    @staticmethod
    def _validate_bias_mixture_config(
        config: AdaptiveMixtureConfig | MatrixBiasMixtureConfig | None,
    ) -> None:
        if config is None:
            return
        bias_configs = (MatrixBiasMixtureConfig, GeneratorBiasMixtureConfig)
        if not isinstance(config, bias_configs):
            raise TypeError(
                "bias_mixture_config must be None or a bias mixture config, "
                f"got {type(config).__name__}."
            )

    @staticmethod
    def _validate_router_and_sampler_configs(model: ParametricLayerConfig) -> None:
        from emperor.sampler import (
            BranchRouterConfig,
            CentroidRouterConfig,
            RouterConfig,
            SamplerConfig,
        )

        if not isinstance(model.router_config, RouterConfig):
            raise TypeError(
                "router_config must be a RouterConfig for ParametricLayer, "
                f"got {type(model.router_config).__name__}."
            )
        if not isinstance(model.sampler_config, SamplerConfig):
            raise TypeError(
                "sampler_config must be a SamplerConfig for ParametricLayer, "
                f"got {type(model.sampler_config).__name__}."
            )
        if any(
            isinstance(router, (BranchRouterConfig, CentroidRouterConfig))
            for router in (model.router_config, model.sampler_config.router_config)
        ):
            raise ValueError("Parametric mixtures require their own parameter router.")

    @staticmethod
    def _validate_routing_initialization_mode(model: ParametricLayerConfig) -> None:
        if not isinstance(model.routing_initialization_mode, AdaptiveRouterOptions):
            raise TypeError(
                "routing_initialization_mode must be an AdaptiveRouterOptions "
                "value for ParametricLayer, "
                f"got {type(model.routing_initialization_mode).__name__}."
            )

    @classmethod
    def _validate_router_matches_sampler(cls, model: ParametricLayerConfig) -> None:
        cls._validate_count_match(
            "router_config.num_experts",
            model.router_config.num_experts,
            "sampler_config.num_experts",
            model.sampler_config.num_experts,
        )
        if model.router_config.noisy_topk_flag != model.sampler_config.noisy_topk_flag:
            raise ValueError(
                "router_config.noisy_topk_flag must match "
                "sampler_config.noisy_topk_flag, received "
                f"{model.router_config.noisy_topk_flag} and "
                f"{model.sampler_config.noisy_topk_flag}."
            )

    @classmethod
    def _validate_sampler_matches_mixtures(cls, model: ParametricLayerConfig) -> None:
        sampler_config = model.sampler_config
        cls._validate_count_match(
            "sampler_config.top_k",
            sampler_config.top_k,
            "weight_mixture_config.top_k",
            model.weight_mixture_config.top_k,
        )
        cls._validate_count_match(
            "sampler_config.num_experts",
            sampler_config.num_experts,
            "weight_mixture_config.num_experts",
            model.weight_mixture_config.num_experts,
        )
        if model.bias_mixture_config is None:
            return
        cls._validate_count_match(
            "sampler_config.top_k",
            sampler_config.top_k,
            "bias_mixture_config.top_k",
            model.bias_mixture_config.top_k,
        )
        cls._validate_count_match(
            "sampler_config.num_experts",
            sampler_config.num_experts,
            "bias_mixture_config.num_experts",
            model.bias_mixture_config.num_experts,
        )

    @staticmethod
    def _validate_count_match(
        left_name: str,
        left_value: int,
        right_name: str,
        right_value: int,
    ) -> None:
        if left_value != right_value:
            raise ValueError(
                f"{left_name} must match {right_name}, received "
                f"{left_value} and {right_value}."
            )

    @staticmethod
    def _validate_vector_shared_router(model: ParametricLayerConfig) -> None:
        if not isinstance(model.weight_mixture_config, VectorWeightsMixtureConfig):
            return
        if model.routing_initialization_mode != AdaptiveRouterOptions.SHARED_ROUTER:
            return
        raise ValueError(
            "VectorWeightsMixtureConfig does not support SHARED_ROUTER routing."
        )

    @staticmethod
    def _validate_adaptive_augmentation_config(model: ParametricLayerConfig) -> None:
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterAugmentationConfig,
        )
        from emperor.augmentations.adaptive_parameters import (
            MatrixBiasMixtureConfig as AdaptiveMatrixBiasMixtureConfig,
        )
        from emperor.augmentations.adaptive_parameters import (
            MatrixWeightsMixtureConfig as AdaptiveMatrixWeightsMixtureConfig,
        )

        if not isinstance(
            model.adaptive_augmentation_config, AdaptiveParameterAugmentationConfig
        ):
            raise TypeError(
                "adaptive_augmentation_config must be an "
                "AdaptiveParameterAugmentationConfig for ParametricLayer, "
                f"got {type(model.adaptive_augmentation_config).__name__}."
            )
        owner = cast(
            "_AugmentationOwner", model.adaptive_augmentation_config.registry_owner()
        )
        augmentation_validator = owner.VALIDATOR
        if isinstance(
            model.adaptive_augmentation_config.weight_config,
            AdaptiveMatrixWeightsMixtureConfig,
        ):
            raise ValueError(
                "ParametricLayer already owns generated parameters; weight_config cannot replace them in its application augmentation."
            )
        if isinstance(
            model.adaptive_augmentation_config.bias_config,
            AdaptiveMatrixBiasMixtureConfig,
        ):
            raise ValueError(
                "ParametricLayer does not support adaptive MatrixBiasMixtureConfig; "
                "use its parametric bias_mixture_config instead."
            )
        augmentation_validator.validate_grouping_configuration(
            model.adaptive_augmentation_config
        )
        if model.adaptive_augmentation_config.grouping_config is not None:
            raise ValueError(
                "ParametricLayer does not support adaptive parameter grouping: "
                "its primary parameters are already generated per input row."
            )
        if (
            model.bias_mixture_config is not None
            and model.adaptive_augmentation_config.bias_config is not None
        ):
            raise ValueError(
                "adaptive_augmentation_config.bias_config can only be used when "
                "bias_mixture_config is None."
            )
        augmentation_validator.validate_generator_templates(
            replace(
                model.adaptive_augmentation_config,
                input_dim=model.input_dim,
                output_dim=model.output_dim,
            )
        )

    @staticmethod
    def _validate_generator_routing(model: ParametricLayerConfig) -> None:
        from emperor.experts import (
            RoutingInitializationMode,
            TokenMixtureOfExpertsConfig,
        )

        generator_mixtures = (
            ("weight_mixture_config", model.weight_mixture_config),
            ("bias_mixture_config", model.bias_mixture_config),
        )
        for field_name, mixture_config in generator_mixtures:
            if not isinstance(
                mixture_config,
                (GeneratorWeightsMixtureConfig, GeneratorBiasMixtureConfig),
            ):
                continue
            generator_config = mixture_config.generator_config
            if not isinstance(generator_config, TokenMixtureOfExpertsConfig):
                raise TypeError(
                    "generator_config must be a TokenMixtureOfExpertsConfig for "
                    "generator mixtures, "
                    f"got {type(generator_config).__name__}."
                )
            nested_mode = generator_config.routing_initialization_mode
            if not isinstance(nested_mode, RoutingInitializationMode):
                raise TypeError(
                    f"{field_name}.generator_config.routing_initialization_mode "
                    "must be a RoutingInitializationMode value, "
                    f"got {type(nested_mode).__name__}."
                )

            if (
                model.routing_initialization_mode
                == AdaptiveRouterOptions.INDEPENDENT_ROUTER
            ):
                if (
                    isinstance(mixture_config, GeneratorWeightsMixtureConfig)
                    and mixture_config.weighted_parameters_flag is True
                ):
                    raise ValueError(
                        "GeneratorWeightsMixtureConfig with "
                        "weighted_parameters_flag=True requires SHARED_ROUTER "
                        "routing."
                    )
                if nested_mode != RoutingInitializationMode.LAYER:
                    raise ValueError(
                        f"{field_name}.generator_config."
                        "routing_initialization_mode must be "
                        "RoutingInitializationMode.LAYER when ParametricLayer uses "
                        "INDEPENDENT_ROUTER, "
                        f"received {nested_mode}."
                    )
                continue

            generator_forces_external_routing = (
                isinstance(mixture_config, GeneratorWeightsMixtureConfig)
                and mixture_config.weighted_parameters_flag is True
            )
            if (
                not generator_forces_external_routing
                and nested_mode == RoutingInitializationMode.LAYER
            ):
                raise ValueError(
                    f"{field_name}.generator_config.routing_initialization_mode "
                    "must use external routing when ParametricLayer uses "
                    f"SHARED_ROUTER, received {nested_mode}."
                )

    @staticmethod
    def validate_generator_weight_config(config: object) -> None:
        if not isinstance(config, GeneratorWeightsMixtureConfig):
            raise TypeError(
                "weight_mixture_config must be a supported parametric weight config, "
                f"got {type(config).__name__}."
            )


class ParametricHandlerValidator(ValidatorBase):
    @classmethod
    def validate(cls, model: "ParameterHandlerBase") -> None:
        cls._validate_parameter_handler(model)

    @staticmethod
    def _validate_parameter_handler(model: "ParameterHandlerBase") -> None:
        if not isinstance(model.cfg, ParametricLayerConfig):
            raise TypeError(
                "ParameterHandlerBase cfg must be ParametricLayerConfig, "
                f"got {type(model.cfg).__name__}."
            )
        if model.router_config is None or model.sampler_config is None:
            raise ValueError(
                "router_config and sampler_config are required for parametric routing."
            )
        if isinstance(model.weight_mixture_config, VectorWeightsMixtureConfig):
            if model.routing_initialization_mode == AdaptiveRouterOptions.SHARED_ROUTER:
                raise ValueError(
                    "VectorWeightsMixtureConfig does not support SHARED_ROUTER routing."
                )


class ParametricLayerHandlerValidator(Layer.VALIDATOR):
    @staticmethod
    def validate_compression(
        config: ParametricLayerHandlerConfig, compression: CompressionConfig
    ) -> None:
        if compression.axis is not CompressionAxisOptions.FEATURE:
            raise ValueError("Parametric layers require FEATURE compression.")

    @classmethod
    def validate(cls, model: Layer) -> None:
        super().validate(model)
        cls._validate_layer_handler(model)

    @staticmethod
    def validate_state(state: LayerState) -> None:
        if not isinstance(state, LayerState):
            raise TypeError(
                "state must be a LayerState for ParametricLayerHandler, "
                f"got {type(state).__name__}."
            )
        if not isinstance(state.hidden, Tensor):
            raise TypeError(
                "state.hidden must be a Tensor for ParametricLayerHandler, "
                f"got {type(state.hidden).__name__}."
            )

    @staticmethod
    def _validate_layer_handler(model: Layer) -> None:
        if not isinstance(model.cfg, ParametricLayerHandlerConfig):
            raise TypeError(
                "ParametricLayerHandler cfg must be ParametricLayerHandlerConfig, "
                f"got {type(model.cfg).__name__}."
            )
        layer_model_config = getattr(
            model, "layer_model_config", model.cfg.layer_model_config
        )
        if not isinstance(layer_model_config, ParametricLayerConfig):
            raise TypeError(
                "ParametricLayerHandler.layer_model_config must be "
                f"ParametricLayerConfig, got {type(layer_model_config).__name__}."
            )
