"""Preflight for configurable pointwise models shared by attention and token mixers."""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from emperor._validation import ConfigurationVisit

if TYPE_CHECKING:
    from emperor.attention._config import ProjectionTemplates
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.experts import (
        MixtureOfExpertsModelConfig,
        SoftMixtureOfExpertsConfig,
        TokenMixtureOfExpertsConfig,
    )
    from emperor.halting import HaltingConfig
    from emperor.layers import LayerConfig, LayerStackConfig, RecurrentCompositionConfig
    from emperor.sampler import RouterConfig, SamplerConfig

    class _TokenExpertValidation(Protocol):
        def validate_sampler(
            self, cfg: TokenMixtureOfExpertsConfig, *, input_dim: int
        ) -> None: ...

    class _TokenExpertOwner(Protocol):
        VALIDATOR: _TokenExpertValidation

    class _SoftExpertValidation(Protocol):
        def validate_outer_stack(self, stack: LayerStackConfig) -> None: ...

    class _ExpertValidation(Protocol):
        SOFT_MOE_VALIDATOR: _SoftExpertValidation

        def validate_expert_template(self, stack: LayerStackConfig) -> None: ...
        def validate_expert_leaf_configuration(
            self, stack: LayerStackConfig, leaf_config: object
        ) -> None: ...

    class _RecurrentValidation(Protocol):
        def validate_config(self, cfg: RecurrentCompositionConfig) -> None: ...

    class _HaltingValidation(Protocol):
        def validate_config(self, cfg: HaltingConfig) -> None: ...

    class _HaltingOwner(Protocol):
        VALIDATOR: _HaltingValidation

    class _RouterDimensions(Protocol):
        output_dim: int

    class _ExpertOwner(Protocol):
        VALIDATOR: _ExpertValidation

    class _RecurrentOwner(Protocol):
        VALIDATOR: _RecurrentValidation


class ProjectionTemplateValidator:
    PROJECTION_ROLES: tuple[str, ...] = ()

    @staticmethod
    def is_projection_template(value: object) -> bool:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
        from emperor.linears import LinearLayerConfig

        return isinstance(
            value,
            (
                LayerStackConfig,
                RecurrentCompositionConfig,
                LinearLayerConfig,
                MixtureOfExpertsModelConfig,
            ),
        )

    @classmethod
    def validate_projection_roles(cls, cfg: "ProjectionTemplates") -> None:
        from emperor.layers import RecurrentCompositionConfig

        shapes = cfg.projection_shapes()
        for role in (*cls.PROJECTION_ROLES, "projection"):
            name = f"{role}_model_config"
            template = getattr(cfg, name)
            if template is None:
                continue
            if not cls.is_projection_template(template):
                raise TypeError(
                    f"{name} requires a linear layer, layer stack, recurrent composition or expert model config."
                )
            if role != "projection" and role not in shapes:
                raise ValueError(f"{name} is unused by this projection strategy.")
        for name, child in cfg.projection_roots().items():
            cls.validate_independent_rows(child, f"{type(cfg).__name__}.{name}")
        checked: set[tuple[int, int, int]] = set()
        for role, (inputs, outputs) in shapes.items():
            template = cfg.projection_template(role)
            if template is None:
                raise ValueError(
                    f"projection_model_config is required for the {role} projection."
                )
            if isinstance(template, RecurrentCompositionConfig) and role in (
                "qkv",
                "key_value",
            ):
                # The Self validator owns the existing fused-strategy error.
                continue
            signature = (id(template), inputs, outputs)
            if signature not in checked:
                cls.validate_projection_state(template, cfg.projection_field(role))
                cls.validate_projection_stack(template, inputs, outputs)
                checked.add(signature)

    @staticmethod
    def validate_projection_state(template: object, path: str) -> None:
        from emperor.experts import (
            MixtureOfExpertsLayerConfig,
            MixtureOfExpertsModelConfig,
            RoutingInitializationMode,
            TokenMixtureOfExpertsConfig,
        )
        from emperor.layers import LayerStackConfig

        if isinstance(template, LayerStackConfig) and isinstance(
            template.layer_config, MixtureOfExpertsLayerConfig
        ):
            raise ValueError(
                f"{path} requires a MixtureOfExpertsModelConfig to carry expert assignments."
            )
        if isinstance(template, MixtureOfExpertsModelConfig) and isinstance(
            template.stack_config, LayerStackConfig
        ):
            leaf = getattr(
                template.stack_config.layer_config, "layer_model_config", None
            )
            if isinstance(leaf, TokenMixtureOfExpertsConfig) and (
                leaf.routing_initialization_mode is RoutingInitializationMode.DISABLED
                or leaf.compute_expert_mixture_flag is not True
            ):
                raise ValueError(
                    f"{path} requires internal routing and a reduced mixture per token."
                )

    @staticmethod
    def validate_projection_layer_binding(layer: "LayerConfig") -> None:
        from emperor.experts import MixtureOfExpertsConfig, MixtureOfExpertsModelConfig
        from emperor.layers import LayerConfig, LayerStackConfig
        from emperor.parametric import (
            ParametricLayerConfig,
            ParametricLayerHandlerConfig,
        )

        child = layer.layer_model_config
        if isinstance(layer, ParametricLayerHandlerConfig) != isinstance(
            child, ParametricLayerConfig
        ):
            raise TypeError(
                "ParametricLayerHandlerConfig requires a ParametricLayerConfig "
                "as layer_model_config to unpack its output, routing mask and loss."
            )
        if type(layer) is not LayerConfig:
            return
        # A plain Layer passes a tensor to its child. Only a recurrent
        # composition has a special handoff for a nested LayerState.
        if isinstance(child, MixtureOfExpertsConfig):
            raise TypeError(
                "An expert layer_model_config requires MixtureOfExpertsLayerConfig "
                "inside a MixtureOfExpertsModelConfig."
            )
        if isinstance(
            child, (LayerConfig, LayerStackConfig, MixtureOfExpertsModelConfig)
        ):
            raise TypeError(
                f"{type(child).__name__} requires a LayerState. Use it at the "
                "model boundary instead of a plain LayerConfig.layer_model_config."
            )

    @classmethod
    def validate_projection_stack(
        cls, template: object, input_dim: int, output_dim: int
    ) -> None:
        from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
        from emperor.experts import (
            MixtureOfExpertsLayerConfig,
            MixtureOfExpertsModelConfig,
            TokenMixtureOfExpertsConfig,
        )
        from emperor.layers import (
            Layer,
            LayerConfig,
            LayerStack,
            LayerStackConfig,
            RecurrentCompositionConfig,
        )
        from emperor.linears import LinearAbstract, LinearLayerConfig
        from emperor.parametric import (
            ParametricLayer,
            ParametricLayerConfig,
            ParametricLayerHandlerConfig,
        )

        if isinstance(template, LinearLayerConfig):
            linear = replace(template, input_dim=input_dim, output_dim=output_dim)
            owner = linear.registry_owner()
            if not issubclass(owner, LinearAbstract):
                raise TypeError(
                    f"{type(linear).__name__} must build a LinearAbstract "
                    "with one output row per token."
                )
            if isinstance(linear, AdaptiveLinearLayerConfig):
                linear.VALIDATOR.validate_config(
                    linear, input_dim=input_dim, output_dim=output_dim
                )
                cls.validate_projection_generators(
                    linear.adaptive_augmentation_config, input_dim, output_dim
                )
            else:
                owner.VALIDATOR.validate_required_fields(linear)
                owner.VALIDATOR.validate_field_types(linear)
        elif isinstance(template, ParametricLayerConfig):
            parametric = replace(template, input_dim=input_dim, output_dim=output_dim)
            cast(
                type[ParametricLayer], parametric.registry_owner()
            ).VALIDATOR.validate_config(parametric)
            cls.validate_projection_generators(
                parametric.adaptive_augmentation_config, input_dim, output_dim
            )
        elif type(template) is LayerConfig or isinstance(
            template, (MixtureOfExpertsLayerConfig, ParametricLayerHandlerConfig)
        ):
            layer = replace(template, input_dim=input_dim, output_dim=output_dim)
            layer_owner = cast(type[Layer], layer.registry_owner())
            layer_owner.VALIDATOR.validate_config(layer)
            cls.validate_projection_layer_binding(layer)
            cls.validate_projection_halting(layer.halting_config, output_dim)
            cls.validate_projection_stack(
                layer.layer_model_config, *cls.projection_layer_widths(layer)
            )
        elif isinstance(template, LayerStackConfig):
            stack = replace(template, input_dim=input_dim, output_dim=output_dim)
            owner = cast(type[LayerStack], stack.registry_owner())
            owner.VALIDATOR.validate_config(stack)
            cls.validate_projection_halting(
                stack.shared_halting_config,
                cast(int, stack.processing_config().output_dim),
            )
            for child in owner.resolved_layer_configs(stack):
                cls.validate_projection_stack(
                    child, cast(int, child.input_dim), cast(int, child.output_dim)
                )
        elif isinstance(template, RecurrentCompositionConfig):
            if input_dim != output_dim:
                raise ValueError(
                    "Projection input_dim and output_dim must be equal for recurrent composition."
                )
            recurrent = replace(template, input_dim=input_dim, output_dim=output_dim)
            cast(
                "_RecurrentOwner", recurrent.registry_owner()
            ).VALIDATOR.validate_config(recurrent)
            cls.validate_projection_halting(recurrent.halting_config, output_dim)
            for block in recurrent.transition_configs():
                cls.validate_projection_state(block, "recurrent transition")
                cls.validate_projection_stack(block, input_dim, output_dim)
        elif isinstance(template, TokenMixtureOfExpertsConfig):
            cls.validate_projection_stack(
                template.expert_model_config, input_dim, output_dim
            )
        elif isinstance(template, MixtureOfExpertsModelConfig):
            cls.validate_projection_experts(template, input_dim, output_dim)

    @classmethod
    def validate_projection_generators(
        cls,
        augmentation: "AdaptiveParameterAugmentationConfig | None",
        input_dim: int,
        output_dim: int,
    ) -> None:
        from emperor.halting import HaltingConfig
        from emperor.linears import LinearLayer

        # The augmentation owner checks the depth mappings and matrix mixtures.
        # These generators consume hidden values without returning a child loss.
        assert augmentation is not None
        for name, generator, widths in augmentation.hidden_generator_shapes(
            input_dim, output_dim
        ):
            layer = generator.layer_config
            if (
                layer is None
                or layer.layer_model_config is None
                or not issubclass(
                    layer.layer_model_config.registry_owner(), LinearLayer
                )
            ):
                raise TypeError(
                    f"{name}.model_config requires a layer_config wrapping a LinearLayer."
                )
            for visit in ConfigurationVisit.walk(generator, f"{name}.model_config"):
                if isinstance(visit.config, HaltingConfig):
                    cls.validate_projection_halting(visit.config, widths[0])
                if cls.has_auxiliary_loss(visit.config):
                    raise ValueError(
                        f"{visit.path} cannot carry an auxiliary loss inside a hidden-only adaptive generator."
                    )
            for width in widths:
                cls.validate_projection_stack(generator, input_dim, width)

    @staticmethod
    def projection_layer_widths(layer: "LayerConfig") -> tuple[int, int]:
        from emperor.compression import CompressionAxisOptions

        compression = layer.compression_config
        if (
            compression is not None
            and compression.axis is CompressionAxisOptions.FEATURE
        ):
            width = cast(int, compression.max_slots)
            return width, width
        return cast(int, layer.input_dim), cast(int, layer.output_dim)

    @classmethod
    def validate_projection_experts(
        cls, template: "MixtureOfExpertsModelConfig", input_dim: int, output_dim: int
    ) -> None:
        from emperor.experts import (
            RoutingInitializationMode,
            SoftMixtureOfExpertsConfig,
            TokenMixtureOfExpertsConfig,
        )
        from emperor.layers import LayerStack, LayerStackConfig

        if not isinstance(template.stack_config, LayerStackConfig):
            raise TypeError(
                "An expert projection needs a LayerStackConfig as stack_config."
            )
        stack = replace(
            template.stack_config, input_dim=input_dim, output_dim=output_dim
        )
        cls.validate_projection_stack(stack, input_dim, output_dim)
        expert_validator = cast("_ExpertOwner", template.registry_owner()).VALIDATOR
        expert_validator.validate_expert_template(stack)
        assert stack.layer_config is not None
        leaf = stack.layer_config.layer_model_config
        expert_validator.validate_expert_leaf_configuration(stack, leaf)
        stack_owner = cast(type[LayerStack], stack.registry_owner())
        if isinstance(leaf, SoftMixtureOfExpertsConfig):
            # Mixer can route channel vectors through a Soft MoE stack.
            expert_validator.SOFT_MOE_VALIDATOR.validate_outer_stack(stack)
            for child in stack_owner.resolved_layer_configs(stack):
                cls.validate_soft_expert_projections(
                    leaf, *cls.projection_layer_widths(child)
                )
            return
        assert isinstance(leaf, TokenMixtureOfExpertsConfig)
        if leaf.routing_initialization_mode is RoutingInitializationMode.SHARED:
            # The shared router precedes both kinds of feature compression.
            owner = cast("_TokenExpertOwner", leaf.registry_owner())
            owner.VALIDATOR.validate_sampler(leaf, input_dim=input_dim)
            widths = {input_dim}
        else:
            # The expert owner has checked the sampler on each layer.
            widths = {
                cls.projection_layer_widths(child)[0]
                for child in stack_owner.resolved_layer_configs(stack)
            }
        sampler = leaf.resolve_sampler_config()
        for width in widths:
            cls.validate_router_geometry(sampler, width)

    @classmethod
    def validate_soft_expert_projections(
        cls, experts: "SoftMixtureOfExpertsConfig", input_dim: int, output_dim: int
    ) -> None:
        cls.validate_projection_stack(
            experts.expert_model_config, input_dim, output_dim
        )
        # Soft routing reuses the expert's linear template in a separate
        # scoring stack. Its output width is the total number of slots.
        resolved = replace(experts, input_dim=input_dim, output_dim=output_dim)
        router = cast("RouterConfig", resolved.resolve_router_config().router_config)
        cls.validate_independent_rows(router, "experts_config.router_config")
        slot_count = cast(int, experts.num_experts) * cast(
            int, experts.slots_per_expert
        )
        cls.validate_projection_stack(router.model_config, input_dim, slot_count)

    @staticmethod
    def validate_projection_halting(
        controller: "HaltingConfig | None", output_dim: int
    ) -> None:
        if controller is None:
            return
        owner = cast("_HaltingOwner", controller.registry_owner())
        owner.VALIDATOR.validate_config(replace(controller, input_dim=output_dim))

    @classmethod
    def validate_router_geometry(cls, sampler: "SamplerConfig", input_dim: int) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.layers import LayerStackConfig

        router = sampler.router_config
        # The sampler owner checks its router before binding the scoring model.
        assert router is not None
        model = router.model_config
        dimensions = cast(
            "_RouterDimensions", router.model_dimension_overrides(input_dim)
        )
        output_dim = dimensions.output_dim
        if isinstance(model, MixtureOfExpertsModelConfig) and isinstance(
            model.stack_config, LayerStackConfig
        ):
            # RouterModel.build overrides top-level dimensions only.
            for field, width in (("input_dim", input_dim), ("output_dim", output_dim)):
                if getattr(model.stack_config, field) != width:
                    raise ValueError(
                        f"router_config.model_config.stack_config.{field} must match the router's {field}={width}."
                    )
        cls.validate_projection_stack(model, input_dim, output_dim)

    @staticmethod
    def validate_pointwise_projection(config: object, path: str) -> None:
        from emperor.attention._config import (
            MixerAttentionConfig,
            MultiHeadAttentionConfig,
            TokenMixerConfig,
        )
        from emperor.compression import CompressionAxisOptions, CompressionConfig
        from emperor.experts import SoftMixtureOfExpertsConfig

        if isinstance(
            config,
            (
                MultiHeadAttentionConfig,
                MixerAttentionConfig,
                TokenMixerConfig,
                SoftMixtureOfExpertsConfig,
            ),
        ) or (
            isinstance(config, CompressionConfig)
            and config.axis is not CompressionAxisOptions.FEATURE
        ):
            raise ValueError(
                f"{path} cannot mix sequences on flattened attention projection rows."
            )

    @staticmethod
    def couples_projection_rows(config: object) -> bool:
        from emperor.experts import SparseTopKMixtureOfExpertsConfig
        from emperor.sampler import SamplerConfig

        return (isinstance(config, SamplerConfig) and config.couples_rows) or (
            isinstance(config, SparseTopKMixtureOfExpertsConfig)
            and bool(config.capacity_factor)
        )

    @classmethod
    def validate_independent_rows(cls, child: object, path: str) -> None:
        for visit in ConfigurationVisit.walk(child, path):
            cls.validate_pointwise_projection(visit.config, visit.path)
            cls.validate_independent_routing(visit.config, visit.path)

    @classmethod
    def validate_independent_routing(cls, config: object, path: str) -> None:
        cls.validate_projection_routing(config, path)
        if cls.couples_projection_rows(config):
            raise ValueError(
                f"{path} requires independent token routing on flattened projection rows."
            )

    @staticmethod
    def has_auxiliary_loss(config: object) -> bool:
        from emperor.halting import HaltingConfig
        from emperor.sampler import SamplerConfig

        if isinstance(config, HaltingConfig):
            return bool(config.ponder_cost_weight)
        return isinstance(config, SamplerConfig) and any(
            (
                config.coefficient_of_variation_loss_weight,
                config.switch_loss_weight,
                config.zero_centred_loss_weight,
                config.mutual_information_loss_weight,
            )
        )

    @classmethod
    def needs_active_queries(cls, config: object) -> bool:
        from emperor.sampler import SamplerConfig

        return cls.has_auxiliary_loss(config) or (
            isinstance(config, SamplerConfig) and config.balancing_config is not None
        )

    @classmethod
    def validate_descendant_template(cls, config: object) -> None:
        from emperor.layers import Layer, LayerStack, LayerStackConfig
        from emperor.linears import LinearAbstract, LinearLayerConfig

        if isinstance(config, LayerStackConfig):
            # Generator, router and expert owners supply their own outer widths.
            # Resolve the depth and final-layer overrides at the hidden width
            # for field checks only. Leave geometry to the binding owner.
            owner = cast(type[LayerStack], config.registry_owner())
            stack = replace(
                config, input_dim=config.hidden_dim, output_dim=config.hidden_dim
            )
            validator = owner.VALIDATOR
            validator.validate_required_fields(stack)
            validator.validate_field_types(stack)
            validator.validate_dimensions(
                num_layers=cast(int, stack.num_layers),
                hidden_dim=cast(int, stack.hidden_dim),
            )
            for layer in owner.resolved_layer_configs(stack):
                cast(
                    type[Layer], layer.registry_owner()
                ).VALIDATOR.validate_template_fields(layer)
                cls.validate_projection_layer_binding(layer)
                leaf = layer.layer_model_config
                if isinstance(leaf, LinearLayerConfig):
                    linear = replace(
                        leaf, input_dim=layer.input_dim, output_dim=layer.output_dim
                    )
                    cast(
                        type[LinearAbstract], leaf.registry_owner()
                    ).VALIDATOR.validate_required_fields(linear)
        elif isinstance(config, LinearLayerConfig):
            cast(
                type[LinearAbstract], config.registry_owner()
            ).VALIDATOR.validate_field_types(config)

    @classmethod
    def validate_projection_routing(cls, config: object, path: str) -> None:
        from emperor.experts import MixtureOfExpertsModelConfig
        from emperor.sampler import RouterConfig, SamplerConfig

        cls.validate_descendant_template(config)
        if isinstance(config, MixtureOfExpertsModelConfig):
            cls.validate_projection_state(config, path)
        if isinstance(config, SamplerConfig) and config.mutual_information_loss_weight:
            raise ValueError(
                f"{path}.mutual_information_loss_weight must be zero for attention projections."
            )
        if isinstance(config, RouterConfig):
            cls.validate_scoring_losses(config, path)

    @classmethod
    def validate_scoring_losses(cls, router: "RouterConfig", path: str) -> None:
        # The sampler's scoring interface returns logits, without a child loss.
        for child in ConfigurationVisit.walk(
            router.model_config, f"{path}.model_config"
        ):
            if cls.has_auxiliary_loss(child.config):
                raise ValueError(
                    f"Routing scorers cannot carry auxiliary losses at {child.path}."
                )
