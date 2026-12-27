from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import (
    AdaptiveGroupingTraversal,
    ConfigurationVisit,
    ValidatorBase,
)
from emperor.experts._config import SoftMixtureOfExpertsConfig, SoftMoERouterConfig
from emperor.experts._validation.mixture import MixtureOfExpertsValidator

if TYPE_CHECKING:
    from emperor.experts._layers.layer import MixtureOfExpertsLayer
    from emperor.experts._routing.soft import SoftMoERouter
    from emperor.experts._variants.soft import SoftMixtureOfExperts
    from emperor.layers import LayerConfig, LayerStackConfig
    from emperor.sampler import RouterConfig


class SoftMoEValidator(ValidatorBase):
    @classmethod
    def validate(cls, model: "SoftMoERouter") -> None:
        cls.validate_config(model.cfg)

    @staticmethod
    def validate_config_type(cfg: object) -> None:
        if not isinstance(cfg, SoftMoERouterConfig):
            raise TypeError("Soft MoE router requires a SoftMoERouterConfig.")

    @staticmethod
    def validate_overrides_type(overrides: object) -> None:
        if overrides is not None and not isinstance(overrides, SoftMoERouterConfig):
            raise TypeError("Soft MoE overrides must be a SoftMoERouterConfig or None.")

    @classmethod
    def validate_config(cls, cfg: SoftMoERouterConfig) -> None:
        cls.validate_config_type(cfg)
        for name in ("input_dim", "num_experts", "slots_per_expert"):
            value = getattr(cfg, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Soft MoE {name} must be a positive integer.")
        cls.validate_scoring_stack(cfg)

    @classmethod
    def validate_scoring_template(cls, cfg: SoftMoERouterConfig) -> None:
        from emperor.layers import LayerConfig, LayerStackConfig
        from emperor.sampler import (
            BranchRouterConfig,
            CentroidRouterConfig,
            RouterConfig,
        )

        if isinstance(cfg.router_config, (BranchRouterConfig, CentroidRouterConfig)):
            raise ValueError("Soft MoE requires its own slot scoring projection.")
        if not isinstance(cfg.router_config, RouterConfig):
            raise TypeError("Soft MoE requires router_config=RouterConfig(...).")
        stack = cfg.router_config.model_config
        if type(stack) is not LayerStackConfig:
            raise TypeError(
                "Soft MoE requires router_config.model_config=LayerStackConfig(...)."
            )
        if type(stack.layer_config) is not LayerConfig:
            raise TypeError(
                "Soft MoE scoring requires ordinary LayerConfig and LinearLayerConfig or AdaptiveLinearLayerConfig."
            )

    @classmethod
    def validate_scoring_stack(cls, cfg: SoftMoERouterConfig) -> None:
        from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
        from emperor.linears import LinearLayerConfig

        cls.validate_scoring_template(cfg)
        router_config = cast("RouterConfig", cfg.router_config)
        num_slots = cast(int, cfg.num_experts) * cast(int, cfg.slots_per_expert)
        for name, expected in (
            ("input_dim", cfg.input_dim),
            ("num_experts", cfg.num_experts),
            ("output_dim", num_slots),
        ):
            supplied = getattr(router_config, name)
            if supplied is not None and (
                isinstance(supplied, bool)
                or not isinstance(supplied, int)
                or supplied != expected
            ):
                raise ValueError(f"Soft MoE router {name} must match its slot layout.")
        if router_config.noisy_topk_flag is not False:
            raise ValueError("Soft MoE requires router_config.noisy_topk_flag=False.")
        stack = cast("LayerStackConfig", router_config.model_config)
        linear_config = cast("LayerConfig", stack.layer_config).layer_model_config
        if type(linear_config) is not LinearLayerConfig and not isinstance(
            linear_config, AdaptiveLinearLayerConfig
        ):
            raise TypeError(
                "Soft MoE scoring requires ordinary LayerConfig and LinearLayerConfig "
                "or AdaptiveLinearLayerConfig."
            )
        for name, expected in (
            ("input_dim", cfg.input_dim),
            ("output_dim", num_slots),
        ):
            supplied = getattr(stack, name)
            if supplied is not None and (
                isinstance(supplied, bool)
                or not isinstance(supplied, int)
                or supplied != expected
            ):
                raise ValueError(f"Soft MoE scoring {name} must match the router.")
        if stack.apply_output_postprocessing_flag is not False:
            raise ValueError(
                "Soft MoE scoring requires apply_output_postprocessing_flag=False "
                "for raw logits."
            )
        cls.validate_grouping_stack(stack, input_order="BATCH_FIRST")
        cls.validate_no_controllers(stack)

    @classmethod
    def validate_expert_stack(
        cls, config: object, *, input_order: str = "BATCH_FIRST"
    ) -> None:
        from emperor.layers import LayerConfig, LayerStackConfig
        from emperor.linears import LinearLayerConfig

        if (
            not isinstance(config, LayerStackConfig)
            or type(config.layer_config) is not LayerConfig
        ):
            raise ValueError(
                "Soft MoE requires a pointwise LayerStackConfig with ordinary LayerConfig experts."
            )
        if not isinstance(config.layer_config.layer_model_config, LinearLayerConfig):
            raise ValueError(
                "Soft MoE expert layers must be pointwise linear networks."
            )
        cls.validate_grouping_stack(config, input_order=input_order)
        cls.validate_no_controllers(config)

    @staticmethod
    def has_grouping(config: object) -> bool:
        return bool(AdaptiveGroupingTraversal(config, root="SoftMoE").paths())

    @staticmethod
    def validate_grouping_stack(config: object, *, input_order: str) -> None:
        from emperor.augmentations.adaptive_parameters import SumGroupingConfig

        for path, augmentation in AdaptiveGroupingTraversal(
            config, root="SoftMoE"
        ).configs():
            grouping = getattr(augmentation, "grouping_config", None)
            if (
                type(grouping) is not SumGroupingConfig
                or grouping.scope is None
                or grouping.scope.name != "SEQUENCE"
                or grouping.chunk_size is None
                or grouping.input_order is None
                or grouping.input_order.name != input_order
            ):
                raise ValueError(
                    "Soft MoE grouping requires SumGroupingConfig with SEQUENCE "
                    f"scope, chunk_size and {input_order} input order at {path}."
                )

    @staticmethod
    def validate_grouped_token_inputs(
        model: "SoftMoERouter", inputs: Tensor, causal: bool
    ) -> None:
        if not model.grouping_flag:
            return
        if causal:
            raise ValueError(
                "Soft MoE adaptive grouping is unsupported for causal prefixes."
            )
        AdaptiveGroupingTraversal(
            model.router_config.model_config, root="SoftMoE.router"
        ).validate_sequence_input(
            sequence_length=inputs.size(1), input_order="BATCH_FIRST"
        )

    @classmethod
    def validate_outer_stack(cls, stack: "LayerStackConfig") -> None:
        from emperor.layers import (
            GatePlacementOptions,
            MirroredLayerStackConfig,
            ParallelGateCompositionConfig,
        )

        layer = cast("LayerConfig", stack.layer_config)
        gate = stack.shared_gate_config or layer.gate_config
        allowed_path = None
        if (
            isinstance(stack, MirroredLayerStackConfig)
            and isinstance(gate, ParallelGateCompositionConfig)
            and gate.placement in (None, GatePlacementOptions.EXPANSION)
        ):
            cls.validate_expansion_projection(gate.model_config)
            allowed_path = (
                "SoftMoE.shared_gate_config"
                if stack.shared_gate_config is not None
                else "SoftMoE.layer_config.gate_config"
            )
        cls.validate_no_controllers(stack, expansion_path=allowed_path)

    @classmethod
    def validate_expansion_projection(cls, projection: object) -> None:
        from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig
        from emperor.config import ConfigBase
        from emperor.layers import (
            LayerConfig,
            LayerStackConfig,
            MirroredLayerStackConfig,
        )
        from emperor.linears import LinearLayerConfig

        if cls.has_grouping(projection):
            raise ValueError("A Soft MoE expansion gate must be pointwise.")
        if type(projection) in (LayerStackConfig, MirroredLayerStackConfig):
            projection = cast(LayerStackConfig, projection).layer_config
        if type(projection) is LayerConfig:
            projection = projection.layer_model_config
        if type(projection) in (LinearLayerConfig, AdaptiveLinearLayerConfig):
            return
        if (
            isinstance(projection, ConfigBase)
            and getattr(projection, "row_independent", None) is True
        ):
            return
        raise ValueError(
            "A Soft MoE expansion gate must be pointwise. Custom projection "
            "configs must declare row_independent=True to preserve causal prefixes."
        )

    @staticmethod
    def validate_no_controllers(
        config: object, *, expansion_path: str | None = None
    ) -> None:
        for visit in ConfigurationVisit.walk(config, "SoftMoE"):
            for name in (
                "gate_config",
                "halting_config",
                "memory_config",
                "shared_gate_config",
                "shared_halting_config",
                "shared_memory_config",
            ):
                if f"{visit.path}.{name}" == expansion_path:
                    continue
                if getattr(visit.config, name, None) is not None:
                    raise ValueError(
                        f"Soft MoE does not support context controllers at {visit.path}.{name}."
                    )

    @staticmethod
    def validate_inputs(inputs: object, input_dim: int, skip_mask: object) -> None:
        if not isinstance(inputs, Tensor) or inputs.ndim != 3:
            raise ValueError(
                "Soft MoE requires [batch, tokens, features]; flat rows cannot establish sequence boundaries."
            )
        if (
            inputs.shape[-1] != input_dim
            or inputs.shape[0] == 0
            or inputs.shape[1] == 0
        ):
            raise ValueError(
                "Soft MoE requires nonempty batch/tokens and the configured feature dimension."
            )
        if not inputs.is_floating_point():
            raise TypeError("Soft MoE inputs must be floating point.")
        if skip_mask is not None:
            if not isinstance(skip_mask, Tensor) or skip_mask.dtype != torch.bool:
                raise TypeError(
                    "Soft MoE skip_mask must be Boolean (True means active)."
                )
            if (
                skip_mask.shape != (*inputs.shape[:2], 1)
                or skip_mask.device != inputs.device
            ):
                raise ValueError(
                    "Soft MoE skip_mask must have shape [batch, tokens, 1] on the input device."
                )

    @staticmethod
    def validate_parameter_device(inputs: Tensor, parameter: Tensor) -> None:
        if inputs.device != parameter.device:
            raise ValueError(
                "Soft MoE inputs and routing parameters must be on the same device."
            )


class SoftMixtureOfExpertsValidator(
    MixtureOfExpertsValidator[SoftMixtureOfExpertsConfig]
):
    CONFIG_TYPE = SoftMixtureOfExpertsConfig
    ROUTER_VALIDATOR = SoftMoEValidator

    @classmethod
    def _validate_configuration(cls, cfg: SoftMixtureOfExpertsConfig) -> None:
        super()._validate_configuration(cfg)
        cls.ROUTER_VALIDATOR.validate_config(cfg.resolve_router_config())

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "SoftMixtureOfExperts | MixtureOfExpertsLayer",
        input_batch: Tensor,
        probabilities: Tensor | None,
        indices: Tensor | None,
        skip_mask: Tensor | None = None,
    ) -> None:
        cls.ROUTER_VALIDATOR.validate_inputs(input_batch, model.input_dim, skip_mask)
        cls.validate_external_probabilities_are_not_given(probabilities, indices)
