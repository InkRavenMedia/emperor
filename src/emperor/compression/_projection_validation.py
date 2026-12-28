"""Preflight the child model contract before constructing sibling projections."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit
from emperor.config import ConfigBase
from emperor.linears import LinearAbstract, LinearLayerConfig
from emperor.nn import TokenAxisModel

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.layers import LayerConfig, LayerStackConfig

    class _ExpertValidation(Protocol):
        def validate(self, model: SimpleNamespace) -> None: ...


class TokenProjectionValidator:
    ROLE = "TOKEN_MIXER or suffix generator"

    @classmethod
    def validate_projection(cls, config: ConfigBase, *, rows: int | None) -> None:
        for visit in ConfigurationVisit.walk(config, cls.ROLE):
            child = visit.config
            if getattr(child, "compression_config", None) is not None:
                raise ValueError(
                    f"{visit.path} cannot recursively compress a projection."
                )
            mode = getattr(child, "routing_initialization_mode", None)
            if getattr(mode, "name", None) == "DISABLED":
                raise ValueError(f"{visit.path} cannot use external expert routing.")
            if (
                getattr(child, "compute_expert_mixture_flag", None) is False
                and getattr(child, "routing_width", None) != 1
            ):
                raise ValueError(f"{visit.path} must return one row per input.")
        stack = cast("LayerStackConfig | None", getattr(config, "stack_config", config))
        if stack is None or (
            stack is not config and not hasattr(stack, "layer_config")
        ):
            raise TypeError(f"{cls.ROLE} requires a stack_config for expert models.")
        layer = getattr(stack, "layer_config", None)
        if layer is not None and not hasattr(layer, "layer_model_config"):
            raise TypeError(f"{cls.ROLE} requires a valid layer_config.")
        if stack is config:
            model = getattr(
                layer if layer is not None else config, "layer_model_config", None
            )
            if hasattr(model, "expert_model_config"):
                raise ValueError(
                    f"{cls.ROLE} experts require a MixtureOfExpertsModelConfig."
                )
            if model is not None and not isinstance(model, LinearLayerConfig):
                raise TypeError(
                    f"{cls.ROLE} layer templates require a linear projection."
                )
        if layer is not None:
            has_rectangular_layer = stack.input_dim != stack.output_dim or (
                stack.num_layers != 1 and stack.input_dim != stack.hidden_dim
            )
            gate = layer.gate_config
            if gate is not None and not callable(getattr(gate, "parallel", None)):
                raise TypeError(f"{cls.ROLE} requires a valid gate_config.")
            needs_stable_width = gate is not None and not gate.parallel()
            if has_rectangular_layer and (layer.residual_config or needs_stable_width):
                raise ValueError(
                    f"{cls.ROLE} needs stable dimensions for residuals and sequential gates."
                )
        if rows is not None:
            AdaptiveGroupingTraversal(config, root=cls.ROLE).validate_sequence_input(
                sequence_length=rows, input_order="BATCH_FIRST"
            )

    @staticmethod
    def validate_output(output: object, vectors: Tensor, width: int) -> None:
        if (
            not isinstance(output, Tensor)
            or output.shape != (*vectors.shape[:2], width)
            or output.device != vectors.device
            or (
                output.dtype != vectors.dtype
                and not (
                    torch.is_autocast_enabled(vectors.device.type)
                    and {vectors.dtype, output.dtype}
                    == {torch.float32, torch.get_autocast_dtype(vectors.device.type)}
                )
            )
        ):
            raise ValueError(
                "Token-axis projections must preserve row layout, dtype and device "
                f"and produce width {width}."
            )

    @classmethod
    def validate_projection_template(cls, config: object) -> None:
        if (
            not isinstance(config, ConfigBase)
            or not {"input_dim", "output_dim"}.issubset(config.__dataclass_fields__)
            or not (
                isinstance(config, LinearLayerConfig)
                or callable(getattr(config.registry_owner(), "forward_sequence", None))
            )
        ):
            raise TypeError(
                f"{cls.ROLE} requires a linear, layer stack, "
                "expert model or recurrent composition."
            )

    @staticmethod
    def validate_channel_sharing(shared: list[bool]) -> None:
        if shared and not any(shared):
            raise ValueError(
                "share_parameters_flag needs at least one adaptive linear projection."
            )

    @staticmethod
    def validate_shared_projection(projection: object) -> None:
        if not isinstance(projection, LinearLayerConfig):
            raise ValueError(
                "Channel sharing requires linear projections or linear stacks."
            )

    @classmethod
    def validate_template(cls, config: object, input_dim: int, output_dim: int) -> None:
        if config is not None:
            cls.validate_projection_template(config)
            bound = TokenAxisModel(input_dim, output_dim).prepare(
                cast(ConfigBase, config)
            )
            cls.validate_projection(bound, rows=None)
            cls.validate_bound_model(bound)

    @classmethod
    def validate_bound_model(cls, config: ConfigBase) -> None:
        owner = config.registry_owner()
        if isinstance(config, LinearLayerConfig):
            validator = cast(type[LinearAbstract], owner).VALIDATOR
            validator.validate_required_fields(config)
            validator.validate_field_types(config)
            if hasattr(config, "adaptive_augmentation_config"):
                adaptive = cast("AdaptiveLinearLayerConfig", config)
                adaptive.VALIDATOR.validate_config(
                    adaptive,
                    input_dim=cast(int, config.input_dim),
                    output_dim=cast(int, config.output_dim),
                )
                cls.validate_generators(adaptive)
            return
        validator = getattr(owner, "VALIDATOR", None)
        if hasattr(validator, "validate_expert_template"):
            stack = cast("LayerStackConfig", getattr(config, "stack_config", None))
            expert = cast("_ExpertValidation", validator)
            expert.validate(SimpleNamespace(cfg=config, **vars(config)))
            cls.validate_bound_model(stack)
            return
        validate = getattr(validator, "validate_config", None)
        if callable(validate):
            validate(config)
        transitions = getattr(config, "transition_configs", None)
        if callable(transitions):
            for block in cast(tuple[ConfigBase, ...], transitions()):
                cls.validate_bound_model(block)
        resolve = getattr(owner, "resolved_layer_configs", None)
        if callable(resolve):
            for layer in cast(tuple[ConfigBase, ...], resolve(config)):
                cls.validate_bound_model(layer)
        child = getattr(config, "layer_model_config", None)
        if isinstance(child, LinearLayerConfig):
            layer = cast("LayerConfig", config)
            cls.validate_template(
                child, cast(int, layer.input_dim), cast(int, layer.output_dim)
            )
        expert_model = getattr(child, "expert_model_config", None)
        if isinstance(expert_model, ConfigBase):
            layer = cast("LayerConfig", config)
            dimensions = TokenAxisModel(
                cast(int, layer.input_dim), cast(int, layer.output_dim)
            )
            cls.validate_bound_model(dimensions.prepare(expert_model))

    @classmethod
    def validate_generators(cls, config: AdaptiveLinearLayerConfig) -> None:
        # Generator stacks have ordinary linear layers. Bind their external
        # dimensions before validating the layers that construction will use.
        inputs = cast(int, config.input_dim)
        outputs = cast(int, config.output_dim)
        for visit in ConfigurationVisit.walk(
            config.adaptive_augmentation_config, "adaptive projection"
        ):
            validator = visit.validator
            decay = getattr(validator, "validate_decay_parameters", None)
            if callable(decay) and hasattr(visit.config, "decay_config"):
                decay(visit.config)
            stack_check = getattr(validator, "validate_generator_stack", None)
            for name in visit.config.__dataclass_fields__:
                if not name.endswith("model_config"):
                    continue
                template = getattr(visit.config, name)
                if not isinstance(template, ConfigBase) or not hasattr(
                    template, "layer_config"
                ):
                    continue
                if callable(stack_check):
                    stack_check(template)
                width = getattr(visit.config, "num_experts", None) or outputs
                bound = TokenAxisModel(inputs, width).prepare(template)
                cls.validate_bound_model(bound)


class RowProjectionValidator(TokenProjectionValidator):
    ROLE = "Compression row projection"

    @classmethod
    def validate_template(cls, config: object, input_dim: int, output_dim: int) -> None:
        super().validate_template(config, input_dim, output_dim)
        for path, child in AdaptiveGroupingTraversal(config, cls.ROLE).configs(
            direct_only=True
        ):
            augmentation = cast("AdaptiveParameterAugmentationConfig", child)
            grouping = augmentation.grouping_config
            assert grouping is not None
            AdaptiveGroupingTraversal(augmentation, path).validate_sequence_input(
                sequence_length=grouping.effective_sequence_length() or 1,
                input_order="BATCH_FIRST",
            )
