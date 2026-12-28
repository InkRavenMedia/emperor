from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, cast

import torch

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.config import ConfigBase
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._composition.residual.validation import ResidualConnectionValidator
from emperor.layers._options import LayerNormPositionOptions
from emperor.layers._pipeline.delegates.validation import (
    LayerNormalizationDelegateValidator,
)
from emperor.layers._validation.common import (
    _HALTING_CONFIG_FIELDS,
    _MEMORY_CONFIG_FIELDS,
    LayerCompressionValidator,
    LayerControllerValidator,
    LayerHaltingValidator,
    LayerSequenceValidator,
)
from emperor.layers._validation.state import LayerInputValidationMixin
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.halting import HaltingConfig
    from emperor.layers._composition.gate.config import GateCompositionConfig
    from emperor.layers._composition.residual.config import ResidualConfig
    from emperor.layers._config import LayerConfig
    from emperor.layers._layer import Layer
    from emperor.layers._state import LayerState
    from emperor.nn import Module


class LayerValidator(LayerSequenceValidator, LayerInputValidationMixin, ValidatorBase):
    CONTROLLER_VALIDATOR = LayerControllerValidator
    COMPRESSION_VALIDATOR = LayerCompressionValidator
    HALTING_VALIDATOR = LayerHaltingValidator

    @staticmethod
    def validate_sequence_row_output(state: object, input_rows: Tensor) -> None:
        from emperor.layers._state import LayerState

        if not isinstance(state, LayerState):
            raise RuntimeError("Sequence model must return a LayerState.")
        if not isinstance(state.hidden, torch.Tensor):
            raise RuntimeError("Sequence model LayerState.hidden must be a Tensor.")
        if state.hidden.ndim != 2 or state.hidden.size(0) != input_rows.size(0):
            raise RuntimeError("Sequence model must preserve the input row count.")

    GATE_VALIDATOR = LayerGateValidator
    RESIDUAL_VALIDATOR = ResidualConnectionValidator
    NORMALIZATION_VALIDATOR = LayerNormalizationDelegateValidator

    OPTIONAL_FIELDS = {
        "compression_config",
        "supervision_configs",
        "gate_config",
        "halting_config",
        "memory_config",
        "layer_model_config",
        "residual_config",
        "override_config",
        "normalization",
    }

    @classmethod
    def validate(cls, model: Layer) -> None:
        cls.validate_config(model.cfg)

    @classmethod
    def validate_template_fields(cls, cfg: LayerConfig) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        if cfg.supervision_configs is not None:
            SupervisionConfig.resolve_many(
                cfg.supervision_configs,
                location=f"{type(cfg).__name__}.supervision_configs",
            )
        cls.NORMALIZATION_VALIDATOR.validate_normalization_option(cfg.normalization)
        cls._validate_dropout_probability(cast(float, cfg.dropout_probability))
        cls._validate_model_config(cfg.layer_model_config)

    @classmethod
    def validate_config(cls, cfg: LayerConfig) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        if cfg.supervision_configs is not None:
            SupervisionConfig.resolve_many(
                cfg.supervision_configs,
                location=f"{type(cfg).__name__}.supervision_configs",
            )
        cls.NORMALIZATION_VALIDATOR.validate_normalization_option(cfg.normalization)
        cls.validate_dimensions(input_dim=cfg.input_dim, output_dim=cfg.output_dim)
        cls._validate_dropout_probability(cast(float, cfg.dropout_probability))
        cls._validate_residual_config(cfg.residual_config)
        cls._validate_residual_dimensions(
            cfg.input_dim,
            cfg.output_dim,
            cfg.residual_config,
        )
        cls._validate_gate_config(cfg.gate_config)
        cls.validate_gate_binding(cfg, cfg.gate_config)
        cls._validate_model_config(cfg.layer_model_config)
        cls.COMPRESSION_VALIDATOR.validate(cfg)
        cls._validate_layer_norm_with_spatial_model(cfg)
        cls._validate_residual_with_strided_model(cfg)
        cls._validate_halting_config(cfg.halting_config)
        cls._validate_memory_config(cfg.memory_config)
        AdaptiveGroupingTraversal(
            cfg, root=type(cfg).__name__
        ).validate_row_preservation()
        cls._validate_halting_dimensions(
            cfg.input_dim, cfg.output_dim, cfg.halting_config
        )
        cls.CONTROLLER_VALIDATOR.validate_grouping(
            cfg,
            owner_name="LayerConfig",
            controllers=(("memory_config", cfg.memory_config),),
        )

    @staticmethod
    def validate_layer_model(model: Module | None) -> None:
        if model is None:
            raise RuntimeError("layer_model_config must build a model.")

    @staticmethod
    def _validate_dropout_probability(dropout_probability: float) -> None:
        if (
            not isfinite(dropout_probability)
            or dropout_probability < 0.0
            or dropout_probability > 1.0
        ):
            raise ValueError(
                "dropout_probability must be between 0.0 and 1.0, "
                f"received {dropout_probability}"
            )

    @staticmethod
    def _validate_residual_dimensions(
        input_dim: int,
        output_dim: int,
        residual_config: ResidualConfig | None,
    ) -> None:
        if residual_config is None:
            return
        if input_dim != output_dim:
            raise ValueError(
                "input_dim and output_dim must be equal when "
                f"residual_config is {type(residual_config).__name__}, "
                f"got input_dim={input_dim} and output_dim={output_dim}."
            )

    @staticmethod
    def _validate_model_config(model_config: ConfigBase | None) -> None:
        if model_config is None:
            raise ValueError(
                "layer_model_config is required, Layer needs it to build the model"
            )
        if not isinstance(model_config, ConfigBase):
            raise TypeError(
                f"model_config must be an instance of ConfigBase, "
                f"got {type(model_config).__name__}"
            )

    @classmethod
    def _validate_layer_norm_with_spatial_model(cls, cfg: LayerConfig) -> None:
        if not cls.is_spatial_model(cfg.layer_model_config):
            return
        if cfg.layer_norm_position == LayerNormPositionOptions.DISABLED:
            return
        raise ValueError(
            f"layer_norm_position must be DISABLED when layer_model_config "
            f"is a spatial (Conv2d-like) module, received "
            f"{cfg.layer_norm_position}. Layer normalization operates over the last "
            f"tensor dim; for (B, C, H, W) inputs that is W, which is not "
            f"channel normalization. Use BatchNorm2d or GroupNorm externally, "
            f"or disable layer norm."
        )

    @staticmethod
    def _validate_residual_with_strided_model(cfg: LayerConfig) -> None:
        layer_model_config = cfg.layer_model_config
        stride = getattr(layer_model_config, "stride", None)
        if stride is None or stride <= 1:
            return
        if cfg.residual_config is None:
            return
        raise ValueError(
            f"residual_config cannot be {type(cfg.residual_config).__name__} "
            "when layer_model_config has "
            f"stride > 1 (received stride={stride}). Spatial reduction "
            f"breaks the residual connection shape contract."
        )

    @classmethod
    def _validate_gate_config(cls, gate_config: GateCompositionConfig | None) -> None:
        cls.GATE_VALIDATOR.validate_layer_gate_config(
            gate_config, owner_name="LayerConfig.gate_config"
        )

    @classmethod
    def validate_gate_binding(
        cls, cfg: LayerConfig, gate: GateCompositionConfig | None
    ) -> None:
        from emperor.layers._composition.gate.config import (
            GatePlacementOptions,
            ParallelGateCompositionConfig,
        )

        if not isinstance(gate, ParallelGateCompositionConfig):
            return
        if gate.placement is GatePlacementOptions.EXPANSION:
            raise ValueError("EXPANSION gate placement requires a mirrored stack.")
        cls.validate_gate_layout(cfg.layer_model_config)
        gate.validate_binding(cast(int, cfg.input_dim), cast(int, cfg.output_dim))

    @classmethod
    def validate_gate_layout(cls, model_config: ConfigBase | None) -> None:
        if cls.is_spatial_model(model_config):
            raise ValueError("Parallel gates require feature-last inputs and outputs.")
        if (
            getattr(model_config, "compute_expert_mixture_flag", None) is False
            and getattr(model_config, "routing_width", None) != 1
        ):
            raise ValueError("Parallel gates require one output row per input row.")

    @classmethod
    def _validate_residual_config(
        cls,
        residual_config: ResidualConfig | None,
    ) -> None:
        cls.RESIDUAL_VALIDATOR.validate_residual_config(
            residual_config,
            owner_name="LayerConfig",
        )

    @classmethod
    def _validate_halting_config(
        cls,
        halting_config: HaltingConfig | None,
    ) -> None:
        if halting_config is None:
            return
        if not cls.CONTROLLER_VALIDATOR.matches_config_contract(
            halting_config, _HALTING_CONFIG_FIELDS
        ):
            raise TypeError(
                "halting_config must be an instance of HaltingConfig, "
                f"got {type(halting_config).__name__}"
            )
        cls.HALTING_VALIDATOR.validate_layer_owner(
            halting_config,
            field_name="halting_config",
            owner_name="LayerConfig",
        )

    @classmethod
    def _validate_memory_config(
        cls,
        memory_config: object,
    ) -> None:
        if memory_config is None:
            return
        if not cls.CONTROLLER_VALIDATOR.matches_config_contract(
            memory_config, _MEMORY_CONFIG_FIELDS
        ):
            raise TypeError(
                f"memory_config must be an instance of DynamicMemoryConfig, "
                f"got {type(memory_config).__name__}."
            )

    @staticmethod
    def _validate_halting_dimensions(
        input_dim: int,
        output_dim: int,
        halting_config: HaltingConfig | None,
    ) -> None:
        if halting_config is not None and input_dim != output_dim:
            raise ValueError(
                "input_dim and output_dim must be equal when halting_config "
                "is provided, "
                f"got input_dim={input_dim} and output_dim={output_dim}. "
                "Halting accumulates hidden states across steps, which requires "
                "consistent dimensions."
            )

    @staticmethod
    def validate_model_input_state(
        state: object, required_type: type[LayerState], owner: str
    ) -> None:
        if not isinstance(state, required_type):
            name = required_type.__name__
            article = "an" if name[0] in "AEIOU" else "a"
            raise TypeError(f"{owner} requires {article} {name}.")
