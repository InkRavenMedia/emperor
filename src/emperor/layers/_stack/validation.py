from __future__ import annotations

from typing import TYPE_CHECKING

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.layers._composition.gate.config import (
    GatePlacementOptions,
    ParallelGateCompositionConfig,
)
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._config import LayerStackConfig, MirroredLayerStackConfig
from emperor.layers._layer.validation import LayerValidator
from emperor.layers._options import LastLayerBiasOptions
from emperor.layers._stack.topology import LayerStackTopology
from emperor.layers._validation.common import (
    _HALTING_CONFIG_FIELDS,
    _MEMORY_CONFIG_FIELDS,
    LayerCompressionValidator,
    LayerControllerValidator,
    LayerHaltingValidator,
    LayerSequenceValidator,
)
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.layers._stack import LayerStack
    from emperor.nn import Module


class LayerStackValidator(LayerSequenceValidator, ValidatorBase):
    CONTROLLER_VALIDATOR = LayerControllerValidator
    COMPRESSION_VALIDATOR = LayerCompressionValidator
    HALTING_VALIDATOR = LayerHaltingValidator
    LAYER_VALIDATOR = LayerValidator

    GATE_VALIDATOR = LayerGateValidator

    OPTIONAL_FIELDS = {
        "compression_config",
        "supervision_configs",
        "layer_type",
        "shared_gate_config",
        "shared_halting_config",
        "shared_memory_config",
        "override_config",
    }

    @classmethod
    def validate(cls, model: LayerStack) -> None:
        cls.validate_config(model.cfg)

    @staticmethod
    def validate_expansion(stack: LayerStackConfig, expansion: object) -> None:
        assert stack.layer_config is not None
        validator = getattr(stack.layer_config.registry_owner(), "VALIDATOR", None)
        validate = getattr(validator, "validate_scheduled_stack", None)
        if not callable(validate):
            raise ValueError("Scheduled expansion requires an expansion-aware layer.")
        validate(stack, expansion)

    @classmethod
    def validate_config(cls, cfg: LayerStackConfig) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        if cfg.supervision_configs is not None:
            SupervisionConfig.resolve_many(
                cfg.supervision_configs,
                location=f"{type(cfg).__name__}.supervision_configs",
            )
        cls.validate_dimensions(
            input_dim=cfg.input_dim,
            hidden_dim=cfg.hidden_dim,
            output_dim=cfg.output_dim,
            num_layers=cfg.num_layers,
        )
        expansion = getattr(cfg.layer_config, "sequence_expansion_config", None)
        if getattr(expansion, "policy", None) is not None:
            cls.validate_expansion(cfg, expansion)
        cls.COMPRESSION_VALIDATOR.validate_stack(cfg)
        cls._validate_gate_config(cfg)
        cls._validate_halting_config(cfg)
        cls._validate_memory_config(cfg)
        AdaptiveGroupingTraversal(
            cfg, root=type(cfg).__name__
        ).validate_row_preservation()
        cls._validate_residual_config(cfg)
        cls.CONTROLLER_VALIDATOR.validate_grouping(
            cfg,
            owner_name="LayerStackConfig",
            controllers=(
                ("shared_memory_config", cfg.shared_memory_config),
                ("layer_config.memory_config", cfg.layer_config.memory_config),
            ),
        )

    @staticmethod
    def validate_shared_gate_model(model: Module | None) -> None:
        from emperor.layers._composition.gate import GateCompositionAbstract

        if not isinstance(model, GateCompositionAbstract):
            raise TypeError("shared_gate_config must build a LayerGate.")

    @classmethod
    def validate_shared_halting_model(
        cls,
        model: Module | None,
    ) -> None:
        if not cls.CONTROLLER_VALIDATOR.implements_halting_interface(model):
            raise TypeError(
                "shared_halting_config must build a model implementing "
                "HaltingInterface."
            )

    @classmethod
    def validate_shared_memory_model(cls, model: Module | None) -> None:
        if not cls.CONTROLLER_VALIDATOR.implements_memory_interface(model):
            raise TypeError(
                "shared_memory_config must build a model implementing MemoryInterface."
            )

    @staticmethod
    def _validate_residual_config(cfg: LayerStackConfig) -> None:
        residual_config = cfg.layer_config.residual_config
        if residual_config is None:
            return
        residual_owner = residual_config.registry_owner()
        residual_owner.VALIDATOR.validate_stack_config(cfg)

    @classmethod
    def _validate_gate_config(cls, cfg: LayerStackConfig) -> None:
        assert cfg.layer_config is not None
        cls.GATE_VALIDATOR.validate_shared_gate_config_type(cfg.shared_gate_config)
        if cls.GATE_VALIDATOR.is_gate_config_active(
            cfg.shared_gate_config
        ) and cls.GATE_VALIDATOR.is_gate_config_active(cfg.layer_config.gate_config):
            raise ValueError(
                "shared_gate_config and layer_config.gate_config are mutually "
                "exclusive. Put shared gate controllers on LayerStackConfig and "
                "per-layer gate controllers on LayerConfig."
            )
        cls.GATE_VALIDATOR.validate_layer_gate_config(
            cfg.layer_config.gate_config,
            owner_name="LayerStackConfig.layer_config",
        )
        cls.GATE_VALIDATOR.validate_layer_gate_config(
            cfg.shared_gate_config,
            owner_name="LayerStackConfig.shared_gate_config",
        )
        gate = cfg.shared_gate_config or cfg.layer_config.gate_config
        if isinstance(gate, ParallelGateCompositionConfig):
            cls._validate_parallel_gate(cfg, gate)
        elif cls.GATE_VALIDATOR.is_gate_config_active(cfg.shared_gate_config):
            cls._validate_shared_gate_dimensions(cfg)

    @classmethod
    def _validate_parallel_gate(
        cls, cfg: LayerStackConfig, gate: ParallelGateCompositionConfig
    ) -> None:
        assert cfg.layer_config is not None
        if gate.placement is GatePlacementOptions.EXPANSION and not isinstance(
            cfg, MirroredLayerStackConfig
        ):
            raise ValueError("EXPANSION gate placement requires a mirrored stack.")
        cls.LAYER_VALIDATOR.validate_gate_layout(cfg.layer_config.layer_model_config)
        cfg.layer_config.resolved_for_gate(gate)
        topology = LayerStackTopology(cfg.processing_config())
        dimensions = topology.resolve()
        indices = topology.gate_indices(gate)
        first = dimensions[indices.start]
        for index in indices:
            pair = dimensions[index]
            if cfg.shared_gate_config is not None and pair != first:
                raise ValueError(
                    "shared_gate_config requires identical input and output "
                    f"dimensions at each selected site, got {first} and {pair}."
                )
            gate.validate_binding(*pair)

    @classmethod
    def _validate_halting_config(cls, cfg: LayerStackConfig) -> None:
        cls._validate_shared_halting_config_type(cfg.shared_halting_config)
        if (
            cfg.shared_halting_config is not None
            and cfg.layer_config.halting_config is not None
        ):
            raise ValueError(
                "shared_halting_config and layer_config.halting_config are mutually "
                "exclusive. Put shared halting controllers on LayerStackConfig and "
                "per-layer halting controllers on LayerConfig."
            )
        halting_config = (
            cfg.shared_halting_config
            if cfg.shared_halting_config is not None
            else cfg.layer_config.halting_config
        )
        physical_layer_count = (
            cfg.num_layers * 2
            if isinstance(cfg, MirroredLayerStackConfig)
            else cfg.num_layers
        )
        if halting_config is None:
            return
        if physical_layer_count < 2:
            raise ValueError(
                f"num_layers must be at least 2 when halting_config is provided, "
                f"got {cfg.num_layers}. The halting mechanism requires multiple "
                f"steps to accumulate halting probabilities across layers."
            )
        if cfg.input_dim != cfg.hidden_dim or cfg.hidden_dim != cfg.output_dim:
            raise ValueError(
                "input_dim, hidden_dim, and output_dim must all be equal when "
                "halting_config is provided, "
                f"got input_dim={cfg.input_dim}, hidden_dim={cfg.hidden_dim}, "
                f"output_dim={cfg.output_dim}. Halting accumulates hidden states "
                "across steps, which requires consistent dimensions."
            )

    @classmethod
    def _validate_memory_config(cls, cfg: LayerStackConfig) -> None:
        cls._validate_shared_memory_config_type(cfg.shared_memory_config)
        if cfg.shared_memory_config is None:
            return
        if cfg.layer_config.memory_config is not None:
            raise ValueError(
                "shared_memory_config and layer_config.memory_config are mutually "
                "exclusive. Put shared memory controllers on LayerStackConfig and "
                "per-layer memory controllers on LayerConfig."
            )
        if cfg.input_dim != cfg.hidden_dim or cfg.hidden_dim != cfg.output_dim:
            raise ValueError(
                f"input_dim, hidden_dim, and output_dim must all be equal when "
                f"shared_memory_config is provided, got input_dim={cfg.input_dim}, "
                f"hidden_dim={cfg.hidden_dim}, output_dim={cfg.output_dim}. "
                f"Shared memory uses one module across all layers and requires "
                f"consistent dimensions."
            )

    @staticmethod
    def _validate_shared_gate_dimensions(cfg: LayerStackConfig) -> None:
        if cfg.hidden_dim != cfg.output_dim:
            raise ValueError(
                f"hidden_dim and output_dim must be equal when "
                f"shared_gate_config is provided, got "
                f"hidden_dim={cfg.hidden_dim} and output_dim={cfg.output_dim}. "
                f"Shared gates use one module across all layer outputs and "
                f"require one gate dimension."
            )

    @classmethod
    def _validate_shared_halting_config_type(
        cls, shared_halting_config: object
    ) -> None:
        if shared_halting_config is None:
            return
        if not cls.CONTROLLER_VALIDATOR.matches_config_contract(
            shared_halting_config,
            _HALTING_CONFIG_FIELDS,
        ):
            raise TypeError(
                "shared_halting_config must be an instance of HaltingConfig for "
                f"LayerStackConfig, got {type(shared_halting_config).__name__}"
            )
        cls.HALTING_VALIDATOR.validate_layer_owner(
            shared_halting_config,
            field_name="shared_halting_config",
            owner_name="LayerStackConfig",
        )

    @classmethod
    def _validate_shared_memory_config_type(cls, shared_memory_config: object) -> None:
        if shared_memory_config is None:
            return
        if not cls.CONTROLLER_VALIDATOR.matches_config_contract(
            shared_memory_config, _MEMORY_CONFIG_FIELDS
        ):
            raise TypeError(
                "shared_memory_config must be an instance of DynamicMemoryConfig "
                f"for LayerStackConfig, got {type(shared_memory_config).__name__}"
            )

    @staticmethod
    def validate_stack_config_type(cfg: object) -> None:
        if not isinstance(cfg, LayerStackConfig):
            raise TypeError("LayerStack requires a LayerStackConfig.")

    @staticmethod
    def validate_enabled_bias_override(option: LastLayerBiasOptions | None) -> None:
        if option != LastLayerBiasOptions.ENABLED:
            raise ValueError(
                f"Unsupported last layer bias option {option} for LayerStack."
            )
