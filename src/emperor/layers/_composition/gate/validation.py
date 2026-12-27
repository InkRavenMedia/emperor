from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard, cast

from emperor._validation import ValidatorBase
from emperor.config import ConfigBase
from emperor.layers._options import ActivationOptions, LayerGateOptions

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.gate import LayerGate
    from emperor.layers._composition.gate.config import (
        GateCompositionConfig,
        ParallelGateCompositionConfig,
    )
    from emperor.layers._config import GateConfig, LayerConfig


class LayerGateValidator(ValidatorBase):
    OPTIONAL_FIELDS = {"gate_dim", "activation"}

    @staticmethod
    def option_names() -> str:
        return ", ".join(option.name for option in LayerGateOptions)

    @classmethod
    def validate(cls, model: LayerGate) -> None:
        cfg = cast(object, model.cfg)
        from emperor.layers._config import GateConfig

        if not isinstance(cfg, GateConfig):
            raise TypeError(
                f"LayerGate cfg must be a GateConfig, got {type(cfg).__name__}."
            )
        cls.validate_option(cfg.option, owner_name="GateConfig.option")
        cls.validate_required_fields(cfg)
        cls.validate_activation(cfg.activation, owner_name="GateConfig.activation")
        cls._validate_dimensions(cfg)
        cls.validate_gate_model_config(cfg.model_config)
        cls.validate_field_types(cfg)

    @classmethod
    def _validate_dimensions(cls, cfg: GateConfig) -> None:
        if cfg.gate_dim is not None:
            cls.validate_dimensions(gate_dim=cfg.gate_dim)

    @classmethod
    def validate_option(
        cls,
        option: object,
        owner_name: str = "gate_config.option",
    ) -> None:
        if option is None:
            raise ValueError(
                f"{owner_name} is required when gate_config is provided; pass one "
                f"of LayerGateOptions: {cls.option_names()}. Use gate_config=None "
                "to disable the gate."
            )
        if not isinstance(option, LayerGateOptions):
            raise TypeError(
                f"{owner_name} must be a LayerGateOptions value, got "
                f"{type(option).__name__}. Valid values are: {cls.option_names()}."
            )

    @staticmethod
    def validate_activation(
        activation: object,
        owner_name: str = "gate_config.activation",
    ) -> None:
        if activation is None:
            return
        if not isinstance(activation, ActivationOptions):
            raise TypeError(
                f"{owner_name} must be an ActivationOptions value or None, got "
                f"{type(activation).__name__}."
            )

    @staticmethod
    def validate_gate_model(model: object | None) -> None:
        if model is None:
            raise ValueError("LayerGate requires a gate model when enabled.")

    @staticmethod
    def validate_built_model(model: object) -> None:
        from torch import nn

        if not isinstance(model, nn.Module):
            raise TypeError("Gate model_config must build a torch.nn.Module.")

    @staticmethod
    def validate_gate_output(
        gate_output: object,
        current: Tensor,
        option: object,
    ) -> None:
        import torch

        if not torch.is_tensor(gate_output):
            raise TypeError(
                "LayerGate model must return a Tensor or LayerState.hidden Tensor, "
                f"got {type(gate_output).__name__}."
            )
        if gate_output.shape != current.shape:
            option_name = (
                option.name if isinstance(option, LayerGateOptions) else option
            )
            raise ValueError(
                f"{option_name} requires gate output and current shapes to match, "
                f"got gate output shape {tuple(gate_output.shape)} and current shape "
                f"{tuple(current.shape)}."
            )

    @staticmethod
    def is_gate_config_active(gate_config: object) -> TypeGuard[GateCompositionConfig]:
        from emperor.layers._composition.gate.config import GateCompositionConfig

        return isinstance(gate_config, GateCompositionConfig)

    @classmethod
    def validate_gate_model_config(
        cls,
        gate_model_config: object,
        owner_name: str | None = None,
    ) -> None:
        from emperor.layers._config import LayerConfig, LayerStackConfig

        gate_path = owner_name if owner_name is not None else "gate_config"
        field_path = f"{gate_path}.model_config"
        if gate_model_config is None:
            raise ValueError(f"{field_path} is required when gate_config is provided")
        owner_context = f" for {owner_name}" if owner_name is not None else ""
        if not isinstance(gate_model_config, ConfigBase):
            raise TypeError(
                f"{field_path} must be an instance of ConfigBase{owner_context}, "
                f"got {type(gate_model_config).__name__}"
            )
        if cls.is_gate_config_active(gate_model_config):
            raise ValueError(f"{field_path} cannot itself be a gate composition.")
        if not isinstance(gate_model_config, LayerStackConfig):
            if isinstance(gate_model_config, LayerConfig):
                cls.validate_tensor_only_layer(
                    gate_model_config, gate_path, owner_context
                )
            cls.validate_controller_tree(gate_model_config, gate_path)
            return
        layer_config = gate_model_config.layer_config
        cls.validate_tensor_only_layer(layer_config, field_path, owner_context)
        layer_config = cast("LayerConfig", layer_config)
        cls.__validate_nested_gate(
            layer_config.gate_config, f"{field_path}.layer_config.gate_config"
        )
        cls.__validate_nested_gate(
            gate_model_config.shared_gate_config, f"{field_path}.shared_gate_config"
        )
        if layer_config.halting_config is not None:
            raise ValueError(
                f"{field_path}.layer_config.halting_config must be None, "
                "halting is not allowed in gates"
            )
        if gate_model_config.shared_halting_config is not None:
            raise ValueError(
                f"{field_path}.shared_halting_config must be None, "
                "halting is not allowed in gates"
            )

    @classmethod
    def __validate_nested_gate(
        cls, gate_config: GateCompositionConfig | None, field_path: str
    ) -> None:
        if gate_config is None:
            return
        from emperor.layers._config import GateConfig

        if isinstance(gate_config, GateConfig):
            cls.validate_option(gate_config.option, owner_name=f"{field_path}.option")
            cls.validate_activation(
                gate_config.activation, owner_name=f"{field_path}.activation"
            )
        elif not cls.is_gate_config_active(gate_config):
            cls.validate_layer_gate_config(gate_config, owner_name=field_path)
        raise ValueError(f"{field_path} must be inactive, nested gates are not allowed")

    @staticmethod
    def validate_tensor_only_layer(
        layer_config: LayerConfig | None, field_path: str, owner_context: str
    ) -> None:
        from emperor.layers._config import LayerConfig

        if layer_config is None:
            raise ValueError(
                f"{field_path}.layer_config is required when gate_config is provided"
            )
        if type(layer_config) is not LayerConfig:
            raise TypeError(
                f"{field_path}.layer_config must be exactly LayerConfig"
                f"{owner_context}, got {type(layer_config).__name__}. "
                "Configured gate stacks must be tensor-only controllers and must "
                "not depend on caller LayerState fields."
            )

    @classmethod
    def validate_layer_gate_config(
        cls,
        gate_config: GateCompositionConfig | None,
        owner_name: str | None = None,
    ) -> None:
        if gate_config is None:
            return
        owner_context = f" for {owner_name}" if owner_name is not None else ""
        if not cls.is_gate_config_active(gate_config):
            raise TypeError(
                f"gate_config must be an instance of GateConfig{owner_context}, "
                f"got {type(gate_config).__name__}"
            )
        gate_path = owner_name if owner_name is not None else "gate_config"
        from emperor.layers._config import GateConfig

        from .config import ParallelGateCompositionConfig

        if isinstance(gate_config, ParallelGateCompositionConfig):
            cls.validate_parallel_config(gate_config, gate_path)
            return
        if not isinstance(gate_config, GateConfig):
            raise TypeError(f"Unknown gate configuration at {gate_path}.")
        cls.validate_option(gate_config.option, owner_name=f"{gate_path}.option")
        cls.validate_activation(
            gate_config.activation, owner_name=f"{gate_path}.activation"
        )
        cls.validate_gate_model_config(
            gate_config.model_config,
            owner_name=owner_name,
        )

    @classmethod
    def validate_recurrent_gate_config(
        cls,
        gate_config: GateCompositionConfig | None,
        owner_name: str | None = None,
    ) -> None:
        cls.validate_layer_gate_config(gate_config, owner_name)

    @classmethod
    def validate_shared_gate_config_type(cls, shared_gate_config: object) -> None:
        if shared_gate_config is None:
            return

        if not cls.is_gate_config_active(shared_gate_config):
            raise TypeError(
                "shared_gate_config must be an instance of GateConfig "
                f"for LayerStackConfig, got {type(shared_gate_config).__name__}"
            )

    @staticmethod
    def validate_addition_option(option: LayerGateOptions) -> None:
        if option != LayerGateOptions.ADDITION:
            raise ValueError(f"Unsupported gate option {option} for LayerGate.")

    @staticmethod
    def validate_assignment(
        owner: type[GateCompositionConfig], name: str, value: object
    ) -> None:
        if (name == "activation" and owner.owns_gate_activation()) or (
            name == "option" and owner.owns_operation()
        ):
            raise ValueError(
                f"{owner.__name__} owns gate.{name}. Remove the supplied "
                f"value {value!r} or use ParallelGateConfig."
            )

    @classmethod
    def validate_layer_overrides(
        cls, layer: LayerConfig, overrides: LayerConfig | None
    ) -> None:
        from emperor.layers._config import LayerConfig

        if isinstance(overrides, LayerConfig):
            gate = overrides.gate_config or layer.gate_config
            cls.validate_value_activation(gate, layer)
            cls.validate_value_activation(gate, overrides)

    @classmethod
    def validate_value_activation(cls, gate: object, layer: LayerConfig) -> None:
        if (
            cls.is_gate_config_active(gate)
            and gate.owns_value_activation()
            and layer.activation_supplied
        ):
            raise ValueError(
                f"{type(gate).__name__} owns {type(layer).__name__}.activation. "
                f"Remove the explicitly supplied {layer.activation!r} or use ParallelGateConfig."
            )

    @classmethod
    def validate_parallel_config(
        cls, cfg: ParallelGateCompositionConfig, path: str
    ) -> None:
        from emperor.layers._config import LayerStackConfig

        from .config import (
            AdaptiveActivationGateConfig,
            GatePlacementOptions,
            PartialGateConfig,
            ResidualMultiplicativeGateConfig,
        )

        cls.validate_gate_model_config(cfg.model_config, path)
        if isinstance(cfg.model_config, LayerStackConfig):
            cls.validate_controller_tree(cfg.model_config, path)
        if cfg.placement is not None and not isinstance(
            cast(object, cfg.placement), GatePlacementOptions
        ):
            raise TypeError(f"{path}.placement must be a GatePlacementOptions value.")
        if cfg.option is not None:
            cls.validate_option(cfg.option, owner_name=f"{path}.option")
        cls.validate_activation(cfg.activation, owner_name=f"{path}.activation")
        if isinstance(cfg, (ResidualMultiplicativeGateConfig, PartialGateConfig)):
            if cfg.zero_init_flag is not None and type(cfg.zero_init_flag) is not bool:
                raise TypeError(f"{path}.zero_init_flag must be a bool.")
            if cfg.zero_init_flag:
                cls.validate_zero_initialization(cfg, path)
        if isinstance(cfg, PartialGateConfig):
            if cfg.channels is not None and cfg.fraction is not None:
                raise ValueError(
                    f"{path}.channels and fraction are mutually exclusive."
                )
            if cfg.channels is not None and (
                type(cfg.channels) is not int or cfg.channels <= 0
            ):
                raise ValueError(f"{path}.channels must be a positive integer.")
            if cfg.fraction is not None and (
                type(cfg.fraction) not in (int, float) or not 0 < cfg.fraction <= 1
            ):
                raise ValueError(f"{path}.fraction must be in (0, 1].")
        if isinstance(cfg, AdaptiveActivationGateConfig):
            if (
                cfg.per_feature_flag is not None
                and type(cfg.per_feature_flag) is not bool
            ):
                raise TypeError(f"{path}.per_feature_flag must be a bool.")
            for key in ("first_activation", "second_activation"):
                cls.validate_activation(getattr(cfg, key), owner_name=f"{path}.{key}")
            if (cfg.first_activation or ActivationOptions.GELU) == (
                cfg.second_activation or ActivationOptions.SQUARED_RELU
            ):
                raise ValueError(f"{path} requires two distinct activation candidates.")

    @staticmethod
    def validate_zero_initialization(
        cfg: ParallelGateCompositionConfig, path: str
    ) -> None:
        from emperor.layers._config import LayerStackConfig
        from emperor.linears import LinearLayerConfig

        projection = cfg.model_config
        if isinstance(projection, LayerStackConfig) and (
            projection.apply_output_postprocessing_flag is False
        ):
            projection = cast("LayerConfig", projection.layer_config).layer_model_config
        if type(projection) is not LinearLayerConfig or cfg.activation not in (
            None,
            ActivationOptions.DISABLED,
        ):
            raise ValueError(
                f"{path}.zero_init_flag requires a plain linear projection and raw gate logits."
            )

    @staticmethod
    def validate_controller_tree(model: ConfigBase, path: str) -> None:
        from emperor._validation import ConfigurationVisit

        for visit in ConfigurationVisit.walk(model, f"{path}.model_config"):
            child = visit.config
            for name in (
                "gate_config",
                "shared_gate_config",
                "shared_memory_config",
                "memory_config",
                "halting_config",
                "shared_halting_config",
                "compression_config",
                "grouping_config",
            ):
                if getattr(child, name, None) is not None:
                    raise ValueError(
                        f"{visit.path}.{name} is incompatible with a standalone gate model."
                    )

    @classmethod
    def validate_projection(
        cls, cfg: ParallelGateCompositionConfig, input_dim: int, output_dim: int
    ) -> None:
        path = type(cfg).__name__
        cls.validate_parallel_config(cfg, path)
        for key, width in (("input_dim", input_dim), ("output_dim", output_dim)):
            configured = getattr(cfg, key)
            if type(width) is not int or width < 1:
                raise ValueError(
                    f"{path}.{key} must resolve to a positive integer, got {width!r}."
                )
            if configured is not None and (
                type(configured) is not int or configured != width
            ):
                raise ValueError(
                    f"{path}.{key} must match {width}, got {configured!r}."
                )
        projection = cfg.projection_width(output_dim)
        if projection > output_dim:
            raise ValueError(f"{path}.channels cannot exceed output_dim={output_dim}.")
        for key, width in (("input_dim", input_dim), ("output_dim", projection)):
            configured = getattr(cfg.model_config, key, None)
            if configured is not None and (
                type(configured) is not int or configured != width
            ):
                raise ValueError(
                    f"{path}.model_config.{key} must match {width}, got {configured!r}."
                )

    @classmethod
    def validate_parallel_constructor(
        cls, owner: type, cfg: object, overrides: object
    ) -> None:
        from .config import ParallelGateCompositionConfig

        if (
            not isinstance(cfg, ParallelGateCompositionConfig)
            or cfg.registry_owner() is not owner
        ):
            raise TypeError(
                f"{owner.__name__} cannot use {type(cfg).__name__}. "
                "Pass the configuration registered for this gate."
            )
        cls.validate_runtime_config(cfg, overrides, type(cfg))

    @staticmethod
    def validate_runtime_config(cfg: object, overrides: object, expected: type) -> None:
        if type(cfg) is not expected or (
            overrides is not None and type(overrides) is not expected
        ):
            raise TypeError(
                f"Gate configuration and overrides must use {expected.__name__}."
            )

    @staticmethod
    def validate_operands(
        current: Tensor, source: Tensor, input_dim: int, output_dim: int
    ) -> None:
        import torch

        if not torch.is_tensor(source) or not torch.is_tensor(current):
            raise TypeError("Parallel gate requires value and source tensors.")
        if (
            source.ndim < 2
            or current.ndim < 2
            or source.shape[:-1] != current.shape[:-1]
            or source.shape[-1] != input_dim
            or current.shape[-1] != output_dim
        ):
            raise ValueError(
                f"Parallel gate requires matching rows and widths {input_dim} -> {output_dim}, "
                f"got source {tuple(source.shape)} and value {tuple(current.shape)}."
            )

    @staticmethod
    def validate_projection_result(logits: Tensor, current: Tensor, width: int) -> None:
        import torch

        if not torch.is_tensor(logits) or logits.shape != (*current.shape[:-1], width):
            raise ValueError(
                f"Gate projection must preserve rows and output exactly {width} features."
            )

    @classmethod
    def validate_bound_config(cls, cfg: ParallelGateCompositionConfig) -> None:
        cls.validate_projection(
            cfg, cast(int, cfg.input_dim), cast(int, cfg.output_dim)
        )

    @staticmethod
    def validate_no_gate_loss(loss: Tensor | None) -> None:
        if loss is not None:
            raise ValueError("Gate models must be loss-free.")
