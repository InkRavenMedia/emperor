"""Stack restrictions shared by coefficient and attention query models."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from emperor.layers import LayerConfig, LayerStackConfig


class ResidualModelValidator:
    """Check that the stack computes coefficients or queries without external controllers."""

    @classmethod
    def validate_stack(
        cls, model_config: LayerStackConfig, *, owner_name: str, model_role: str
    ) -> None:
        from emperor.layers import LayerConfig
        from emperor.linears import LinearLayerConfig

        field_path = f"{owner_name}.model_config"
        layer_config = model_config.layer_config
        if type(layer_config) is not LayerConfig:
            raise TypeError(
                f"{field_path}.layer_config must be exactly LayerConfig, "
                f"got {type(layer_config).__name__}."
            )
        if not isinstance(layer_config.layer_model_config, LinearLayerConfig):
            raise TypeError(
                f"{field_path}.layer_config.layer_model_config must be "
                f"LinearLayerConfig, got {type(layer_config.layer_model_config).__name__}."
            )

        cls.__validate_controllers(model_config, layer_config, field_path, model_role)

    @staticmethod
    def __validate_controllers(
        model_config: LayerStackConfig,
        layer_config: LayerConfig,
        field_path: str,
        model_role: str,
    ) -> None:
        controllers = {
            "layer_config.gate_config": layer_config.gate_config,
            "layer_config.halting_config": layer_config.halting_config,
            "layer_config.memory_config": layer_config.memory_config,
            "shared_gate_config": model_config.shared_gate_config,
            "shared_halting_config": model_config.shared_halting_config,
            "shared_memory_config": model_config.shared_memory_config,
        }
        for path, controller in controllers.items():
            if controller is not None:
                raise ValueError(
                    f"{field_path}.{path} must be None for a residual {model_role} model."
                )
