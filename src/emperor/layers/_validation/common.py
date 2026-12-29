from __future__ import annotations

import warnings
from dataclasses import replace
from numbers import Integral
from typing import TYPE_CHECKING, TypeGuard, cast

import torch

from emperor._validation import AdaptiveGroupingTraversal
from emperor.compression import (
    Compression,
    CompressionAxisOptions,
    CompressionConfig,
)
from emperor.config import ConfigBase

if TYPE_CHECKING:
    from emperor.halting import HaltingInterface, HaltingStateBase
    from emperor.layers._config import LayerConfig, LayerStackConfig
    from emperor.layers._state import LayerState
    from emperor.memory import MemoryInterface

_HALTING_CONFIG_FIELDS = (
    "input_dim",
    "threshold",
    "dropout_probability",
    "hidden_state_mode",
    "halting_gate_config",
)
_MEMORY_CONFIG_FIELDS = (
    "input_dim",
    "output_dim",
    "memory_position_option",
    "test_time_training_learning_rate",
    "test_time_training_num_inner_steps",
    "model_config",
)


class LayerCompressionValidator:
    @classmethod
    def validate_stack(cls, stack: LayerStackConfig) -> None:
        cls.validate(stack)
        layer = stack.layer_config
        if layer is None or layer.compression_config is None:
            return
        from emperor.layers._config import MirroredLayerStackConfig

        processing = stack.processing_config()
        uses_hidden = processing.num_layers != 1 or isinstance(
            stack, MirroredLayerStackConfig
        )
        if uses_hidden and processing.input_dim != processing.hidden_dim:
            raise ValueError(
                "Per-layer compression requires a constant processing width."
            )
        cls.validate(
            replace(
                layer, input_dim=processing.input_dim, output_dim=processing.output_dim
            )
        )
        outer = stack.compression_config
        inner = layer.compression_config
        if not inner.requires_fixed_sequence:
            return
        if outer is not None:
            Compression.VALIDATOR.validate_enclosed(outer, inner)
        length = (
            inner.patch_layout.length if inner.patch_layout else inner.sequence_length
        )
        if (
            outer is None
            or outer.axis is CompressionAxisOptions.FEATURE
            or length is None
        ):
            return
        assert outer.max_slots is not None
        outer_length = (
            outer.patch_layout.length if outer.patch_layout else outer.sequence_length
        )
        if length > outer.max_slots or (
            outer_length is not None and length != outer.compressed_length(outer_length)
        ):
            raise ValueError(
                "Layer sequence_length is incompatible with stack compression."
            )

    @classmethod
    def validate(cls, owner: LayerConfig | LayerStackConfig) -> None:
        compression = cast(object, owner.compression_config)
        if compression is None:
            return
        from emperor.layers._config import LayerStackConfig
        from emperor.layers._layer import Layer

        if not isinstance(compression, CompressionConfig):
            raise TypeError("compression_config must be a CompressionConfig.")
        if owner.input_dim != owner.output_dim:
            raise ValueError("Compression requires equal input_dim and output_dim.")
        if compression.input_dim not in (None, owner.input_dim):
            raise ValueError(
                "Compression input_dim must match the layer or stack width."
            )
        Compression.VALIDATOR.validate(replace(compression, input_dim=owner.input_dim))
        layer = owner.layer_config if isinstance(owner, LayerStackConfig) else owner
        assert layer is not None
        expansion = getattr(layer, "sequence_expansion_config", None)
        if expansion is not None and (
            getattr(expansion, "policy", None) is None
            or compression.requires_fixed_sequence
            or compression.axis is CompressionAxisOptions.FEATURE
        ):
            raise ValueError(
                "Compression with sequence expansion requires a scheduled owner and variable sequence restoration."
            )
        model = layer.layer_model_config
        Compression.VALIDATOR.validate_enclosed(compression, model)
        validator = getattr(layer.registry_owner(), "VALIDATOR", None)
        is_spatial_model = getattr(
            validator, "is_spatial_model", Layer.VALIDATOR.is_spatial_model
        )
        if is_spatial_model(model):
            raise ValueError("Compression requires feature-last inputs.")
        if compression.axis is CompressionAxisOptions.FEATURE and not (
            hasattr(model, "input_dim") and hasattr(model, "output_dim")
        ):
            raise ValueError(
                "Feature compression requires a model with configurable "
                "input_dim and output_dim."
            )
        validate = getattr(validator, "validate_compression", None)
        if callable(validate):
            validate(layer, compression)

    @staticmethod
    def validate_recurrent_compression(
        compression: object, output_dim: int | None
    ) -> None:
        if not isinstance(compression, CompressionConfig):
            raise TypeError("compression_config must be a CompressionConfig.")
        if compression.axis is CompressionAxisOptions.FEATURE:
            raise ValueError("Recurrent transitions require SEQUENCE compression.")
        if compression.input_dim not in (None, output_dim):
            raise ValueError(
                "Recurrent compression input_dim must match the transition width."
            )


class LayerControllerValidator:
    @staticmethod
    def matches_config_contract(
        config: object, field_names: tuple[str, ...]
    ) -> TypeGuard[ConfigBase]:
        return isinstance(config, ConfigBase) and all(
            hasattr(config, field_name) for field_name in field_names
        )

    @staticmethod
    def validate_grouping(
        config: ConfigBase,
        *,
        owner_name: str,
        controllers: tuple[tuple[str, object | None], ...],
    ) -> None:
        active_controller_names = tuple(
            name for name, controller in controllers if controller is not None
        )
        if not active_controller_names:
            return

        grouping_paths = AdaptiveGroupingTraversal(config, root=owner_name).paths()
        if not grouping_paths:
            return
        controller_list = ", ".join(active_controller_names)
        raise ValueError(
            f"{owner_name} cannot combine enabled adaptive parameter grouping with "
            f"{controller_list}: context sharing is restricted inside "
            f"memory owners. Found grouping at {grouping_paths[0]}."
        )

    @staticmethod
    def implements_halting_interface(
        model: object,
    ) -> TypeGuard[HaltingInterface[HaltingStateBase]]:
        return callable(getattr(model, "update_halting_state", None)) and callable(
            getattr(model, "finalize_weighted_accumulation", None)
        )

    @staticmethod
    def implements_memory_interface(model: object) -> TypeGuard[MemoryInterface]:
        return callable(model) and hasattr(model, "memory_position_option")


class LayerHaltingValidator:
    @classmethod
    def validate_layer_owner(
        cls, halting_config: ConfigBase, *, field_name: str, owner_name: str
    ) -> None:
        cls.validate_lifecycle_owner(
            halting_config, field_name=field_name, owner_name=owner_name
        )
        cls.validate_minimum_steps(halting_config, owner_name, enforce_step_limit=True)

    @classmethod
    def validate_lifecycle_owner(
        cls,
        halting_config: ConfigBase,
        *,
        field_name: str,
        owner_name: str,
    ) -> None:
        try:
            owner = halting_config.registry_owner()
        except NotImplementedError as exc:
            raise ValueError(
                f"{field_name} must be a concrete halting config for {owner_name}"
            ) from exc

        if cls.__implements_lifecycle(owner):
            cls.validate_minimum_steps(halting_config, owner_name)
            return
        built_owner_name = getattr(owner, "__name__", type(owner).__name__)
        raise ValueError(
            f"{field_name} {type(halting_config).__name__} builds "
            f"{built_owner_name}, which does not implement the HaltingInterface "
            f"required by {owner_name}"
        )

    @staticmethod
    def __implements_lifecycle(owner: object) -> bool:
        supports_interface = getattr(owner, "implements_halting_interface", None)
        return (
            isinstance(owner, type)
            and callable(supports_interface)
            and bool(supports_interface())
        )

    @staticmethod
    def warn_if_predictor_inactive(
        model: HaltingInterface[HaltingStateBase] | None,
        *,
        reachable_updates: int,
        owner_name: str,
    ) -> None:
        if getattr(model, "requires_nonterminal_proposal", False) is not True:
            return
        minimum = getattr(model, "min_steps", None)
        if minimum is not None and reachable_updates <= minimum:
            warnings.warn(
                f"{owner_name}: ACT predictor never runs. At maximum depth "
                f"reachable_updates={reachable_updates}, min_steps={minimum}. "
                "The final answer spends the remainder without a prediction. "
                f"To enable ACT, allow at least {minimum + 1} tracked answers. "
                "Omit gradient_transition_count and choose a prefix within "
                "your memory budget (no_gradient_transition_count=0 tracks "
                "all executed transitions). Increase maximum depth if needed.",
                stacklevel=3,
            )

    @classmethod
    def validate_required_update_count(
        cls,
        halting_config: ConfigBase,
        *,
        required_update_count: int,
        owner_name: str,
    ) -> None:
        cls.validate_minimum_steps(
            halting_config, owner_name, required_update_count=required_update_count
        )

    @classmethod
    def validate_minimum_steps(
        cls,
        halting_config: ConfigBase,
        owner_name: str,
        *,
        required_update_count: int = 1,
        enforce_step_limit: bool = False,
    ) -> None:
        configured = getattr(halting_config, "min_steps", None)
        if configured is None:
            minimum = 1
        else:
            cls.validate_positive_step_count(configured, "min_steps")
            minimum = int(configured)
        if minimum != 1:
            cls.validate_minimum_step_delay(halting_config, owner_name, minimum)
        if enforce_step_limit:
            cls.__validate_step_limit(
                minimum, owner_step_limit=None, owner_name=owner_name
            )
        if minimum < required_update_count:
            guidance = ""
            strategy = halting_config.registry_owner()
            if getattr(strategy, "requires_nonterminal_proposal", False) is True:
                guidance = (
                    " ACT can stop before the exact gradient suffix completes. "
                    "To allow early exit, omit gradient_transition_count and set "
                    "no_gradient_transition_count to leave more than min_steps "
                    "answer updates within your gradient budget."
                )
            raise ValueError(
                "halting_config.min_steps must be greater than or equal to the required "
                f"update count for {owner_name}, received min_steps={minimum} and "
                f"required_update_count={required_update_count}.{guidance}"
            )

    @classmethod
    def __validate_step_limit(
        cls,
        minimum: int,
        *,
        owner_step_limit: int | None,
        owner_name: str,
    ) -> None:
        if minimum == 1:
            return
        if owner_step_limit is None:
            raise ValueError(
                f"halting_config.min_steps={minimum} is not supported for {owner_name}. "
                "This owner has no defined owner step limit."
            )
        cls.validate_positive_step_count(owner_step_limit, "owner_step_limit")
        if minimum > int(owner_step_limit):
            raise ValueError(
                "min_steps must be less than or equal to the owner step limit, "
                f"received min_steps={minimum} and owner_step_limit={owner_step_limit}."
            )

    @staticmethod
    def validate_minimum_step_delay(
        halting_config: ConfigBase, owner_name: str, minimum: int
    ) -> None:
        strategy = halting_config.registry_owner()
        if getattr(strategy, "supports_minimum_step_delay", False) is not True:
            raise ValueError(
                f"halting_config.min_steps={minimum} requires minimum-step delay "
                f"support for {owner_name}. Strategy {strategy.__name__} can halt "
                "on its first step."
            )

    @staticmethod
    def validate_positive_step_count(value: object, field_name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(
                f"{field_name} must be an integer or None, received {type(value).__name__}"
            )
        if value < 1:
            raise ValueError(
                f"{field_name} must be greater than or equal to 1, received {value}"
            )


class LayerSequenceValidator:
    @staticmethod
    def is_spatial_model(model: object) -> bool:
        return callable(getattr(model, "kernel_parameters", None))

    @staticmethod
    def validate_sequence_input(hidden: object) -> None:
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError("Sequence input must have shape [batch, rows, features].")
        if any(dimension <= 0 for dimension in hidden.shape):
            raise ValueError("Sequence input dimensions must be non-empty.")

    @staticmethod
    def validate_compression_input(compressor: Compression, state: LayerState) -> None:
        if compressor.axis is CompressionAxisOptions.SEQUENCE and state.hidden.ndim < 3:
            raise ValueError(
                "Layer sequence compression requires separate batch and token axes."
            )
