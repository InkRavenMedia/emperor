from __future__ import annotations

import math
from abc import ABC, abstractmethod
from numbers import Real
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import (
    AdaptiveGroupingTraversal,
    ConfigurationVisit,
    RecurrentSlotLayout,
    ValidatorBase,
)
from emperor.compression import (
    Compression,
    CompressionConfig,
)
from emperor.layers._composition.gate.config import (
    GatePlacementOptions,
    ParallelGateCompositionConfig,
)
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._composition.recurrent.config import (
    HierarchicalReasoningModelRecurrentConfig,
    InnerThinkingRecurrentConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.layers._composition.recurrent.validation.iteration_schedule import (
    RecurrentIterationScheduleValidator,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig
from emperor.layers._composition.residual.validation import (
    ResidualConnectionValidator,
)
from emperor.layers._options import LayerNormPositionOptions, NormalizationOptions
from emperor.layers._validation.common import (
    _HALTING_CONFIG_FIELDS,
    _MEMORY_CONFIG_FIELDS,
    LayerControllerValidator,
    LayerHaltingValidator,
    LayerSequenceValidator,
)

RECURRENT_SHARED_OPTIONAL_FIELDS = {
    "smooth_iteration_growth_flag",
    "compression_config",
    "supervision_configs",
    "stopping_config",
    "gate_config",
    "residual_config",
    "halting_config",
    "memory_config",
}

if TYPE_CHECKING:
    from emperor.halting import AccelerationConfig, TokenConvergenceConfig
    from emperor.layers._composition.recurrent.config import (
        RecurrentCompositionConfig,
    )
    from emperor.layers._state import LayerState


class RecurrentCompositionValidator(LayerSequenceValidator, ValidatorBase, ABC):
    CONTROLLER_VALIDATOR = LayerControllerValidator
    HALTING_VALIDATOR = LayerHaltingValidator

    GATE_VALIDATOR = LayerGateValidator
    ITERATION_VALIDATOR = RecurrentIterationScheduleValidator
    RESIDUAL_VALIDATOR = ResidualConnectionValidator

    @classmethod
    @abstractmethod
    def validate(cls, model: object) -> None:
        pass

    @staticmethod
    def validate_stopping_input(
        stopping_config: AccelerationConfig | TokenConvergenceConfig | None,
        state: LayerState,
        training: bool,
    ) -> None:
        if stopping_config is not None:
            stopping_config.validate_input(state, training)

    @staticmethod
    def validate_built_block(model: object) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError("A transition config must build a torch.nn.Module.")

    @staticmethod
    def validate_conditional_forward(model: torch.nn.Module) -> None:
        if model.training:
            return
        stopping = getattr(model, "stopping_config", None)
        check_readout = getattr(stopping, "validate_conditional_readout", None)
        if callable(check_readout):
            check_readout()

    @staticmethod
    def validate_transition_layout(axes: dict[bool, str]) -> None:
        if len(axes) > 1:
            first, second = axes.values()
            raise ValueError(f"{first} and {second} must agree on batch_first_flag.")

    @staticmethod
    def validate_enclosing_layout(
        hidden: Tensor, batch_first: bool | None, path: str | None
    ) -> None:
        # A deferred attention axis resolves from the enclosing slot layout.
        if hidden.ndim != 3 or batch_first is None:
            return
        enclosing = RecurrentSlotLayout.current_batch_first()
        if enclosing is not None and enclosing != batch_first:
            raise ValueError(
                f"{path}.batch_first_flag must agree with the enclosing "
                f"recurrent layout (batch_first={enclosing})."
            )

    @classmethod
    def _validate_recurrent_controller_config(
        cls, config: RecurrentCompositionConfig
    ) -> None:
        owner_name = type(config).__name__
        cls.__validate_placement(config, owner_name)
        cls.__validate_normalization_config(config, owner_name)
        cls.GATE_VALIDATOR.validate_recurrent_gate_config(
            config.gate_config,
            owner_name=f"{owner_name}.gate_config",
        )
        if isinstance(config.gate_config, ParallelGateCompositionConfig):
            if config.gate_config.placement is GatePlacementOptions.EXPANSION:
                raise ValueError("EXPANSION gate placement requires a mirrored stack.")
            width = cast(int, config.output_dim)
            config.gate_config.validate_binding(width, width)
        cls.RESIDUAL_VALIDATOR.validate_residual_config(
            config.residual_config,
            owner_name=owner_name,
        )
        cls._validate_residual_execution(config)

        cls.__validate_halting_config(config.halting_config, owner_name)
        if config.stopping_config is not None:
            if not all(
                callable(getattr(config.stopping_config, name, None))
                for name in ("validate_input", "check_answer")
            ):
                raise TypeError("Expected an answer stopping config.")
            if config.halting_config is not None or isinstance(
                config, InnerThinkingRecurrentConfig
            ):
                raise ValueError(
                    "Stopping requires complete answers without weighted halting."
                )
        memory_config = config.memory_config
        cls.__validate_memory_config(memory_config, owner_name)
        cls.CONTROLLER_VALIDATOR.validate_grouping(
            config,
            owner_name=owner_name,
            controllers=(("memory_config", memory_config),),
        )

    @staticmethod
    def _validate_initialization_standard_deviation(value: object) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(
                "initialization_standard_deviation must be a finite non-negative number."
            )

    @staticmethod
    def _validate_variant_hidden(
        hidden: object,
        expected_feature_dim: int,
        field_name: str,
        owner_name: str,
    ) -> None:
        if not isinstance(hidden, Tensor) or not torch.is_floating_point(hidden):
            raise TypeError(f"{field_name} must be a floating-point Tensor.")
        if hidden.ndim < 2:
            raise ValueError(
                f"{field_name} must have rank >= 2 with feature-last layout."
            )
        if any(dimension == 0 for dimension in hidden.shape[:-1]):
            raise ValueError(f"{field_name} must have non-empty leading dimensions.")
        if hidden.shape[-1] != expected_feature_dim:
            raise ValueError(
                f"{field_name} last dimension must be {expected_feature_dim} for "
                f"{owner_name}, got {hidden.shape[-1]}."
            )

    @classmethod
    def _validate_variant_state(
        cls,
        state: object,
        expected_feature_dim: int,
        owner_name: str,
    ) -> None:
        from emperor.layers._state import LayerState

        if not isinstance(state, LayerState):
            raise TypeError(
                f"state must be an instance of LayerState for {owner_name}, "
                f"got {type(state).__name__}"
            )
        cls._validate_variant_hidden(
            state.hidden,
            expected_feature_dim,
            field_name="state.hidden",
            owner_name=owner_name,
        )

    @staticmethod
    def __validate_placement(
        config: RecurrentCompositionConfig, owner_name: str
    ) -> None:
        variable_length = isinstance(config, InnerThinkingRecurrentConfig)
        if isinstance(config.compression_config, CompressionConfig):
            Compression.VALIDATOR.validate_enclosed(
                config.compression_config, config.transition_configs()
            )
        expansions = ConfigurationVisit.expansions(config.transition_configs())
        if any(
            getattr(candidate, "policy", None) is not None for candidate in expansions
        ):
            if any(candidate != expansions[0] for candidate in expansions):
                raise ValueError(
                    "A processing hierarchy must have one consistent expansion owner, schedule and predictor."
                )
        for visit in ConfigurationVisit.walk(config, owner_name):
            if (
                variable_length
                and isinstance(visit.config, CompressionConfig)
                and visit.config.requires_fixed_sequence
            ):
                raise ValueError(
                    f"Inner thinking selects variable lengths and cannot use fixed sequence compression at {visit.path}."
                )
            validator = visit.validator
            validate_placement = getattr(
                validator, "validate_recurrent_placement", None
            )
            if callable(validate_placement):
                validate_placement(
                    visit.config, path=visit.path, recurrent_config=config
                )
        AdaptiveGroupingTraversal(config, root=owner_name).validate_row_preservation()

    @staticmethod
    def __validate_normalization_config(config: object, owner_name: str) -> None:
        for field_name, option_type in (
            ("recurrent_layer_norm_position", LayerNormPositionOptions),
            ("recurrent_normalization", NormalizationOptions),
        ):
            value = getattr(config, field_name)
            if not isinstance(value, option_type):
                raise TypeError(
                    f"{field_name} must be a {option_type.__name__} value for "
                    f"{owner_name}, got {type(value).__name__}."
                )

    @classmethod
    def __validate_halting_config(cls, halting_config: object, owner_name: str) -> None:
        if halting_config is None:
            return
        if not cls.CONTROLLER_VALIDATOR.matches_config_contract(
            halting_config, _HALTING_CONFIG_FIELDS
        ):
            raise TypeError(
                "halting_config must be an instance of HaltingConfig for "
                f"{owner_name}, got {type(halting_config).__name__}."
            )
        cls.HALTING_VALIDATOR.validate_lifecycle_owner(
            halting_config,
            field_name="halting_config",
            owner_name=owner_name,
        )

    @classmethod
    def __validate_memory_config(cls, memory_config: object, owner_name: str) -> None:
        if (
            memory_config is not None
            and not cls.CONTROLLER_VALIDATOR.matches_config_contract(
                memory_config,
                _MEMORY_CONFIG_FIELDS,
            )
        ):
            raise TypeError(
                "memory_config must be an instance of DynamicMemoryConfig for "
                f"{owner_name}, got {type(memory_config).__name__}"
            )

    @staticmethod
    def _validate_residual_execution(config: RecurrentCompositionConfig) -> None:
        if config.residual_config is None:
            return
        if isinstance(
            config,
            (
                TinyRecursiveModelRecurrentConfig,
                HierarchicalReasoningModelRecurrentConfig,
            ),
        ) and isinstance(config.residual_config, AttentionResidualConfig):
            return
        residual_owner = config.residual_config.registry_owner()
        residual_owner.VALIDATOR.validate_stateless_execution(
            config.residual_config,
            owner_name=type(config).__name__,
        )

    @staticmethod
    def _validate_runtime_owner(
        model: object, config: RecurrentCompositionConfig
    ) -> None:
        expected_owner = config.registry_owner()
        if not isinstance(model, expected_owner):
            raise TypeError(
                f"{type(config).__name__} builds {expected_owner.__name__}, not "
                f"{type(model).__name__}."
            )

    @staticmethod
    def validate_halting_output(
        output_hidden: Tensor,
        candidate_hidden: Tensor,
    ) -> None:
        if output_hidden.shape != candidate_hidden.shape:
            raise ValueError(
                "recurrent halting must preserve the candidate hidden shape."
            )
        if output_hidden.dtype != candidate_hidden.dtype:
            raise ValueError(
                "recurrent halting must preserve the candidate hidden dtype."
            )
        if output_hidden.device != candidate_hidden.device:
            raise ValueError(
                "recurrent halting must preserve the candidate hidden device."
            )

    @staticmethod
    def validate_initial_buffer(
        buffer: Tensor,
        hidden: Tensor,
        name: str,
        expected_feature_dim: int,
    ) -> None:
        if tuple(buffer.shape) != (expected_feature_dim,):
            raise ValueError(
                f"{name} must have shape ({expected_feature_dim},), got "
                f"{tuple(buffer.shape)}."
            )
        if buffer.dtype != hidden.dtype or buffer.device != hidden.device:
            raise ValueError(
                f"{name} dtype/device must match state.hidden; move the recurrent "
                "composition to the input dtype and device before forward."
            )
