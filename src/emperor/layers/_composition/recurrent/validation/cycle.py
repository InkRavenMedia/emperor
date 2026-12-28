from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from torch import Tensor

from emperor.layers._composition.recurrent.validation.common import (
    RecurrentCompositionValidator,
)
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig


class RecurrentCycleValidator(RecurrentCompositionValidator):
    OWNER_NAME: ClassVar[str]
    TRANSITION_NAME: ClassVar[str]

    @classmethod
    def _validate_cycle_dimensions(
        cls, config: RecurrentCompositionConfig, *cycle_fields: str
    ) -> None:
        cls.validate_required_fields(config)
        if config.supervision_configs is not None:
            SupervisionConfig.resolve_many(
                config.supervision_configs,
                location=f"{type(config).__name__}.supervision_configs",
            )
        dimension_fields = ("input_dim", "output_dim", *cycle_fields)
        for field_name in dimension_fields:
            value = getattr(config, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{field_name} must be int for {cls.OWNER_NAME}Config, "
                    f"got {type(value).__name__}"
                )
        dimensions = {name: getattr(config, name) for name in dimension_fields}
        cls.validate_dimensions(**dimensions)

    @classmethod
    def _validate_iteration_controls(
        cls,
        config: RecurrentCompositionConfig,
        *,
        maximum_iterations: int,
        transitions_per_iteration: int,
    ) -> None:
        cls.ITERATION_VALIDATOR.validate_iteration_controls(
            config,
            maximum_iterations=maximum_iterations,
            transitions_per_iteration=transitions_per_iteration,
        )
        cls.ITERATION_VALIDATOR.validate_smooth_growth(
            config,
            transitions_per_iteration=transitions_per_iteration,
        )

    @classmethod
    def _validate_stable_dimensions(cls, config: RecurrentCompositionConfig) -> None:
        if config.input_dim != config.output_dim:
            raise ValueError(
                f"input_dim and output_dim must be equal for {cls.OWNER_NAME}Config, "
                f"got input_dim={config.input_dim} and output_dim={config.output_dim}."
            )

    @classmethod
    def _validate_cycle_controllers(
        cls, config: RecurrentCompositionConfig, transitions_per_iteration: int
    ) -> None:
        cls._validate_recurrent_controller_config(config)
        if config.gradient_transition_count is None or config.halting_config is None:
            return

        required_update_count = (
            config.gradient_transition_count + transitions_per_iteration - 1
        ) // transitions_per_iteration
        cls.HALTING_VALIDATOR.validate_required_update_count(
            config.halting_config,
            required_update_count=required_update_count,
            owner_name=type(config).__name__,
        )

    @classmethod
    def validate_state(cls, state: object, expected_feature_dim: int) -> None:
        cls._validate_variant_state(
            state, expected_feature_dim, owner_name=cls.OWNER_NAME
        )

    @classmethod
    def validate_transition_output(
        cls,
        output_state: object,
        transition_input: Tensor,
        expected_feature_dim: int,
    ) -> None:
        from emperor.layers._state import LayerState

        transition_name = cls.TRANSITION_NAME
        if not isinstance(output_state, LayerState):
            raise TypeError(
                f"{transition_name} transition block must return LayerState, got "
                f"{type(output_state).__name__}."
            )
        cls._validate_variant_hidden(
            output_state.hidden,
            expected_feature_dim,
            field_name="transition output hidden",
            owner_name=cls.OWNER_NAME,
        )
        try:
            output_state.validate_recurrent_shape(transition_input)
        except ValueError as error:
            raise ValueError(
                f"{transition_name} transition block must preserve hidden shape."
            ) from error
        if output_state.hidden.dtype != transition_input.dtype:
            raise ValueError(
                f"{transition_name} transition block must preserve hidden dtype."
            )
        if output_state.hidden.device != transition_input.device:
            raise ValueError(
                f"{transition_name} transition block must preserve hidden device."
            )
