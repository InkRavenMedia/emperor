from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.validation.common import (
    RECURRENT_SHARED_OPTIONAL_FIELDS,
)
from emperor.layers._composition.recurrent.validation.cycle import (
    RecurrentCycleValidator,
)
from emperor.layers._composition.recurrent.validation.iteration_schedule import (
    GRADIENT_WINDOW_FIELDS,
)

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.config import (
        TinyRecursiveModelRecurrentConfig,
    )


class TinyRecursiveModelRecurrentValidator(RecurrentCycleValidator):
    OWNER_NAME = "TinyRecursiveModelRecurrent"
    TRANSITION_NAME = "Tiny Recursive Model"
    OPTIONAL_FIELDS = {
        *RECURRENT_SHARED_OPTIONAL_FIELDS,
        *GRADIENT_WINDOW_FIELDS,
    }

    @classmethod
    def validate(cls, model: object) -> None:
        config = cast("TinyRecursiveModelRecurrentConfig", model.cfg)
        cls.validate_config(config)
        cls._validate_runtime_owner(model, config)

    @classmethod
    def validate_config(cls, config: TinyRecursiveModelRecurrentConfig) -> None:
        cls.__validate_config_fields(config)
        transitions_per_iteration = (
            cast(int, config.latent_updates_per_answer_update) + 1
        )
        cls._validate_iteration_controls(
            config,
            maximum_iterations=cast(int, config.answer_update_count),
            transitions_per_iteration=transitions_per_iteration,
        )
        cls._validate_stable_dimensions(config)
        cls._validate_cycle_controllers(config, transitions_per_iteration)
        cls.__validate_block_config(config.block_config)
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )

    @classmethod
    def __validate_config_fields(
        cls, config: TinyRecursiveModelRecurrentConfig
    ) -> None:
        from emperor.layers._composition.recurrent.config import (
            TinyRecursiveModelRecurrentConfig,
        )

        if not isinstance(config, TinyRecursiveModelRecurrentConfig):
            raise TypeError(
                "TinyRecursiveModelRecurrent cfg must be a TinyRecursiveModelRecurrentConfig, "
                f"got {type(config).__name__}."
            )
        cls._validate_cycle_dimensions(
            config, "latent_updates_per_answer_update", "answer_update_count"
        )

    @staticmethod
    def __validate_block_config(block_config: object) -> None:
        from emperor.layers._composition.recurrent.config import (
            RecurrentCompositionConfig,
        )

        if not isinstance(block_config, ConfigBase):
            raise TypeError(
                "block_config must be an instance of ConfigBase for "
                f"TinyRecursiveModelRecurrentConfig, got {type(block_config).__name__}"
            )
        if isinstance(block_config, RecurrentCompositionConfig):
            raise ValueError(
                "TinyRecursiveModelRecurrentConfig.block_config cannot contain another recurrent "
                "composition."
            )
        field_names = {field.name for field in fields(block_config)}
        missing_fields = {"input_dim", "output_dim"} - field_names
        if missing_fields:
            missing_field_list = ", ".join(sorted(missing_fields))
            raise TypeError(
                "block_config must declare dataclass fields input_dim and output_dim "
                "for TinyRecursiveModelRecurrentConfig; "
                f"{type(block_config).__name__} is missing {missing_field_list}"
            )

    @classmethod
    def validate_hidden(
        cls,
        hidden: object,
        expected_feature_dim: int,
        field_name: str,
    ) -> None:
        cls._validate_variant_hidden(
            hidden,
            expected_feature_dim,
            field_name=field_name,
            owner_name="TinyRecursiveModelRecurrent",
        )

    @classmethod
    def validate_initial_buffers(
        cls,
        hidden: Tensor,
        answer_initial: Tensor,
        latent_initial: Tensor,
        expected_feature_dim: int,
    ) -> None:
        for buffer_name, initial_buffer in (
            ("answer_initial", answer_initial),
            ("latent_initial", latent_initial),
        ):
            cls.validate_initial_buffer(
                initial_buffer,
                hidden,
                name=buffer_name,
                expected_feature_dim=expected_feature_dim,
            )
