from __future__ import annotations

from dataclasses import fields
from itertools import chain
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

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
        HierarchicalReasoningModelRecurrentConfig,
    )


class HierarchicalReasoningModelRecurrentValidator(RecurrentCycleValidator):
    OWNER_NAME = "HierarchicalReasoningModelRecurrent"
    TRANSITION_NAME = "Hierarchical Reasoning Model"
    OPTIONAL_FIELDS = {
        *RECURRENT_SHARED_OPTIONAL_FIELDS,
        *GRADIENT_WINDOW_FIELDS,
    }

    @classmethod
    def validate(cls, model: object) -> None:
        config = cast("HierarchicalReasoningModelRecurrentConfig", model.cfg)
        cls.validate_config(config)
        cls._validate_runtime_owner(model, config)

    @classmethod
    def validate_config(cls, config: HierarchicalReasoningModelRecurrentConfig) -> None:
        cls.__validate_config_fields(config)
        transitions_per_iteration = cast(int, config.low_cycles) + 1
        cls._validate_iteration_controls(
            config,
            maximum_iterations=cast(int, config.high_cycles),
            transitions_per_iteration=transitions_per_iteration,
        )
        cls._validate_stable_dimensions(config)
        cls._validate_cycle_controllers(config, transitions_per_iteration)
        cls.__validate_block_configs(config)
        cls._validate_initialization_standard_deviation(
            config.initialization_standard_deviation
        )

    @classmethod
    def __validate_config_fields(
        cls, config: HierarchicalReasoningModelRecurrentConfig
    ) -> None:
        from emperor.layers._composition.recurrent.config import (
            HierarchicalReasoningModelRecurrentConfig,
        )

        if not isinstance(config, HierarchicalReasoningModelRecurrentConfig):
            raise TypeError(
                "HierarchicalReasoningModelRecurrent cfg must be a "
                "HierarchicalReasoningModelRecurrentConfig, "
                f"got {type(config).__name__}."
            )
        cls._validate_cycle_dimensions(config, "high_cycles", "low_cycles")

    @staticmethod
    def __validate_block_configs(
        config: HierarchicalReasoningModelRecurrentConfig,
    ) -> None:
        from emperor.layers._composition.recurrent.config import (
            RecurrentCompositionConfig,
        )

        for field_name in ("high_block_config", "low_block_config"):
            block_config = getattr(config, field_name)
            if not isinstance(block_config, ConfigBase):
                raise TypeError(
                    f"{field_name} must be an instance of ConfigBase for "
                    f"HierarchicalReasoningModelRecurrentConfig, got {type(block_config).__name__}"
                )
            if isinstance(block_config, RecurrentCompositionConfig):
                raise ValueError(
                    f"{field_name} cannot contain another recurrent composition."
                )
            block_fields = {field.name for field in fields(block_config)}
            if not {"input_dim", "output_dim"}.issubset(block_fields):
                raise TypeError(
                    f"{field_name} must declare dataclass fields input_dim and "
                    "output_dim for HierarchicalReasoningModelRecurrentConfig."
                )

    @classmethod
    def validate_role_ownership(cls, high: nn.Module, low: nn.Module) -> None:
        if high is low or not cls.__storage(high).isdisjoint(cls.__storage(low)):
            raise ValueError(
                "high_block_config and low_block_config must build independent "
                "modules, parameters and buffers."
            )

    @staticmethod
    def __storage(model: nn.Module) -> set[object]:
        storage: set[object] = set()
        for value in chain(model.parameters(), model.buffers()):
            if nn.parameter.is_lazy(value) or value.layout != torch.strided:
                storage.add(value)
            elif value.numel():
                storage.add(value.untyped_storage())
        return storage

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
            owner_name="HierarchicalReasoningModelRecurrent",
        )

    @classmethod
    def validate_initial_buffers(
        cls,
        hidden: Tensor,
        high_initial: Tensor,
        low_initial: Tensor,
        expected_feature_dim: int,
    ) -> None:
        for buffer_name, initial_buffer in (
            ("high_initial", high_initial),
            ("low_initial", low_initial),
        ):
            cls.validate_initial_buffer(
                initial_buffer,
                hidden,
                name=buffer_name,
                expected_feature_dim=expected_feature_dim,
            )
