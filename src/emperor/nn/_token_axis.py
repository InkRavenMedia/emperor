from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar, cast

from emperor._validation import AdaptiveGroupingTraversal
from emperor.config import ConfigBase

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        GroupingConfig,
    )

_Config = TypeVar("_Config", bound=ConfigBase)


@dataclass(frozen=True)
class TokenAxisModel:
    input_dim: int
    output_dim: int

    def prepare(self, config: _Config) -> _Config:
        prepared = deepcopy(config)
        self.__bind_dimensions(prepared)
        for _, child in AdaptiveGroupingTraversal(
            prepared, root="token_axis"
        ).configs():
            augmentation = cast("AdaptiveParameterAugmentationConfig", child)
            grouping = cast("GroupingConfig", augmentation.grouping_config)
            augmentation.grouping_config = replace(grouping)
        return prepared

    def __bind_dimensions(self, config: ConfigBase) -> None:
        for name, value in (
            ("input_dim", self.input_dim),
            ("output_dim", self.output_dim),
        ):
            if name in config.__dataclass_fields__:
                setattr(config, name, value)
        stack = getattr(config, "stack_config", None)
        if isinstance(stack, ConfigBase):
            self.__bind_dimensions(stack)
        transitions = getattr(config, "transition_configs", None)
        if callable(transitions):
            for transition in cast(tuple[ConfigBase, ...], transitions()):
                self.__bind_dimensions(transition)
