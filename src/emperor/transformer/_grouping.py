from copy import copy, deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.transformer._grouping_validation import GroupedConsumersValidator

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        GroupingConfig,
    )


@dataclass(frozen=True)
class GroupedConsumers:
    VALIDATOR = GroupedConsumersValidator

    enabled: bool
    direct: tuple[tuple[str, "AdaptiveParameterAugmentationConfig"], ...]

    @classmethod
    def resolve(cls, config: object, *, root: str) -> "GroupedConsumers":
        enabled = False
        direct: list[tuple[str, AdaptiveParameterAugmentationConfig]] = []
        for visit in AdaptiveGroupingTraversal(config, root=root).visits():
            enabled = True
            if visit.expert_path is None:
                augmentation = copy(
                    cast("AdaptiveParameterAugmentationConfig", visit.config)
                )
                augmentation.grouping_config = deepcopy(augmentation.grouping_config)
                direct.append((visit.path, augmentation))
        return cls(enabled, tuple(direct))

    def validate_token_scope(self, owner_name: str) -> None:
        self.VALIDATOR.validate_token_scope(self, owner_name)

    @property
    def default_batch_first(self) -> bool:
        if not self.direct:
            return True
        grouping = cast("GroupingConfig", self.direct[0][1].grouping_config)
        return (
            grouping.input_order is None or grouping.input_order.name == "BATCH_FIRST"
        )

    def validate_sequence(self, inputs: Tensor, *, batch_first: bool) -> None:
        self.VALIDATOR.validate_sequence(self, inputs, batch_first=batch_first)

    def validate_padding(self, padding: Tensor | None) -> None:
        self.VALIDATOR.validate_padding(self, padding)

    @staticmethod
    def excluded_tokens(padding: Tensor) -> Tensor:
        return padding if padding.dtype == torch.bool else padding.isneginf()
