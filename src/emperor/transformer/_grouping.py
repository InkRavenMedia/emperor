"""Grouping decisions that must survive changes to the caller's template."""

from copy import copy, deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        GroupingConfig,
    )

    class _SequenceValidator(Protocol):
        def validate_grouping_sequence_input(
            self,
            config: AdaptiveParameterAugmentationConfig,
            *,
            sequence_length: int,
            input_order: str,
            path: str,
        ) -> None: ...

    class _AdaptiveOwner(Protocol):
        VALIDATOR: _SequenceValidator


@dataclass(frozen=True)
class GroupedConsumers:
    """Direct consumers depend on token order. Routed consumers see expert rows."""

    enabled: bool
    direct: tuple[tuple[str, "AdaptiveParameterAugmentationConfig"], ...]

    @classmethod
    def resolve(cls, config: object, *, root: str) -> "GroupedConsumers":
        enabled = False
        direct: list[tuple[str, AdaptiveParameterAugmentationConfig]] = []
        for visit in AdaptiveGroupingTraversal(config, root=root).visits():
            enabled = True
            if visit.expert_path is None:
                # Copy the mutable layout and its recurrent-slot binding without
                # duplicating unrelated weight, bias or mask generators.
                augmentation = copy(
                    cast("AdaptiveParameterAugmentationConfig", visit.config)
                )
                augmentation.grouping_config = deepcopy(augmentation.grouping_config)
                direct.append((visit.path, augmentation))
        return cls(enabled, tuple(direct))

    def validate_token_scope(self, owner_name: str) -> None:
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterGroupingScopeOptions,
        )

        for path, augmentation in self.direct:
            grouping = cast("GroupingConfig", augmentation.grouping_config)
            if grouping.scope is AdaptiveParameterGroupingScopeOptions.ROWS:
                raise ValueError(
                    f"{owner_name} feed-forward does not support ROWS adaptive parameter "
                    "grouping; use SEQUENCE for token inputs or grouping_config=None. Found grouping "
                    f"at {path}."
                )

    @property
    def default_batch_first(self) -> bool:
        """A standalone feed-forward inherits the order of its direct token groups."""
        if not self.direct:
            return True
        grouping = cast("GroupingConfig", self.direct[0][1].grouping_config)
        return (
            grouping.input_order is None or grouping.input_order.name == "BATCH_FIRST"
        )

    def validate_sequence(self, inputs: Tensor, *, batch_first: bool) -> None:
        order = "BATCH_FIRST" if batch_first else "SEQUENCE_FIRST"
        sequence_length = inputs.size(1 if inputs.ndim == 3 and batch_first else 0)
        for path, augmentation in self.direct:
            owner = cast("_AdaptiveOwner", augmentation.registry_owner())
            owner.VALIDATOR.validate_grouping_sequence_input(
                augmentation,
                sequence_length=sequence_length,
                input_order=order,
                path=path,
            )

    def validate_padding(self, padding: Tensor | None) -> None:
        if self.enabled and padding is not None and self.excluded_tokens(padding).any():
            raise ValueError(
                "Adaptive grouping requires all-valid inputs; target padding mask excludes positions."
            )

    @staticmethod
    def excluded_tokens(padding: Tensor) -> Tensor:
        """Finite additive values bias attention and leave the token present."""
        return padding if padding.dtype == torch.bool else padding.isneginf()
