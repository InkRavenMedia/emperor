from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
        GroupingConfig,
    )
    from emperor.transformer._grouping import GroupedConsumers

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


class GroupedConsumersValidator:
    @staticmethod
    def validate_token_scope(consumers: GroupedConsumers, owner_name: str) -> None:
        from emperor.augmentations.adaptive_parameters import (
            AdaptiveParameterGroupingScopeOptions,
        )

        for path, augmentation in consumers.direct:
            grouping = cast("GroupingConfig", augmentation.grouping_config)
            if grouping.scope is AdaptiveParameterGroupingScopeOptions.ROWS:
                raise ValueError(
                    f"{owner_name} feed-forward does not support ROWS adaptive parameter "
                    "grouping; use SEQUENCE for token inputs or grouping_config=None. Found grouping "
                    f"at {path}."
                )

    @staticmethod
    def validate_sequence(
        consumers: GroupedConsumers, inputs: Tensor, *, batch_first: bool
    ) -> None:
        order = "BATCH_FIRST" if batch_first else "SEQUENCE_FIRST"
        sequence_length = inputs.size(1 if inputs.ndim == 3 and batch_first else 0)
        for path, augmentation in consumers.direct:
            owner = cast("_AdaptiveOwner", augmentation.registry_owner())
            owner.VALIDATOR.validate_grouping_sequence_input(
                augmentation,
                sequence_length=sequence_length,
                input_order=order,
                path=path,
            )

    @staticmethod
    def validate_padding(consumers: GroupedConsumers, padding: Tensor | None) -> None:
        if (
            consumers.enabled
            and padding is not None
            and consumers.excluded_tokens(padding).any()
        ):
            raise ValueError(
                "Adaptive grouping requires all-valid inputs; target padding mask excludes positions."
            )
