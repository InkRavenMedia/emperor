"""Dispatch sources to slots and compute combination weights for full restoration."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import RecurrentSlotLayout
from emperor.compression._base import Compression
from emperor.compression._config import CompressionConfig
from emperor.compression._options import CompressionAxisOptions, RestorationOptions
from emperor.linears import LinearLayerConfig
from emperor.nn import ForwardSchedule, SoftSlotRouting

if TYPE_CHECKING:
    from emperor.layers import LayerState


class SoftSlotCompression(Compression):
    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__(config, overrides)
        generator = None
        if self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            generator = self._prepare_generator()
            self._projection.bind_channel_sharing(generator)
        feature_dim = (
            1 if self.axis is CompressionAxisOptions.FEATURE else self.input_dim
        )
        self.scorer = self.__build_scorer(self.cfg.scorer_config, feature_dim)
        self._batch_scores = getattr(self.scorer, "supports_batched_scoring", False)
        self._build_generator(generator)

    def __build_scorer(self, scorer_config: object, feature_dim: int) -> nn.Module:
        if scorer_config is None:
            scorer_config = LinearLayerConfig(bias_flag=True)
        if not isinstance(scorer_config, LinearLayerConfig):
            raise TypeError(
                "Compression scorer_config must be a linear or adaptive linear config."
            )
        for name, expected in (
            ("input_dim", feature_dim),
            ("output_dim", self.max_slots),
        ):
            value = getattr(scorer_config, name)
            if value is not None and value != expected:
                raise ValueError(
                    f"Compression scorer {name} must be {expected}, got {value}."
                )
        slot_scorer_config = self.configure_block(
            scorer_config, include_row_groups=True
        )
        return slot_scorer_config.build(
            LinearLayerConfig(input_dim=feature_dim, output_dim=self.max_slots)
        )

    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, SoftSlotRouting | None]:
        # For feature compression each row is its own sequence of F scalars.
        by_feature = self.axis is CompressionAxisOptions.FEATURE
        features = hidden.reshape(-1, self.input_dim, 1) if by_feature else hidden
        scored = self._score(features, state_type, image_count=hidden.size(0))
        logits = scored.hidden[..., : min(features.size(1), self.max_slots)]
        routing = SoftSlotRouting()
        if self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            dispatch = routing.compute_dispatch_weights(logits)
            slots = routing.pool_tokens_with_dispatch_weights(features, dispatch)
            return slots, scored.loss, None
        slots = routing.compress_tokens(features, logits)
        if by_feature:
            slots = slots.reshape(*hidden.shape[:-1], self.max_slots)
        return slots, scored.loss, routing

    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, None]:
        routing = cast(SoftSlotRouting, context)
        if self.axis is CompressionAxisOptions.FEATURE:
            slots = hidden.reshape(-1, self.max_slots, 1)
            restored = routing.decompress_slots(slots)
            return restored.reshape(*hidden.shape[:-1], self.input_dim), None
        return routing.decompress_slots(hidden), None

    def _score(
        self,
        features: Tensor,
        state_type: type[LayerState],
        *,
        image_count: int | None = None,
    ) -> LayerState:
        if getattr(self.scorer, "adaptive_cfg", None) is not None:
            if image_count is None:
                image_count = features.size(0)
            rows_per_image = features.size(0) // image_count
            with RecurrentSlotLayout.bind(features.size(1)):
                if self._batch_scores:
                    with ForwardSchedule.batched_calls(
                        image_count, rows_per_image * features.size(1)
                    ):
                        return state_type.run_tensor_module(self.scorer, features)
                example_scores: list[LayerState]
                if rows_per_image == 1:
                    example_scores = [
                        state_type.run_tensor_module(self.scorer, example)
                        for example in features
                    ]
                else:
                    # Each token's scalar features have their own grouping, but
                    # all rows of one image share a single adaptive schedule step.
                    example_scores = []
                    for image in features.chunk(image_count):
                        with ForwardSchedule.once_per_recurrent_run():
                            example_scores.extend(
                                state_type.run_tensor_module(self.scorer, row)
                                for row in image
                            )
            return replace(
                example_scores[0],
                hidden=torch.stack([scores.hidden for scores in example_scores]),
                loss=state_type.sum_losses(*(scores.loss for scores in example_scores)),
            )
        flat_scores = state_type.run_tensor_module(self.scorer, features.flatten(0, 1))
        return replace(
            flat_scores,
            hidden=flat_scores.hidden.reshape(*features.shape[:2], self.max_slots),
        )
