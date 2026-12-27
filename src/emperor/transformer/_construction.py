from __future__ import annotations

from dataclasses import replace
from typing import cast

from emperor.transformer._feed_forward.config import (
    FeedForwardConfig,
    SwiGLUFeedForwardConfig,
)
from emperor.transformer._grouping import GroupedConsumers
from emperor.transformer._topology import TransformerLayerConfig
from emperor.transformer._validation import TransformerValidator


class TransformerConstructionMixin:
    VALIDATOR = TransformerValidator

    @classmethod
    def _resolve_grouping(cls, cfg: TransformerLayerConfig) -> GroupedConsumers:
        from emperor.transformer._feed_forward.variants.standard import FeedForward

        cls.VALIDATOR.validate_layer_template(cfg)
        template = cfg.feed_forward_config
        cls.VALIDATOR.FEED_FORWARD_VALIDATOR.validate_layer_template_type(template)
        bound = replace(
            cast(FeedForwardConfig | SwiGLUFeedForwardConfig, template),
            input_dim=cfg.embedding_dim,
            output_dim=cfg.embedding_dim,
        )
        uses_soft_moe = isinstance(
            bound, FeedForwardConfig
        ) and FeedForward.VALIDATOR.uses_soft_moe(bound.stack_config)
        cls.VALIDATOR.FEED_FORWARD_VALIDATOR.validate_bound_template(
            bound, uses_soft_moe
        )
        cls.VALIDATOR.validate_consumer_compatibility(cfg, uses_soft_moe)
        owner = type(cfg).__name__
        consumers = GroupedConsumers.resolve(
            (None if uses_soft_moe else template, cfg.residual_config), root=owner
        )
        consumers.validate_token_scope(owner)
        cls.VALIDATOR.validate_window_consumers(
            cfg, grouped=consumers.enabled, uses_soft_moe=uses_soft_moe
        )
        return consumers
