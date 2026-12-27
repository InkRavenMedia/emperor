from typing import TYPE_CHECKING, cast

from emperor.attention._variants.linear_attention.processing import (
    LinearAttentionProcessor,
)
from emperor.attention._variants.performer.feature_map import FavorFeatureMap

if TYPE_CHECKING:
    from emperor.attention._config import (
        LinearAttentionConfig,
        PerformerAttentionConfig,
    )


class PerformerAttentionProcessor(LinearAttentionProcessor):
    feature_map: FavorFeatureMap

    def _build_feature_map(self, cfg: "LinearAttentionConfig") -> FavorFeatureMap:
        return FavorFeatureMap(self.qk_head_dim, cast("PerformerAttentionConfig", cfg))
