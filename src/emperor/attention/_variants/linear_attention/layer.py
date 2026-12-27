from typing import ClassVar

from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._config import LinearAttentionConfig
from emperor.attention._ops.masking import KeyPaddingMask
from emperor.attention._ops.projection import SeparateQKVProjector
from emperor.attention._ops.reshaping import AttentionReshaper
from emperor.attention._variants.linear_attention.processing import (
    LinearAttentionProcessor,
)
from emperor.attention._variants.linear_attention.validation import (
    LinearAttentionValidator,
)


class LinearAttention(MultiHeadAttentionAbstract):
    """Positive-feature attention with invocation-local key/value summaries."""

    cfg: LinearAttentionConfig
    VALIDATOR = LinearAttentionValidator
    PROCESSOR: ClassVar[type[LinearAttentionProcessor]] = LinearAttentionProcessor

    def _build_attention_components(self) -> None:
        self.projector = SeparateQKVProjector(self.cfg)
        self.reshaper = AttentionReshaper(self.cfg)
        self.processor = self.PROCESSOR(self.cfg, self.projector, self.reshaper)
        self.masks = KeyPaddingMask(self.cfg)
