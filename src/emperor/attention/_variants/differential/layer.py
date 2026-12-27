from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._config import DifferentialAttentionConfig
from emperor.attention._ops.masking import Mask
from emperor.attention._ops.projection import SeparateQKVProjector
from emperor.attention._ops.reshaping import AttentionReshaper
from emperor.attention._variants.differential.processing import (
    DifferentialAttentionProcessor,
)
from emperor.attention._variants.differential.validation import (
    DifferentialAttentionValidator,
)


class DifferentialAttention(MultiHeadAttentionAbstract):
    """Two masked query/key streams per head sharing one value projection."""

    cfg: DifferentialAttentionConfig
    VALIDATOR = DifferentialAttentionValidator

    def _build_attention_components(self) -> None:
        self.projector = SeparateQKVProjector(self.cfg)
        self.reshaper = AttentionReshaper(self.cfg)
        self.processor = DifferentialAttentionProcessor(
            self.cfg, self.projector, self.reshaper
        )
        self.masks = Mask(self.cfg)
