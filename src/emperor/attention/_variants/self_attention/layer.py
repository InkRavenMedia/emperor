from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._config import SelfAttentionConfig
from emperor.attention._ops.masking import Mask
from emperor.attention._variants.self_attention.masking import WindowMask
from emperor.attention._variants.self_attention.processing import (
    SelfAttentionProcessor,
)
from emperor.attention._variants.self_attention.projection import (
    SelfAttentionProjector,
)
from emperor.attention._variants.self_attention.reshaping import SelfAttentionReshaper
from emperor.attention._variants.self_attention.validation import (
    SelfAttentionValidator,
)


class SelfAttention(MultiHeadAttentionAbstract):
    cfg: SelfAttentionConfig
    VALIDATOR = SelfAttentionValidator

    def _build_attention_components(self) -> None:
        self.return_attention_weights_flag = self.cfg.return_attention_weights_flag
        self.average_attention_weights_flag = self.cfg.average_attention_weights_flag
        self.projector = SelfAttentionProjector(self.cfg)
        self.reshaper = SelfAttentionReshaper(self.cfg)
        self.processor = SelfAttentionProcessor(self.cfg, self.projector, self.reshaper)
        self.masks = (
            Mask(self.cfg) if self.cfg.window_radius is None else WindowMask(self.cfg)
        )
