from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._config import SynthesizerAttentionConfig
from emperor.attention._ops.masking import Mask
from emperor.attention._variants.synthesizer.processing import SynthesizerProcessor
from emperor.attention._variants.synthesizer.projection import (
    SynthesizerProjector,
    SynthesizerReshaper,
)
from emperor.attention._variants.synthesizer.validation import SynthesizerValidator


class SynthesizerAttention(MultiHeadAttentionAbstract):
    """Attention scores from fixed positions or a query network, without learned keys."""

    cfg: SynthesizerAttentionConfig
    VALIDATOR = SynthesizerValidator

    def _build_attention_components(self) -> None:
        self.projector = SynthesizerProjector(self.cfg)
        self.reshaper = SynthesizerReshaper(self.cfg)
        self.processor = SynthesizerProcessor(self.cfg, self.projector, self.reshaper)
        self.masks = Mask(self.cfg, query_offset=self.cfg.query_offset or 0)
