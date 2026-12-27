from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._config import LinformerAttentionConfig
from emperor.attention._ops.masking import KeyPaddingMask
from emperor.attention._ops.projection import SeparateQKVProjector
from emperor.attention._ops.reshaping import AttentionReshaper
from emperor.attention._variants.linformer.processing import LinformerProcessor
from emperor.attention._variants.linformer.validation import LinformerValidator


class LinformerAttention(MultiHeadAttentionAbstract):
    """Project token features first, then compress the sanitized source rows."""

    cfg: LinformerAttentionConfig
    VALIDATOR = LinformerValidator

    def _build_attention_components(self) -> None:
        self.projector = SeparateQKVProjector(self.cfg)
        self.reshaper = AttentionReshaper(self.cfg)
        self.processor = LinformerProcessor(self.cfg, self.projector, self.reshaper)
        self.masks = KeyPaddingMask(self.cfg)
