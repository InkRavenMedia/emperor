from emperor.attention._variants.linear_attention.layer import LinearAttention
from emperor.attention._variants.performer.processing import PerformerAttentionProcessor
from emperor.attention._variants.performer.validation import PerformerAttentionValidator


class PerformerAttention(LinearAttention):
    """FAVOR+ attention with a persistent, explicitly refreshed random feature map."""

    processor: PerformerAttentionProcessor
    VALIDATOR = PerformerAttentionValidator
    PROCESSOR = PerformerAttentionProcessor

    def redraw_features(self) -> None:
        """Advance the private feature stream without touching the learned projections."""
        self.processor.feature_map.redraw()
