from emperor.attention._variants.linear_attention.layer import LinearAttention
from emperor.attention._variants.performer.processing import PerformerAttentionProcessor
from emperor.attention._variants.performer.validation import PerformerAttentionValidator


class PerformerAttention(LinearAttention):
    processor: PerformerAttentionProcessor
    VALIDATOR = PerformerAttentionValidator
    PROCESSOR = PerformerAttentionProcessor

    def redraw_features(self) -> None:
        self.processor.feature_map.redraw()
