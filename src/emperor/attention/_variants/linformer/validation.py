from typing import TYPE_CHECKING, cast

from emperor.attention._config import LinformerAttentionConfig
from emperor.attention._validation import SummaryAttentionValidator

if TYPE_CHECKING:
    from emperor.attention._base import MultiHeadAttentionAbstract


class LinformerValidator(SummaryAttentionValidator):
    SUPPORTS_SLOT_DROPOUT = True
    OPTIONAL_FIELDS = SummaryAttentionValidator.OPTIONAL_FIELDS | {
        "rank",
        "share_heads_flag",
    }

    @classmethod
    def validate(cls, model: "MultiHeadAttentionAbstract") -> None:
        super().validate(model)
        cfg = cast(LinformerAttentionConfig, model.cfg)
        cls.validate_optional_flag("share_heads_flag", cfg.share_heads_flag)
        if cfg.rank is not None and (
            type(cfg.rank) is not int
            or not 1 <= cfg.rank <= model.source_sequence_length
        ):
            raise ValueError(
                "rank must be a positive integer within the configured source capacity."
            )
        if model.causal_attention_mask_flag:
            raise ValueError(
                "Global source compression cannot enforce causal visibility."
            )
