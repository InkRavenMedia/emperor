"""Shared head geometry with separately constructed token and slot projections."""

from typing import cast

from emperor.attention._base import MultiHeadAttentionAbstract
from emperor.attention._variants.mixture.bias import MixtureOfAttentionHeadsKeyValueBias
from emperor.attention._variants.mixture.config import (
    MixtureAttentionConfig,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.attention._variants.mixture.masking import MixtureOfAttentionHeadsMask
from emperor.attention._variants.mixture.processing import (
    MixtureOfAttentionHeadsProcessor,
)
from emperor.attention._variants.mixture.projection import SparseTopKAttentionProjector
from emperor.attention._variants.mixture.reshaping import (
    MixtureOfAttentionHeadsReshaper,
)
from emperor.attention._variants.mixture.soft import (
    SoftMixtureAttentionProcessor,
    SoftMixtureAttentionProjector,
)
from emperor.attention._variants.mixture.soft_validation import (
    SoftMixtureAttentionValidator,
)
from emperor.attention._variants.mixture.validation import SparseTopKAttentionValidator
from emperor.attention._variants.mixture.zero_attention import (
    MixtureOfAttentionHeadsZeroAttention,
)


class MixtureAttention(MultiHeadAttentionAbstract):
    def _build_attention_components(self) -> None:
        config = cast(MixtureAttentionConfig, self.cfg)
        self.reshaper = MixtureOfAttentionHeadsReshaper(config)
        self.masks = MixtureOfAttentionHeadsMask(config)


class SparseTopKAttention(MixtureAttention):
    cfg: SparseTopKAttentionConfig
    VALIDATOR = SparseTopKAttentionValidator
    BIAS_HANDLER = MixtureOfAttentionHeadsKeyValueBias
    ZERO_ATTENTION_HANDLER = MixtureOfAttentionHeadsZeroAttention

    def _build_attention_components(self) -> None:
        self.projector = SparseTopKAttentionProjector(self.cfg)
        super()._build_attention_components()
        self.processor = MixtureOfAttentionHeadsProcessor(
            self.cfg, self.projector, self.reshaper
        )


class SoftMixtureAttention(MixtureAttention):
    cfg: SoftMixtureAttentionConfig
    VALIDATOR = SoftMixtureAttentionValidator

    def _build_attention_components(self) -> None:
        self.projector = SoftMixtureAttentionProjector(self.cfg)
        super()._build_attention_components()
        self.processor = SoftMixtureAttentionProcessor(
            self.cfg, self.projector, self.reshaper
        )
