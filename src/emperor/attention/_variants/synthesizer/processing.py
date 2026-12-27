from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor.attention._config import SynthesizerAttentionConfig, SynthesizerModeOptions
from emperor.attention._ops.processing import MaskedAttentionProcessor

if TYPE_CHECKING:
    from emperor.attention._ops.reshaping import ReshaperBase
    from emperor.attention._runtime import MultiHeadAttentionInputs
    from emperor.attention._variants.synthesizer.projection import SynthesizerProjector


class SynthesizerProcessor(MaskedAttentionProcessor):
    table: Tensor

    def __init__(
        self,
        cfg: SynthesizerAttentionConfig,
        projector: "SynthesizerProjector",
        reshaper: "ReshaperBase",
    ) -> None:
        super().__init__(cfg, projector, reshaper)
        self.return_attention_weights_flag = bool(cfg.return_attention_weights_flag)
        self.average_attention_weights_flag = bool(cfg.average_attention_weights_flag)
        self.mode = cfg.mode or SynthesizerModeOptions.LEARNED
        self.offset = cfg.query_offset or 0
        self.projection_roles = ("value",)
        heads, target, source = (
            self.num_heads,
            self.target_sequence_length,
            cast(int, cfg.source_sequence_length),
        )
        if self.mode is SynthesizerModeOptions.QUERY_CONDITIONED:
            self.projection_roles = ("query", "value")
        elif self.mode is SynthesizerModeOptions.FACTORIZED:
            rank = cfg.rank or min(8, target, source)
            # Unit marginal variance for each reconstructed logit.
            scale = rank**-0.25
            self.target_factor = nn.Parameter(torch.randn(heads, target, rank) * scale)
            self.source_factor = nn.Parameter(torch.randn(heads, source, rank) * scale)
        else:
            table = torch.randn(heads, target, source)
            if self.mode is SynthesizerModeOptions.FROZEN_RANDOM:
                self.register_buffer("table", table)
            else:
                self.table = nn.Parameter(table)

    def _compute_raw_masked_attention_logits(
        self, attention_inputs: "MultiHeadAttentionInputs"
    ) -> Tensor:
        target, batch = attention_inputs.query.shape[:2]
        source = attention_inputs.value.size(1)
        if self.mode is SynthesizerModeOptions.QUERY_CONDITIONED:
            projector = cast("SynthesizerProjector", self.projector)
            query_logits = projector.query_logits(attention_inputs)
            logits = query_logits.reshape(target, batch * self.num_heads, -1).transpose(
                0, 1
            )[..., :source]
        else:
            rows = slice(self.offset, self.offset + target)
            if self.mode is SynthesizerModeOptions.FACTORIZED:
                dtype = (
                    torch.float64
                    if self.target_factor.dtype == torch.float64
                    else torch.float32
                )
                with self._accumulation_context(self.target_factor):
                    table = torch.bmm(
                        self.target_factor[:, rows].to(dtype),
                        self.source_factor[:, :source].to(dtype).transpose(1, 2),
                    )
            else:
                table = self.table[:, rows, :source]
            logits = table.expand(batch, -1, -1, -1).reshape(
                batch * self.num_heads, target, source
            )
        return self._add_attention_mask(logits, attention_inputs.merged_attention_mask)
