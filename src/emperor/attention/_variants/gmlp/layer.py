from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._config import GMLPMixerConfig
from emperor.attention._token_mixer import LearnedTokenMixer
from emperor.attention._variants.gmlp.validation import GMLPMixerValidator


class GateLayerNorm(nn.LayerNorm):
    """Keep the saved inverse deviation representable after a module cast."""

    def forward(self, input: Tensor) -> Tensor:
        if input.dtype not in (torch.float16, torch.bfloat16):
            return super().forward(input)
        return F.layer_norm(
            input.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(input.dtype)


class GMLPMixer(LearnedTokenMixer):
    """Multiply tokenwise content by a spatial gate shared across channels."""

    VALIDATOR = GMLPMixerValidator

    def _build_mixer(self) -> None:
        super()._build_mixer()
        cfg = cast(GMLPMixerConfig, self.cfg)
        hidden_dim = self.embedding_dim if cfg.hidden_dim is None else cfg.hidden_dim
        epsilon = 1e-5 if cfg.norm_epsilon is None else cfg.norm_epsilon
        scale = 1e-6 if cfg.gate_init_std is None else cfg.gate_init_std
        self.gate_norm = GateLayerNorm(hidden_dim, eps=epsilon)
        self.gate_weight = nn.Parameter(
            torch.empty(self.sequence_length, self.sequence_length)
        )
        self.gate_bias = nn.Parameter(torch.ones(self.sequence_length))
        nn.init.normal_(self.gate_weight, std=scale)

    def _mix(
        self, tokens: Tensor, excluded: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        state = self._projection_state(excluded)
        expanded = self._project(tokens, self.input_model, state)
        content, gate = F.gelu(expanded).chunk(2, dim=-1)
        gated = content * self.__spatial_gate(gate, excluded)
        output = self._project(gated, self.output_model, state)
        return output, state.auxiliary_loss

    def __spatial_gate(self, gate: Tensor, excluded: Tensor | None) -> Tensor:
        length = gate.size(1)
        normalized = self.gate_norm(gate)
        if excluded is not None:
            # Even a zero token can acquire a nonzero projection or normalization bias.
            normalized = normalized.masked_fill(excluded.unsqueeze(-1), 0)

        weight = self.gate_weight[:length, :length]
        if self.causal_attention_mask_flag:
            weight = weight.tril()
        rows = normalized.transpose(1, 2)
        mixed = F.linear(rows, weight, self.gate_bias[:length])
        return mixed.transpose(1, 2)
