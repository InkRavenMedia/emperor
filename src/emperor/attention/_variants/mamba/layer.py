import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.attention._ops.recurrent import StreamingMixer
from emperor.attention._variants.mamba.convolution import CausalConvolution
from emperor.attention._variants.mamba.scan import SelectiveScan
from emperor.attention._variants.mamba.validation import MambaMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import MambaMixerConfig


class MambaState(NamedTuple):
    convolution: Tensor
    scan: Tensor


class MambaMixer(StreamingMixer):
    """Mamba-1 selective state-space token mixing with caller-owned caches."""

    VALIDATOR = MambaMixerValidator
    selection_model: nn.Module
    step_model: nn.Module

    def _build_mixer(self) -> None:
        super()._build_mixer()
        cfg = cast("MambaMixerConfig", self.cfg)
        self.hidden_dim = cfg.hidden_dim or 2 * self.embedding_dim
        self.state_dim = cfg.state_dim or 16
        self.kernel_size = cfg.kernel_size or 4
        self.time_rank = cfg.time_rank or (self.embedding_dim + 15) // 16
        self.chunk_size = min(cfg.chunk_size or 32, 32)
        self.convolution = CausalConvolution(self.hidden_dim, self.kernel_size)
        self._initialize_dynamics(cfg.target_dtype)

    def _initialize_dynamics(self, dtype: torch.dtype | None) -> None:
        precision = torch.float64 if dtype == torch.float64 else torch.float32
        # The algorithm's time offset is independent of the configured step child.
        step = (
            torch.empty(self.hidden_dim, dtype=precision)
            .uniform_(math.log(0.001), math.log(0.1))
            .exp()
        )
        self.time_bias = nn.Parameter(step + (-torch.expm1(-step)).log())
        rates = torch.arange(1, self.state_dim + 1, dtype=precision)
        self.transition_log = nn.Parameter(rates.log().repeat(self.hidden_dim, 1))
        self.skip = nn.Parameter(torch.ones(self.hidden_dim, dtype=precision))

    def forward_chunk(
        self,
        x: Tensor,
        *,
        state: tuple[Tensor, Tensor] | None = None,
        k_padding_mask: Tensor | None = None,
        reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, MambaState, Tensor | None]:
        """Return output, (oldest-first convolution history, selective memory), and loss.

        The caches use [batch, hidden, kernel_size-1] and [batch, hidden, state_dim].
        A true reset clears both before its token. Padding alone preserves both.
        """
        self.VALIDATOR.validate_forward_inputs(
            self, x, x, x, k_padding_mask, None, None, None
        )
        tokens, excluded = self._prepare_tokens(x, k_padding_mask)
        self.VALIDATOR.validate_chunk(self, x, tokens, state, reset_mask)
        if reset_mask is not None:
            reset_mask = reset_mask.reshape(tokens.shape[:2])
        result, final, loss = self._run_chunk(tokens, excluded, state, reset_mask)
        return self._restore_output(x, result, excluded), final, loss

    def _mix(
        self, tokens: Tensor, excluded: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        output, _, loss = self._run_chunk(tokens, excluded, None, None)
        return output, loss

    def _run_chunk(
        self,
        tokens: Tensor,
        excluded: Tensor | None,
        state: tuple[Tensor, Tensor] | None,
        reset: Tensor | None,
    ) -> tuple[Tensor, MambaState, Tensor | None]:
        dtype = self.state_dtype(tokens)
        if state is None:
            shape = (tokens.size(0), self.hidden_dim)
            state = MambaState(
                tokens.new_zeros(*shape, self.kernel_size - 1, dtype=dtype),
                tokens.new_zeros(*shape, self.state_dim, dtype=dtype),
            )
        elif reset is not None:
            # Zero both discarded caches before any arithmetic. A zero scan
            # multiplier alone cannot cancel a nonfinite incoming state.
            discard = self._initial_reset_rows(reset, excluded).unsqueeze(-1)
            state = MambaState(
                state[0].masked_fill(discard, 0), state[1].masked_fill(discard, 0)
            )
        projections = self._projection_state(excluded)
        current, gate = self._project(tokens, self.input_model, projections).chunk(
            2, dim=-1
        )
        full_precision = (
            nullcontext()
            if tokens.is_meta
            else torch.autocast(device_type=tokens.device.type, enabled=False)
        )
        with full_precision:
            filtered, history = self.convolution(
                current.to(dtype), state[0], excluded, reset
            )
            signal = F.silu(filtered)
            if excluded is not None:
                signal = signal.masked_fill(excluded.unsqueeze(-1), 0)
        selected = self._project(
            signal.to(tokens.dtype), self.selection_model, projections
        )
        low_rank = selected[..., : self.time_rank]
        drive, readout = selected[..., self.time_rank :].chunk(2, dim=-1)
        logits = self._project(low_rank.to(tokens.dtype), self.step_model, projections)
        with full_precision:
            step = F.softplus(logits.to(dtype) + self.time_bias.to(dtype))
            if excluded is not None:
                step = step.masked_fill(excluded.unsqueeze(-1), 0)
            # Keep zero steps exact identities even for saturated learned rates.
            max_log_rate = math.log(torch.finfo(dtype).max) - 1
            transition = -self.transition_log.to(dtype).clamp_max(max_log_rate).exp()
            scan = SelectiveScan(
                signal, step, transition, drive.to(dtype), readout.to(dtype)
            )
            reads, memory = scan.read(state[1], reset, self.chunk_size)
            gated = (reads + self.skip.to(dtype) * signal) * F.silu(gate.to(dtype))
        output = self._project(gated.to(tokens.dtype), self.output_model, projections)
        return output, MambaState(history, memory), projections.auxiliary_loss
