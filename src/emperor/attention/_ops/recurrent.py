from abc import abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.attention._ops.recurrent_validation import RecurrentMixerValidator
from emperor.attention._token_mixer import LearnedTokenMixer

if TYPE_CHECKING:
    from emperor.attention._config import RecurrentMixerConfig
    from emperor.attention._runtime import AttentionProjectionState


@dataclass(frozen=True, eq=False)
class MatrixWrites:
    """One call's writes. State axes are [batch, head, key, value]."""

    key: Tensor
    value: Tensor
    log_decay: Tensor

    def scan(
        self,
        query: Tensor,
        state: Tensor,
        chunk_size: int,
        excluded: Tensor | None,
        reset: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        log_decay = self.log_decay
        if excluded is not None:
            log_decay = log_decay.masked_fill(excluded[:, None, :], 0)
        if reset is not None:
            log_decay = log_decay.masked_fill(reset[:, None, :], -torch.inf)

        length = query.size(-2)
        if chunk_size >= length:
            chunk_size = (length + 1) // 2
        reads: list[Tensor] = []
        for start in range(0, length, chunk_size):
            block = slice(start, start + chunk_size)
            keys = self.key[..., block, :]
            queries = query[..., block, :]
            carry, local = self._decay_factors(log_decay[..., block])
            discarded = None
            if reset is not None:
                # Cut gradients across exact zero carries, including those from
                # the final-state loss, before differentiating the exponential.
                discarded = carry == 0
                carry = carry.masked_fill(discarded, 0)
            writes = self._block_writes(block, keys, state, carry, local, discarded)
            inherited = self._read_memory(queries, state, carry, discarded)
            if local is None:
                # Expanding the single read reuses the saved incoming state.
                weight = (queries * keys).sum(-1, keepdim=True)
                reads.append(inherited + weight * writes)
                state = state * carry + keys.mT @ writes
                continue
            reads.append(inherited + ((queries @ keys.mT) * local) @ writes)
            # Only the last row of the time weights is needed to advance the state.
            state = state * carry[..., -1:, :] + (keys.mT * local[..., -1:, :]) @ writes
        return (reads[0] if length == 1 else torch.cat(reads, dim=-2)), state

    @staticmethod
    def _read_memory(
        rows: Tensor, state: Tensor, carry: Tensor, discarded: Tensor | None
    ) -> Tensor:
        # Scale before the contraction to avoid overflow in the forward pass.
        # Mask the result so backward never multiplies a later segment's
        # cotangent by a discarded, potentially huge incoming state.
        reads = (rows * carry) @ state
        if discarded is not None:
            reads.masked_fill_(discarded, 0)
        return reads

    @staticmethod
    def _decay_factors(log_decay: Tensor) -> tuple[Tensor, Tensor | None]:
        if log_decay.size(-1) == 1:
            return log_decay.exp().unsqueeze(-1), None
        # Column zero carries the incoming state. Column j+1 starts *after* write j.
        # Direct lower-triangle accumulation avoids both underflowing ratios
        # and subtracting infinite prefix sums after a reset.
        steps = log_decay.unsqueeze(-1).expand(-1, -1, -1, log_decay.size(-1) + 1)
        weights = steps.tril().cumsum(-2).exp().tril(diagonal=1)
        return weights[..., :1], weights[..., 1:]

    def _block_writes(
        self,
        block: slice,
        keys: Tensor,
        state: Tensor,
        carry: Tensor,
        local: Tensor | None,
        discarded: Tensor | None,
    ) -> Tensor:
        return self.value[..., block, :]


class StreamingMixer(LearnedTokenMixer):
    """Precision and reset semantics shared by caller-owned sequence caches."""

    @staticmethod
    def state_dtype(x: Tensor) -> torch.dtype:
        return torch.float64 if x.dtype == torch.float64 else torch.float32

    @staticmethod
    def _initial_reset_rows(reset: Tensor, excluded: Tensor | None) -> Tensor:
        # A reset before or at the first valid token discards the whole incoming
        # cache. An entirely padded row with no reset retains its previous state.
        if excluded is None:
            return reset[:, :1]
        event = (reset | ~excluded).to(torch.int8)
        return reset.gather(1, event.argmax(-1, keepdim=True))


class RecurrentMixer(StreamingMixer):
    """Causal matrix memory with explicit, differentiable state per invocation."""

    VALIDATOR = RecurrentMixerValidator
    DEFAULT_CHUNK_SIZE: int
    query_model: nn.Module
    key_model: nn.Module
    value_model: nn.Module
    gate_model: nn.Module

    def _build_mixer(self) -> None:
        super()._build_mixer()
        cfg = cast("RecurrentMixerConfig", self.cfg)
        self.num_heads = cast(int, cfg.num_heads)
        self.key_width = (
            cfg.query_key_projection_dim or self.embedding_dim
        ) // self.num_heads
        self.value_width = (
            cfg.value_projection_dim or self.embedding_dim
        ) // self.num_heads
        self.norm_epsilon = cfg.norm_epsilon or 1e-5
        self.chunk_size = min(
            cfg.chunk_size or self.DEFAULT_CHUNK_SIZE, self.DEFAULT_CHUNK_SIZE
        )

    @staticmethod
    def _uses_fp16(tokens: Tensor) -> bool:
        # Determine the projection precision before disabling autocast for the
        # scan. Construction dtype alone misses both .half() and mixed precision.
        device = tokens.device.type
        return tokens.dtype == torch.float16 or (
            tokens.dtype != torch.float64
            and not tokens.is_meta
            and torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) == torch.float16
        )

    def forward_chunk(
        self,
        x: Tensor,
        *,
        state: Tensor | None = None,
        k_padding_mask: Tensor | None = None,
        reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Return output, final [batch, head, key, value] memory and child losses.

        True resets a sample before the marked token, even on a padded step.
        Padding alone preserves memory. Both masks are batch-first or unbatched.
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
        result, _, loss = self._run_chunk(tokens, excluded, None, None)
        return result, loss

    def _heads(self, projection: Tensor, dtype: torch.dtype) -> Tensor:
        return (
            projection.reshape(*projection.shape[:2], self.num_heads, -1)
            .transpose(1, 2)
            .to(dtype)
        )

    def _run_chunk(
        self,
        tokens: Tensor,
        excluded: Tensor | None,
        state: Tensor | None,
        reset: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        projections = self._projection_state(excluded)
        dtype = self.state_dtype(tokens)
        query = self._heads(self._project(tokens, self.query_model, projections), dtype)
        key = self._heads(self._project(tokens, self.key_model, projections), dtype)
        value = self._heads(self._project(tokens, self.value_model, projections), dtype)
        gate = self._project(tokens, self.gate_model, projections)
        if state is None:
            state = query.new_zeros(
                tokens.size(0), self.num_heads, self.key_width, self.value_width
            )
        elif reset is not None:
            discard = self._initial_reset_rows(reset, excluded)
            state = state.masked_fill(discard[..., None, None], 0)
        if excluded is not None:
            padding = excluded[:, None, :, None]
            query = query.masked_fill(padding, 0)
            key = key.masked_fill(padding, 0)
            value = value.masked_fill(padding, 0)
        writes = self._project_writes(tokens, projections, key, value)
        # At a zero read the RMS gain is 1/sqrt(epsilon). Bound this factor
        # by 128 when gradients return through half-precision projections.
        epsilon = self.norm_epsilon
        if self._uses_fp16(tokens):
            epsilon = max(epsilon, torch.finfo(torch.float16).tiny)
        with (
            nullcontext()
            if tokens.is_meta
            else torch.autocast(device_type=tokens.device.type, enabled=False)
        ):
            reads, final = writes.scan(
                query * self.key_width**-0.5, state, self.chunk_size, excluded, reset
            )
            normalized = F.rms_norm(reads, (self.value_width,), eps=epsilon)
            gated = normalized.transpose(1, 2).flatten(2) * F.silu(gate.to(dtype))
        result = self._project(gated.to(tokens.dtype), self.output_model, projections)
        return result, final, projections.auxiliary_loss

    @abstractmethod
    def _project_writes(
        self,
        tokens: Tensor,
        projections: "AttentionProjectionState",
        key: Tensor,
        value: Tensor,
    ) -> MatrixWrites:
        """Attach the variant's decays and any prediction correction to the writes."""
