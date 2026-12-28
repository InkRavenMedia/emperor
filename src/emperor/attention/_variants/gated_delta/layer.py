from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.attention._ops.recurrent import MatrixWrites, RecurrentMixer
from emperor.attention._variants.gated_delta.validation import GatedDeltaNetValidator

if TYPE_CHECKING:
    from emperor.attention._runtime import AttentionProjectionState

    class _LinearAlgebra(Protocol):
        def solve_triangular(
            self, matrix: Tensor, rhs: Tensor, *, upper: bool, unitriangular: bool
        ) -> Tensor: ...

        def vector_norm(
            self, tensor: Tensor, *, ord: float, dim: int, keepdim: bool
        ) -> Tensor: ...


@dataclass(frozen=True, eq=False)
class DeltaWrites(MatrixWrites):
    strength: Tensor

    def _block_writes(
        self,
        block: slice,
        keys: Tensor,
        state: Tensor,
        carry: Tensor,
        local: Tensor | None,
        discarded: Tensor | None,
    ) -> Tensor:
        strength = self.strength[..., block, None]
        prediction = self._read_memory(keys, state, carry, discarded)
        residual = strength * (self.value[..., block, :] - prediction)
        if local is None:
            return residual
        interactions = strength * local * (keys @ keys.mT)
        solver = cast("_LinearAlgebra", torch.linalg)
        return solver.solve_triangular(
            interactions, residual, upper=False, unitriangular=True
        )


class GatedDeltaNet(RecurrentMixer):
    VALIDATOR = GatedDeltaNetValidator
    DEFAULT_CHUNK_SIZE = 64
    decay_model: nn.Module
    write_model: nn.Module

    def _project_writes(
        self,
        tokens: Tensor,
        projections: "AttentionProjectionState",
        key: Tensor,
        value: Tensor,
    ) -> DeltaWrites:
        decay = self._project(tokens, self.decay_model, projections).transpose(1, 2)
        write = self._project(tokens, self.write_model, projections).transpose(1, 2)
        floor = (
            torch.finfo(torch.float16).eps ** 0.5
            if self.projections.uses_fp16(tokens)
            else 1e-6
        )
        linear_algebra = cast("_LinearAlgebra", torch.linalg)
        scale = linear_algebra.vector_norm(
            key.detach(), ord=torch.inf, dim=-1, keepdim=True
        ).clamp_min(1)
        normalized = F.normalize(key / scale, dim=-1, eps=floor)
        return DeltaWrites(
            normalized,
            value,
            F.logsigmoid(decay.to(key.dtype)),
            write.to(key.dtype).sigmoid(),
        )
