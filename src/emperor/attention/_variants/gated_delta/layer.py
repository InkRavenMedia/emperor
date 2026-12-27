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
    ) -> Tensor:
        strength = self.strength[..., block, None]
        # Expand the decayed prediction into its incoming and earlier-write parts.
        # Each row's innovation depends only on preceding innovations.
        residual = strength * (self.value[..., block, :] - carry * (keys @ state))
        if local is None:
            return residual
        interactions = strength * local * (keys @ keys.mT)
        solver = cast("_LinearAlgebra", torch.linalg)
        return solver.solve_triangular(
            interactions, residual, upper=False, unitriangular=True
        )


class GatedDeltaNet(RecurrentMixer):
    """Decay, write a fraction of the prediction error, then read the updated memory."""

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
        normalized = F.normalize(key, dim=-1, eps=1e-6)
        return DeltaWrites(
            normalized,
            value,
            F.logsigmoid(decay.to(key.dtype)),
            write.to(key.dtype).sigmoid(),
        )
