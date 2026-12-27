from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from ._validation.retrieval import RetrievalIndexValidator, RetrievalRunValidator
from .reference import ExitIdentity, ExitReference, ReferenceRun


@dataclass(frozen=True)
class RetrievalExitConfig:
    VALIDATOR = RetrievalIndexValidator

    neighbors: int = 12
    confidence_threshold: float = 0.9

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_retrieval_settings(self)

    def index(
        self,
        identity: ExitIdentity,
        ids: tuple[str, ...],
        keys: Tensor,
        logits: Tensor,
        labels: Tensor,
    ) -> RetrievalIndex:
        log_p = identity.labeled(ids, logits, labels)
        self.VALIDATOR.validate_reference_embeddings(keys, ids, self.neighbors)
        confidence, classes = log_p.exp().max(-1)
        usable = (classes == labels[:, None]) & (
            confidence >= self.confidence_threshold
        )
        return RetrievalIndex(
            identity,
            ids,
            self,
            keys.detach().clone(),
            confidence.masked_fill(~usable, 0),
        )


class RetrievalRun(ReferenceRun):
    VALIDATOR = RetrievalRunValidator

    def __init__(self, index: RetrievalIndex, size: int) -> None:
        super().__init__(index.identity, size)
        self.index = index

    @torch.no_grad()
    def select(self, queries: Tensor) -> Tensor:
        self.VALIDATOR.validate_query_embeddings(self, queries)
        keys = self.index.keys.to(queries.device, torch.float64)
        distances = torch.cdist(
            queries.double(), keys, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
        self.VALIDATOR.validate_finite_distances(distances)
        nearest = distances.argsort(dim=1, stable=True)[
            :, : self.index.policy.neighbors
        ]
        selected = distances.gather(1, nearest)
        weights = torch.where(
            selected == 0,
            1.0,
            selected[:, :1] / selected.clamp_min(torch.finfo(selected.dtype).tiny),
        )
        scores = (
            weights.unsqueeze(-1) * self.index.votes.to(queries.device)[nearest]
        ).sum(1)
        return (scores.argmax(1) + 1).masked_fill(~scores.any(1), self.identity.cap)

    def enter(self, owner: nn.Module, hidden: Tensor, cap: int) -> None:
        super().enter(owner, hidden, cap)
        self.planned = self.select(hidden.flatten(1))

    def update(
        self,
        hidden: Tensor,
        active: Tensor,
        padding: Tensor | None,
        readout: Callable[[Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        self.step += 1
        self.depths = self.depths.to(active.device).masked_fill(
            active & (self.planned == self.step), self.step
        )
        return self.depths > 0


@dataclass(frozen=True)
class RetrievalIndex(ExitReference[RetrievalRun]):
    VALIDATOR = RetrievalIndexValidator

    policy: RetrievalExitConfig
    keys: Tensor
    votes: Tensor
    _digest: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.VALIDATOR.validate_index_data(self)

        object.__setattr__(self, "_digest", self._fingerprint())

    def _fingerprint(self) -> bytes:
        digest = hashlib.sha256()
        for value in (self.keys, self.votes):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(
                value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
        return digest.digest()

    def _start(self, size: int) -> RetrievalRun:
        self.VALIDATOR.validate_index_fingerprint(self._fingerprint(), self._digest)
        return RetrievalRun(self, size)
