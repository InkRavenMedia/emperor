from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

import torch
from torch import Tensor

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState


@dataclass(kw_only=True)
class LatentProgramLayerState(LayerState):
    """One or more held-out query inputs per task and a separate support set."""

    support_inputs: Tensor
    support_outputs: Tensor
    support_mask: Tensor | None = None
    task_code: Tensor | None = None
    support_score: Tensor | None = None
    best_iteration: Tensor | None = None

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, LatentProgramLayerState):
            self.task_code = context.task_code
            self.support_score = context.support_score
            self.best_iteration = context.best_iteration


@dataclass(frozen=True)
class SupportPairs:
    """Only valid demonstrations, with the corresponding task row for each pair."""

    tasks: Tensor
    inputs: Tensor
    outputs: Tensor

    def ordinary(self) -> Self:
        # A local derivative cannot save inference tensors for backward.
        return replace(
            self,
            tasks=self.tasks.clone() if self.tasks.is_inference() else self.tasks,
            inputs=self.inputs.clone() if self.inputs.is_inference() else self.inputs,
            outputs=self.outputs.clone()
            if self.outputs.is_inference()
            else self.outputs,
        )

    def sum_by_task(self, rows: Tensor, count: int) -> Tensor:
        totals = rows.new_zeros((count, *rows.shape[1:]))
        return totals.index_add(0, self.tasks, rows)


@dataclass(frozen=True)
class ProgramCandidate:
    code: Tensor
    score: Tensor
    iteration: Tensor

    @classmethod
    def select(
        cls, prior: ProgramCandidate | None, code: Tensor, score: Tensor, index: int
    ) -> ProgramCandidate:
        score = score.detach()
        number = torch.full_like(score, index, dtype=torch.long)
        if prior is None:
            return cls(code, score, number)
        improved = score > prior.score
        return cls(
            torch.where(improved.unsqueeze(1), code, prior.code),
            torch.where(improved, score, prior.score),
            torch.where(improved, number, prior.iteration),
        )


@dataclass(frozen=True, kw_only=True)
class LatentProgramState(StandardRecurrentState):
    pairs: SupportPairs
    code: Tensor
    incumbent: ProgramCandidate | None

    def detach(self) -> Self:
        best = self.incumbent
        return replace(
            super().detach(),
            code=self.code.detach(),
            incumbent=replace(best, code=best.code.detach())
            if best is not None
            else None,
        )
