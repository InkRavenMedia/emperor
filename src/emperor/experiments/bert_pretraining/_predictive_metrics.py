"""Fixed-size sufficient statistics for variable-horizon evaluation."""

from typing import Protocol, cast

import torch
from torch import Tensor
from torchmetrics import Metric

from emperor.embedding.hierarchical.decoder import END_OF_DOCUMENT, END_OF_TOKEN


class _TensorStates(Protocol):
    def add_state(self, name: str, default: Tensor, dist_reduce_fx: str) -> None: ...


class PredictiveEpoch(Metric):
    """Sum across batches and ranks before dividing. No per-event collectives."""

    full_state_update = False
    totals: Tensor
    distances: Tensor

    def __init__(self, horizon: int, masked_weight: float, continuation_weight: float):
        super().__init__()
        self.masked_weight = masked_weight
        self.continuation_weight = continuation_weight
        states = cast(_TensorStates, self)
        states.add_state(
            "totals", default=torch.zeros(12, dtype=torch.float64), dist_reduce_fx="sum"
        )
        states.add_state(
            "distances",
            default=torch.zeros(4, horizon, dtype=torch.float64),
            dist_reduce_fx="sum",
        )

    def update(
        self,
        *,
        losses: Tensor,
        masked: Tensor,
        words: Tensor,
        attempted: Tensor,
        end: Tensor,
        correct: Tensor,
        selected: Tensor,
        generated: Tensor,
        auxiliary: Tensor,
        oversized: int,
    ) -> None:
        context = masked.size(1)
        answered = attempted & words
        future = losses[:, context:].double()
        matched = correct[:, context:]
        # Always include every distance. A stopped row has available words
        # and zero attempts. EOD contributes to loss but is not a word.
        self.distances += torch.stack(
            (
                words.sum(0),
                answered.sum(0),
                (matched & answered).sum(0),
                (future * answered).sum(0),
            )
        )
        self.totals += torch.stack(
            (
                losses[:, :context].double().sum(),
                masked.sum(),
                correct[:, :context].sum(),
                (future * end).sum(),
                (attempted & end).sum(),
                (matched & end).sum(),
                (generated == END_OF_TOKEN).any(-1).sum(),
                (generated == END_OF_DOCUMENT).any(-1).sum(),
                selected.sum(),
                auxiliary.detach().double() * masked.size(0),
                masked.new_tensor(masked.size(0), dtype=torch.long),
                masked.new_tensor(oversized, dtype=torch.long),
            )
        )

    def compute(self) -> dict[str, Tensor]:
        (
            masked_loss,
            masked,
            recovered,
            end_loss,
            ends,
            correct_ends,
            word_stops,
            document_stops,
            predictions,
            auxiliary,
            examples,
            oversized,
        ) = self.totals.unbind()
        words, attempted, exact, errors = self.distances.unbind()
        available = words.sum()
        completed = attempted.sum()
        mlm = masked_loss / masked.clamp_min(1)
        continuation = (errors.sum() + end_loss) / (completed + ends).clamp_min(1)
        extra = auxiliary / examples.clamp_min(1)
        metrics = {
            # Routing regularizers depend on batch composition. Report them
            # independently from the corpus-level word objective.
            "loss": self.masked_weight * mlm + self.continuation_weight * continuation,
            "mlm/loss": mlm,
            "mlm/exact_word_accuracy": recovered / masked.clamp_min(1),
            "mlm/oversized_words": oversized,
            "continuation/loss": continuation,
            "continuation/available_words": available,
            "continuation/attempted_words": completed,
            "continuation/coverage": completed / available.clamp_min(1),
            "continuation/exact_word_accuracy": exact.sum() / completed.clamp_min(1),
            "continuation/exact_word_recall": exact.sum() / available.clamp_min(1),
            "termination/document_accuracy": correct_ends / ends.clamp_min(1),
            "termination/word": word_stops / predictions.clamp_min(1),
            "termination/document": document_stops / predictions.clamp_min(1),
            "auxiliary/loss": extra,
        }
        for index in range(words.numel()):
            prefix = f"continuation/distance_{index + 1}"
            metrics[prefix + "/loss"] = errors[index] / attempted[index].clamp_min(1)
            metrics[prefix + "/coverage"] = attempted[index] / words[index].clamp_min(1)
            metrics[prefix + "/accuracy"] = exact[index] / attempted[index].clamp_min(1)
        return metrics
