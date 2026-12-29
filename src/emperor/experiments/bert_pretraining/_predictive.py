"""Word-parallel readout and objectives. No target is an encoder input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor._validation import DistributedForward
from emperor.embedding.hierarchical.decoder import END_OF_DOCUMENT, END_OF_TOKEN
from emperor.nn import ForwardSchedule

if TYPE_CHECKING:
    from emperor.datasets.text.bert_pretraining import BertPredictiveBatch
    from emperor.transformer import TransformerEncoderLayerState

    from ._predictive_metrics import PredictiveEpoch

    class _Weights(Protocol):
        masked_word_weight: float
        continuation_weight: float
        count_loss_weight: float
        count_cost: float


@dataclass(frozen=True)
class PredictiveWords:
    state: TransformerEncoderLayerState
    original: Tensor
    future: Tensor
    generated_indices: Tensor
    auxiliary: Tensor
    representation: Tensor | None = None

    @property
    def original_indices(self) -> Tensor:
        return self.state.original_indices

    @property
    def conditioning(self) -> Tensor:
        return torch.cat((self.original, self.future), dim=1)

    @torch.no_grad()
    def generate(self, decoder: nn.Module, valid: Tensor, max_bytes: int) -> Tensor:
        """Return parallel byte sequences including terminators and -100 after stopping."""
        conditioning = self.conditioning
        active = valid.clone()
        generated = valid.new_full(
            (*valid.shape, max_bytes + 1), -100, dtype=torch.long
        )
        lengths = torch.zeros_like(valid, dtype=torch.long)
        with ForwardSchedule.freeze():
            for column in range(max_bytes + 1):
                if not active.any():
                    break
                prediction = decoder(
                    conditioning,
                    generated[..., :max_bytes].clamp_min(0),
                    lengths,
                    active,
                )
                offsets = prediction.token_offsets[1:].reshape_as(active)
                symbols = prediction.logits[offsets[active] - 1].argmax(-1)
                generated[..., column][active] = symbols
                active = (
                    active
                    & (generated[..., column] != END_OF_TOKEN)
                    & (generated[..., column] != END_OF_DOCUMENT)
                )
                lengths = lengths + active.long()
        # A document ends at the first forecast EOD, never at a context prediction.
        future = generated[:, self.original.size(1) :]
        ends = (future == END_OF_DOCUMENT).any(-1).long()
        future.masked_fill_(((ends.cumsum(1) - ends) > 0).unsqueeze(-1), -100)
        return generated

    def objective(
        self,
        decoder: nn.Module,
        batch: BertPredictiveBatch,
        weights: _Weights,
        *,
        evaluate: bool,
        epoch: PredictiveEpoch | None = None,
    ) -> dict[str, Tensor]:
        context_length = self.original.size(1)
        conditioning = self.conditioning
        labels = batch.labels
        available = labels[..., 0] != -100
        attempts = self.generated_indices >= 0
        capacity = attempts.size(1)
        selected = torch.cat((batch.context.prediction_mask, attempts), 1)
        targets = labels[:, : conditioning.size(1)]
        selected = selected & available[:, : conditioning.size(1)]
        lengths = (targets >= 0).sum(-1).sub(1).clamp_min(0)
        DistributedForward.check_conditional(decoder)
        decoded = decoder(
            conditioning, targets[..., :-1].clamp_min(0), lengths, selected
        )
        active_labels = targets[selected]
        valid = active_labels != -100
        errors = F.cross_entropy(
            decoded.logits.float(), active_labels[valid], reduction="none"
        )
        per_word = errors.new_zeros(valid.shape).masked_scatter(valid, errors).sum(
            1
        ) / valid.sum(1)
        grid = errors.new_zeros(available.shape)
        grid[:, : conditioning.size(1)].masked_scatter_(selected, per_word)
        masked = batch.context.prediction_mask
        continuation = (
            F.pad(attempts, (0, labels.size(1) - context_length - capacity))
            & available[:, context_length:]
        )
        distances = grid[:, context_length:]
        zero = conditioning.sum() * 0.0
        mlm = grid[:, :context_length].sum() / masked.sum().clamp_min(1) + zero
        future = distances.sum() / continuation.sum().clamp_min(1) + zero
        count = self.__count_objective(distances, continuation, weights.count_cost)
        auxiliary = self.auxiliary + decoded.loss
        loss = (
            weights.masked_word_weight * mlm
            + weights.continuation_weight * future
            + weights.count_loss_weight * count
            + auxiliary
        )
        metrics = {
            "loss": loss,
            "mlm/loss": mlm,
            "continuation/loss": future,
            "expansion/count_loss": count,
            "auxiliary/loss": auxiliary,
            "mlm/oversized_words": loss.new_tensor(batch.oversized_word_count),
        }
        metrics.update(self.__expansion_metrics(attempts, continuation.size(1)))
        if self.representation is not None:
            metrics["representation/loss"] = self.representation
            metrics["loss"] = loss + self.representation
        # EOD is a one-symbol supervised target, never a successful word.
        end = labels[:, context_length:, 0] == END_OF_DOCUMENT
        words = available[:, context_length:] & ~end
        completed = continuation & words
        metrics["continuation/coverage"] = self.__ratio(completed, words)
        metrics["continuation/attempted_words"] = completed.sum().float()
        metrics["continuation/available_words"] = words.sum().float()
        exact = None
        if evaluate:
            generated = self.generate(decoder, selected, targets.size(-1) - 1)
            correct = F.pad(
                (generated == targets).all(-1) & selected,
                (0, labels.size(1) - conditioning.size(1)),
            )
            if epoch is not None:
                epoch.update(
                    losses=grid.detach(),
                    masked=masked,
                    words=words,
                    attempted=continuation,
                    end=end,
                    correct=correct,
                    selected=selected,
                    generated=generated,
                    auxiliary=auxiliary,
                    oversized=batch.oversized_word_count,
                )
                return metrics
            metrics["mlm/exact_word_accuracy"] = self.__ratio(
                correct[:, :context_length], masked
            )
            correct = correct[:, context_length:]
            exact = correct & completed
            metrics["continuation/exact_word_accuracy"] = self.__ratio(exact, completed)
            metrics["continuation/exact_word_recall"] = self.__ratio(exact, words)
            metrics["termination/document_accuracy"] = self.__ratio(
                correct & end, end & continuation
            )
            for name, symbol in (("word", END_OF_TOKEN), ("document", END_OF_DOCUMENT)):
                metrics[f"termination/{name}"] = self.__ratio(
                    (generated == symbol).any(-1), selected
                )
        for d in range(continuation.size(1)):
            prefix = f"continuation/distance_{d + 1}"
            attempted = completed[:, d]
            metrics[prefix + "/coverage"] = self.__ratio(attempted, words[:, d])
            metrics[prefix + "/loss"] = self.__ratio(
                distances[:, d] * attempted, attempted
            )
            if exact is not None:
                metrics[prefix + "/accuracy"] = self.__ratio(exact[:, d], attempted)
        return metrics

    def __expansion_metrics(self, attempts: Tensor, horizon: int) -> dict[str, Tensor]:
        counts = attempts.sum(1)
        lengths = self.state.logical_lengths.float()
        metrics = {
            "expansion/count": counts.float().mean(),
            "expansion/effective_length": lengths.mean(),
            "expansion/stopped": self.state.stopped.float().mean(),
        }
        for k in range(horizon + 1):
            metrics[f"expansion/count_{k}"] = (counts == k).float().mean()
        for status in ("skipped", "exhausted", "expanded", "stop"):
            metrics[f"expansion/{status}_events"] = lengths.new_tensor(
                sum(event[2] == status for event in self.state.expansion_events)
            )
        for index, record in enumerate(self.state.sequence_expansions):
            name = (
                f"expansion/events/{record.owner.name.lower()}_{record.event}_{index}"
            )
            metrics[name + "/added"] = record.selected_counts.float().mean()
            if record.proposed_counts is not None:
                metrics[name + "/proposed"] = record.proposed_counts.float().mean()
            if record.capacity is not None:
                metrics[name + "/capacity"] = record.capacity.float().mean()
        sizes = self.state.compression_lengths
        for column, name in enumerate(("input", "slots", "restored")):
            metrics[f"compression/{name}_length"] = lengths.new_tensor(
                max((row[column] for row in sizes), default=0)
            )
        return metrics

    @staticmethod
    def __ratio(values: Tensor, valid: Tensor) -> Tensor:
        return values.float().sum() / valid.sum().clamp_min(1)

    def __count_objective(
        self, errors: Tensor, attempted: Tensor, cost: float
    ) -> Tensor:
        """Teach the best bounded prefix on forced, uncensored events only."""
        losses: list[Tensor] = []
        quality = (-errors.detach()).exp() * attempted
        for record in self.state.sequence_expansions:
            if (
                not record.explored
                or record.capacity is None
                or record.prior_counts is None
            ):
                continue
            logits = record.count_logits.float()
            distances = torch.arange(
                logits.size(1) + record.minimum - 1, device=logits.device
            )
            positions = record.prior_counts[:, None] + distances
            rewards = quality.gather(1, positions.clamp_max(quality.size(1) - 1)) - cost
            utilities = F.pad(rewards.cumsum(1), (1, 0))[:, record.minimum :]
            counts = torch.arange(logits.size(1), device=logits.device) + record.minimum
            feasible = counts <= record.capacity[:, None]
            active = record.capacity > record.minimum
            targets = utilities.masked_fill(~feasible, -torch.inf).argmax(1)
            # All logits compete. Infeasible predictions are clipped at inference.
            losses.append(F.cross_entropy(logits, targets, reduction="none")[active])
        if not losses:
            return errors.new_zeros(())
        values = torch.cat(losses)
        return values.sum() / max(values.numel(), 1)
