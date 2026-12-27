from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
from torch import Tensor

from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._classification_validation import (
    SequenceClassifierExperimentValidator,
)
from emperor.experiments._optimization import ExperimentModule

from ._metrics import SequenceClassifierMetricsLogger
from ._records import SequenceClassifierBatch, SequenceClassifierStepOutput

if TYPE_CHECKING:
    from emperor.config import ModelConfig


class SequenceClassifierExperiment(ExperimentModule):
    VALIDATOR = SequenceClassifierExperimentValidator

    def __init__(self, cfg: "ModelConfig"):
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate_config(
            cfg,
            "Sequence-classifier",
            minimum_output_dim=2,
        )
        self.learning_rate = cast(float, cfg.learning_rate)
        self.num_classes = cast(int, cfg.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        self.metrics = SequenceClassifierMetricsLogger(self.num_classes)
        self._auxiliary_loss = AuxiliaryLoss("Sequence-classifier")

    def training_step(self, batch: SequenceClassifierBatch, batch_idx: int) -> Tensor:
        output = self._model_step(batch)
        self.metrics.log_training_step(self.log_dict, output)
        return output.total_loss

    def validation_step(self, batch: SequenceClassifierBatch, batch_idx: int) -> Tensor:
        output = self._model_step(batch)
        self.metrics.log_validation_step(self.log_dict, output)
        return output.total_loss

    def test_step(self, batch: SequenceClassifierBatch, batch_idx: int) -> Tensor:
        output = self._model_step(batch)
        self.metrics.log_test_step(self.log_dict, output)
        return output.total_loss

    def _model_step(
        self, batch: SequenceClassifierBatch
    ) -> SequenceClassifierStepOutput:
        tokens, labels = self._unpack_batch(batch)
        tokens = tokens.to(self.device)
        logits, resolved_auxiliary_loss = self._resolve_model_output(
            self(tokens),
            labels,
        )
        task_loss = self.loss_fn(logits, labels)
        loss = task_loss
        if resolved_auxiliary_loss is not None:
            loss = task_loss + resolved_auxiliary_loss
        return SequenceClassifierStepOutput(loss, logits, labels)

    @classmethod
    def _unpack_batch(cls, batch: SequenceClassifierBatch) -> SequenceClassifierBatch:
        cls.VALIDATOR.validate_batch_fields(batch)
        tokens, labels = batch
        cls.VALIDATOR.validate_batch_dimensions(tokens, labels)
        return tokens, labels

    def _resolve_model_output(
        self,
        output: object,
        labels: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        if isinstance(output, tuple):
            pair = cast(tuple[object, ...], output)
            self.VALIDATOR.validate_output_pair(pair)
            logits, auxiliary_loss = pair
        else:
            logits = output
            auxiliary_loss = None
        self.VALIDATOR.validate_logits(logits, labels, self.num_classes)
        logits = cast(Tensor, logits)
        resolved_auxiliary_loss = None
        if auxiliary_loss is not None:
            resolved_auxiliary_loss = self._auxiliary_loss.resolve(
                auxiliary_loss,
                reference=logits,
            )
        return logits, resolved_auxiliary_loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
