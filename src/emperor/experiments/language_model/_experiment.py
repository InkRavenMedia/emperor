from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
from torch import Tensor

from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._optimization import ExperimentModule
from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch

from ._config import HierarchicalObjectiveConfig
from ._metrics import LanguageModelMetricsLogger
from ._records import (
    HierarchicalLanguageModelStepOutput,
    LanguageModelBatch,
    LanguageModelStepOutput,
)
from ._validation import LanguageModelExperimentValidator

if TYPE_CHECKING:
    from emperor.config import ModelConfig


class LanguageModelExperiment(ExperimentModule):
    VALIDATOR = LanguageModelExperimentValidator

    def __init__(self, cfg: "ModelConfig") -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate_config(cfg, "Language-model")
        self.learning_rate = cast(float, cfg.learning_rate)
        self.vocab_size = cast(int, cfg.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        self.metrics = LanguageModelMetricsLogger()
        self._auxiliary_loss = AuxiliaryLoss("Language-model")
        objective = getattr(
            cfg.experiment_config, "hierarchical_objective_config", None
        )
        self.hierarchical_handler = (objective or HierarchicalObjectiveConfig()).build()

    @property
    def auxiliary_loss(self) -> AuxiliaryLoss:
        return self._auxiliary_loss

    def training_step(self, batch: LanguageModelBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        if isinstance(output, HierarchicalLanguageModelStepOutput):
            self.hierarchical_handler.log(self.log_dict, "train", output)
        else:
            self.metrics.log_training_step(self.log_dict, output)
        return output.total_loss

    def validation_step(self, batch: LanguageModelBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        if isinstance(output, HierarchicalLanguageModelStepOutput):
            self.hierarchical_handler.log(self.log_dict, "validation", output)
        else:
            self.metrics.log_validation_step(self.log_dict, output)
        return output.total_loss

    def test_step(self, batch: LanguageModelBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        if isinstance(output, HierarchicalLanguageModelStepOutput):
            self.hierarchical_handler.log(self.log_dict, "test", output)
        else:
            self.metrics.log_test_step(self.log_dict, output)
        return output.total_loss

    def _model_step(self, batch: LanguageModelBatch) -> Tensor:
        return self._model_step_outputs(batch).total_loss

    def _model_step_outputs(
        self,
        batch: LanguageModelBatch,
    ) -> LanguageModelStepOutput:
        if isinstance(batch, HierarchicalLanguageModelBatch):
            return self.hierarchical_handler.step(self, batch)
        tokens, targets = self._unpack_batch(batch)
        tokens = tokens.to(self.device)
        targets = targets.to(self.device)
        output = self.forward_for_input_tokens(tokens)
        if isinstance(output, tuple):
            self.VALIDATOR.validate_output_pair(output)
            logits, auxiliary_loss = output
        else:
            logits = output
            auxiliary_loss = None
        self.VALIDATOR.validate_logits(logits, targets, self.vocab_size)
        auxiliary_loss = self._auxiliary_loss.resolve(
            auxiliary_loss,
            reference=logits,
        )
        cross_entropy = self.loss_fn(logits.transpose(1, 2), targets)
        return LanguageModelStepOutput(
            total_loss=cross_entropy + auxiliary_loss,
            cross_entropy=cross_entropy,
            logits=logits,
            labels=targets,
            auxiliary_loss=auxiliary_loss,
        )

    def forward_for_input_tokens(
        self, tokens: Tensor
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        return self(tokens)

    @classmethod
    def _unpack_batch(cls, batch: LanguageModelBatch) -> LanguageModelBatch:
        cls.VALIDATOR.validate_batch_fields(batch)
        tokens, targets = batch
        cls.VALIDATOR.validate_batch_dimensions(tokens, targets)
        return tokens, targets

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
