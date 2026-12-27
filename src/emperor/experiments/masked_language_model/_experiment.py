from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
from torch import Tensor

from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._optimization import ExperimentModule

from ._metrics import MaskedLanguageModelMetricsLogger
from ._records import MaskedLanguageModelBatch, MaskedLanguageModelStepOutput
from ._validation import MaskedLanguageModelExperimentValidator

if TYPE_CHECKING:
    from emperor.config import ModelConfig


class MaskedLanguageModelExperiment(ExperimentModule):
    VALIDATOR = MaskedLanguageModelExperimentValidator

    def __init__(self, cfg: "ModelConfig"):
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate_config(cfg, "Masked-language-model")
        self.learning_rate = cast(float, cfg.learning_rate)
        self.vocab_size = cast(int, cfg.output_dim)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        self.metrics = MaskedLanguageModelMetricsLogger()
        self._auxiliary_loss = AuxiliaryLoss("Masked-language-model")

    def training_step(self, batch: MaskedLanguageModelBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        self.metrics.log_training_step(self.log_dict, output)
        return output.total_loss

    def validation_step(
        self, batch: MaskedLanguageModelBatch, batch_idx: int
    ) -> Tensor:
        output = self._model_step_outputs(batch)
        self.metrics.log_validation_step(self.log_dict, output)
        return output.total_loss

    def test_step(self, batch: MaskedLanguageModelBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        self.metrics.log_test_step(self.log_dict, output)
        return output.total_loss

    def _model_step(self, batch: MaskedLanguageModelBatch) -> Tensor:
        return self._model_step_outputs(batch).total_loss

    def _model_step_outputs(
        self, batch: MaskedLanguageModelBatch
    ) -> MaskedLanguageModelStepOutput:
        input_ids, labels, attention_mask, token_type_ids = self._unpack_batch(batch)
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)

        forward_kwargs = {}
        if attention_mask is not None:
            forward_kwargs["attention_mask"] = attention_mask.to(self.device)
        if token_type_ids is not None:
            forward_kwargs["token_type_ids"] = token_type_ids.to(self.device)

        logits, auxiliary_loss, resolved_auxiliary_loss = self._resolve_model_output(
            self(input_ids, **forward_kwargs),
            labels,
        )

        masked_count = labels.ne(self.loss_fn.ignore_index).sum()
        task_loss = self.loss_fn(
            logits.transpose(1, 2), labels
        ) / masked_count.clamp_min(1)
        loss = task_loss
        if resolved_auxiliary_loss is not None:
            loss = task_loss + resolved_auxiliary_loss
        return MaskedLanguageModelStepOutput(
            total_loss=loss,
            cross_entropy=task_loss,
            logits=logits,
            labels=labels,
            auxiliary_loss=auxiliary_loss,
        )

    def _unpack_batch(
        self, batch: MaskedLanguageModelBatch
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        self.VALIDATOR.validate_batch_width(len(batch))
        if len(batch) == 2:
            input_ids, labels = batch
            unpacked_batch = input_ids, labels, None, None
        elif len(batch) == 3:
            input_ids, labels, attention_mask = batch
            unpacked_batch = input_ids, labels, attention_mask, None
        else:
            input_ids, labels, attention_mask, token_type_ids = batch
            unpacked_batch = input_ids, labels, attention_mask, token_type_ids
        self.VALIDATOR.validate_batch_geometry(*unpacked_batch)
        return unpacked_batch

    def _resolve_model_output(
        self,
        output: object,
        labels: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if isinstance(output, tuple):
            self.VALIDATOR.validate_output_pair(cast(tuple[object, ...], output))
            logits, auxiliary_loss = cast(tuple[Tensor, Tensor | None], output)
        else:
            logits = output
            auxiliary_loss = None
        self.VALIDATOR.validate_logits(logits, labels, self.vocab_size)
        logits = cast(Tensor, logits)
        resolved_auxiliary_loss = None
        if auxiliary_loss is not None:
            resolved_auxiliary_loss = self._auxiliary_loss.resolve(
                auxiliary_loss,
                reference=logits,
            )
        return logits, auxiliary_loss, resolved_auxiliary_loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
