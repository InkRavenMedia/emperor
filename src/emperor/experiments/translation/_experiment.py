from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
from torch import Tensor
from torchmetrics.text import SacreBLEUScore

from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._cluster import ClusterExperiment

from ._records import TranslationBatch, TranslationStepOutput
from ._validation import TranslationExperimentValidator

if TYPE_CHECKING:
    from emperor.config import ModelConfig


_DEFAULT_PAD_TOKEN_ID = 0
_DEFAULT_LABEL_SMOOTHING = 0.1
_DEFAULT_WARMUP_STEPS = 4_000
_DEFAULT_GENERATION_METRICS_FLAG = True


class TranslationExperiment(ClusterExperiment):
    VALIDATOR = TranslationExperimentValidator

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.cfg = cfg
        self.VALIDATOR.validate_config(cfg, "Translation")
        experiment_config = cfg.experiment_config
        learning_rate = float(cast(float, cfg.learning_rate))
        vocab_size = cast(int, cfg.output_dim)
        model_dim = cfg.hidden_dim
        self.VALIDATOR.validate_positive_integer(model_dim, "hidden_dim")
        pad_token_id = getattr(experiment_config, "pad_token_id", _DEFAULT_PAD_TOKEN_ID)
        self.VALIDATOR.validate_integer(pad_token_id, "pad_token_id")
        label_smoothing = getattr(
            experiment_config, "label_smoothing", _DEFAULT_LABEL_SMOOTHING
        )
        self.VALIDATOR.validate_label_smoothing(label_smoothing)
        label_smoothing = float(label_smoothing)
        warmup_steps = getattr(experiment_config, "warmup_steps", _DEFAULT_WARMUP_STEPS)
        self.VALIDATOR.validate_positive_integer(warmup_steps, "warmup_steps")
        generation_metrics_flag = getattr(
            experiment_config,
            "generation_metrics_flag",
            _DEFAULT_GENERATION_METRICS_FLAG,
        )
        self.VALIDATOR.validate_generation_metrics_flag(generation_metrics_flag)
        self.learning_rate = learning_rate
        self.vocab_size = vocab_size
        self.model_dim = cast(int, model_dim)
        self.pad_token_id = cast(int, pad_token_id)
        self.label_smoothing = label_smoothing
        self.warmup_steps = cast(int, warmup_steps)
        self.generation_metrics_flag = cast(bool, generation_metrics_flag)
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=self.pad_token_id,
            label_smoothing=self.label_smoothing,
        )
        self.nll_fn = nn.CrossEntropyLoss(ignore_index=self.pad_token_id)
        self._validation_predictions: list[str] = []
        self._validation_references: list[str] = []
        self._test_predictions: list[str] = []
        self._test_references: list[str] = []
        self._auxiliary_loss = AuxiliaryLoss("Translation")

    def _training_loss(self, batch: TranslationBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        self._log_step("train", output, prog_bar=True)
        return output.total_loss

    def validation_step(self, batch: TranslationBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        self._log_step("validation", output, prog_bar=True)
        self._collect_generation("validation", batch)
        return output.total_loss

    def test_step(self, batch: TranslationBatch, batch_idx: int) -> Tensor:
        output = self._model_step_outputs(batch)
        self._log_step("test", output, prog_bar=False)
        self._collect_generation("test", batch)
        return output.total_loss

    def on_validation_epoch_start(self) -> None:
        self._validation_predictions.clear()
        self._validation_references.clear()

    def on_validation_epoch_end(self) -> None:
        self._log_corpus_bleu(
            "validation",
            self._validation_predictions,
            self._validation_references,
        )

    def on_test_epoch_start(self) -> None:
        self._test_predictions.clear()
        self._test_references.clear()

    def on_test_epoch_end(self) -> None:
        self._log_corpus_bleu(
            "test",
            self._test_predictions,
            self._test_references,
        )

    def _model_step(self, batch: TranslationBatch) -> Tensor:
        return self._model_step_outputs(batch).total_loss

    def _model_step_outputs(self, batch: TranslationBatch) -> TranslationStepOutput:
        source_ids, target_ids = self._unpack_batch(batch)
        source_ids = source_ids.to(self.device)
        target_ids = target_ids.to(self.device)
        target_input_ids = target_ids[:, :-1]
        labels = target_ids[:, 1:]
        logits, auxiliary_loss = self._resolve_model_output(
            self.forward_for_input_tokens(source_ids, target_input_ids),
            labels,
        )
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_labels = labels.reshape(-1)
        smoothed_loss = self.loss_fn(flat_logits, flat_labels)
        nll = self.nll_fn(flat_logits, flat_labels)
        total_loss = smoothed_loss + auxiliary_loss
        return TranslationStepOutput(
            total_loss=total_loss,
            nll=nll,
            logits=logits,
            labels=labels,
            auxiliary_loss=auxiliary_loss,
        )

    def forward_for_input_tokens(
        self, source_ids: Tensor, target_input_ids: Tensor
    ) -> tuple[Tensor, Tensor | None]:
        return self(source_ids, target_input_ids)

    def _unpack_batch(self, batch: TranslationBatch) -> TranslationBatch:
        self.VALIDATOR.validate_batch_fields(batch)
        source_ids, target_ids = batch
        self.VALIDATOR.validate_batch_dimensions(source_ids, target_ids)
        return source_ids, target_ids

    def _resolve_model_output(
        self,
        output: object,
        labels: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_output_pair(output)
        logits, auxiliary_loss = cast(tuple[Tensor, object], output)
        self.VALIDATOR.validate_logits(logits, labels, self.vocab_size)
        resolved_auxiliary_loss = self._auxiliary_loss.resolve(
            auxiliary_loss,
            reference=logits,
        )
        return logits, resolved_auxiliary_loss

    def _log_step(
        self,
        stage: str,
        output: TranslationStepOutput,
        *,
        prog_bar: bool,
    ) -> None:
        self.log_dict(
            output.metrics(stage, self.pad_token_id),
            prog_bar=prog_bar,
            on_step=stage == "train",
            on_epoch=True,
            batch_size=output.labels.size(0),
        )

    def _collect_generation(
        self,
        stage: str,
        batch: TranslationBatch,
    ) -> None:
        if not self.generation_metrics_flag:
            return
        datamodule = self._translation_datamodule()
        if datamodule is None or not hasattr(datamodule, "decode_batch"):
            return
        source_ids, target_ids = batch
        generated_ids = self.generate(
            source_ids.to(self.device),
            max_length=target_ids.size(1),
        )
        predictions = datamodule.decode_batch(generated_ids.detach().cpu())
        references = datamodule.decode_batch(target_ids.detach().cpu())
        if stage == "validation":
            self._validation_predictions.extend(predictions)
            self._validation_references.extend(references)
        else:
            self._test_predictions.extend(predictions)
            self._test_references.extend(references)

    def _translation_datamodule(self):
        trainer = getattr(self, "_trainer", None)
        return getattr(trainer, "datamodule", None) if trainer is not None else None

    def _log_corpus_bleu(
        self,
        stage: str,
        predictions: list[str],
        references: list[str],
    ) -> None:
        if not self.generation_metrics_flag or not predictions:
            return
        metric = SacreBLEUScore(tokenize="13a").to(self.device)
        bleu = metric(predictions, [[reference] for reference in references])
        self.log(f"{stage}/bleu", bleu, prog_bar=True, on_epoch=True)

    def _inverse_square_root_schedule(self, step: int) -> float:
        safe_step = max(1, step + 1)
        return self.model_dim**-0.5 * min(
            safe_step**-0.5,
            safe_step * self.warmup_steps**-1.5,
        )

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self._outer_parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.98),
            eps=1e-9,
        )

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=self._inverse_square_root_schedule,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
