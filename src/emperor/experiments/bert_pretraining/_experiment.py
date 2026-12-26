from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.embedding.hierarchical.decoder import (
    OUTPUT_SYMBOLS,
    HierarchicalByteDecoderOutput,
)
from emperor.experiments._auxiliary_loss import AuxiliaryLoss
from emperor.experiments._cluster import ClusterExperiment
from emperor.experiments._config_validation import _ExperimentConfigValidator
from emperor.layers import LayerState

from ._embedding import BertTextTokenEmbedding
from ._metrics import BertPretrainingMetricsLogger
from ._records import BertPretrainingBatch, BertPretrainingStepOutput

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from emperor.datasets.text.bert_pretraining import BertMaskedWordBatch
    from emperor.embedding.contextual import ByteContextualEmbeddingConfig
    from emperor.embedding.hierarchical import HierarchicalByteEmbeddingConfig


_INTEGER_DTYPES = {
    torch.int32,
    torch.int64,
}


class BertPretrainingExperiment(ClusterExperiment):
    VALIDATOR = _ExperimentConfigValidator

    def __init__(self, cfg: "ModelConfig"):
        super().__init__(cfg)
        self.cfg = cfg
        resolved_config = self.VALIDATOR.resolve(cfg, "BERT-pretraining")
        self.learning_rate = resolved_config.learning_rate
        self.vocab_size = resolved_config.output_dim
        self.mlm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        self.nsp_loss_fn = nn.CrossEntropyLoss()
        self.metrics = BertPretrainingMetricsLogger()
        self._auxiliary_loss = AuxiliaryLoss("BERT-pretraining")

    def _build_token_embedding(self) -> nn.Module:
        embedding_config = self.__resolve_text_embedding_config()
        if embedding_config is None:
            return nn.Embedding(self.cfg.input_dim, self.cfg.hidden_dim)
        boundary_config = self.cfg.experiment_config.boundary_config
        if boundary_config.mlm_head_options.decoder_weight_tying_flag:
            raise ValueError(
                "BERT text-based embedding requires MLM decoder weight tying to be disabled."
            )
        return BertTextTokenEmbedding(
            embedding_config, self.cfg.input_dim, self.cfg.hidden_dim
        )

    def __resolve_text_embedding_config(
        self,
    ) -> "HierarchicalByteEmbeddingConfig | ByteContextualEmbeddingConfig | None":
        embedding_options = self.cfg.experiment_config.boundary_config.embedding_options
        hierarchical_config = embedding_options.hierarchical_embedding_config
        contextual_config = embedding_options.contextual_embedding_config
        if hierarchical_config is not None and contextual_config is not None:
            raise ValueError(
                "BERT hierarchical and contextual embeddings are mutually exclusive."
            )
        if contextual_config is not None:
            return contextual_config
        return hierarchical_config

    def _build_positional_embedding(self) -> nn.Module:
        if self.__uses_contextual_embeddings():
            return nn.Identity()
        return self.cfg.experiment_config.positional_embedding_config.build()

    def __uses_contextual_embeddings(self) -> bool:
        token_embedding = getattr(self, "token_embedding", None)
        return (
            isinstance(token_embedding, BertTextTokenEmbedding)
            and token_embedding.uses_contextual_embedding
        )

    def _add_sentence_positions(
        self, token_embeddings: Tensor, input_ids: Tensor
    ) -> Tensor:
        if self.__uses_contextual_embeddings():
            return token_embeddings
        position_embeddings = self.positional_embedding(input_ids)
        return token_embeddings + position_embeddings

    def set_token_vocabulary(self, token_texts: Sequence[str]) -> None:
        token_embedding = getattr(self, "token_embedding", None)
        if not isinstance(token_embedding, BertTextTokenEmbedding):
            raise ValueError(
                "Token vocabulary binding requires text-based BERT embeddings."
            )
        token_embedding.token_vocabulary.bind(token_texts)

    def setup(self, stage: str) -> None:
        token_embedding = getattr(self, "token_embedding", None)
        if isinstance(token_embedding, BertTextTokenEmbedding):
            datamodule = self.trainer.datamodule
            token_embedding.token_vocabulary.bind_datamodule(datamodule)

    def _build_token_embedding_state(
        self, input_ids: Tensor, attention_mask: Tensor
    ) -> LayerState:
        if isinstance(self.token_embedding, BertTextTokenEmbedding):
            return self.token_embedding(input_ids, attention_mask)
        token_embeddings = self.token_embedding(input_ids)
        auxiliary_loss = token_embeddings.new_zeros(())
        return LayerState(hidden=token_embeddings, loss=auxiliary_loss)

    @staticmethod
    def _decode_masked_words(
        decoder: nn.Module, conditioning: Tensor, batch: "BertMaskedWordBatch"
    ) -> HierarchicalByteDecoderOutput:
        # A rank can have no targets even when every input batch has the
        # same shape. Check the decoder before deciding whether to call it.
        DistributedForward.check_conditional(decoder)
        if conditioning.shape[0]:
            return decoder(conditioning, batch.byte_prefix_ids, batch.byte_lengths)
        return HierarchicalByteDecoderOutput(
            conditioning.new_empty((0, OUTPUT_SYMBOLS)),
            batch.byte_lengths.new_zeros(1),
            conditioning.new_zeros(()),
        )

    def _training_loss(self, batch: BertPretrainingBatch, batch_idx: int) -> Tensor:
        step_output = self._model_step_outputs(batch)
        self.metrics.log_training_step(self.log_dict, step_output)
        return step_output.total_loss

    def validation_step(self, batch: BertPretrainingBatch, batch_idx: int) -> Tensor:
        step_output = self._model_step_outputs(batch)
        self.metrics.log_validation_step(self.log_dict, step_output)
        return step_output.total_loss

    def test_step(self, batch: BertPretrainingBatch, batch_idx: int) -> Tensor:
        step_output = self._model_step_outputs(batch)
        self.metrics.log_test_step(self.log_dict, step_output)
        return step_output.total_loss

    def _model_step(self, batch: BertPretrainingBatch) -> Tensor:
        return self._model_step_outputs(batch).total_loss

    def _model_step_outputs(
        self,
        batch: BertPretrainingBatch,
    ) -> BertPretrainingStepOutput:
        (
            input_ids,
            mlm_labels,
            attention_mask,
            token_type_ids,
            next_sentence_labels,
        ) = self._unpack_batch(batch)
        input_ids = input_ids.to(self.device)
        mlm_labels = mlm_labels.to(self.device)
        attention_mask = attention_mask.to(self.device)
        token_type_ids = token_type_ids.to(self.device)
        next_sentence_labels = next_sentence_labels.to(self.device)

        mlm_logits, nsp_logits, auxiliary_loss, resolved_auxiliary_loss = (
            self._validate_model_output(
                self.forward_for_input_tokens(
                    input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ),
                mlm_labels,
                next_sentence_labels,
            )
        )
        masked_count = mlm_labels.ne(self.mlm_loss_fn.ignore_index).sum()
        mlm_loss = self.mlm_loss_fn(
            mlm_logits.transpose(1, 2), mlm_labels
        ) / masked_count.clamp_min(1)
        nsp_loss = self.nsp_loss_fn(nsp_logits, next_sentence_labels)
        task_loss = mlm_loss + nsp_loss
        total_loss = task_loss
        if resolved_auxiliary_loss is not None:
            total_loss = task_loss + resolved_auxiliary_loss
        return BertPretrainingStepOutput(
            total_loss=total_loss,
            mlm_loss=mlm_loss,
            nsp_loss=nsp_loss,
            mlm_logits=mlm_logits,
            mlm_labels=mlm_labels,
            nsp_logits=nsp_logits,
            next_sentence_labels=next_sentence_labels,
            auxiliary_loss=auxiliary_loss,
        )

    def forward_for_input_tokens(
        self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor | None]:
        return self(
            input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )

    def _unpack_batch(self, batch: BertPretrainingBatch) -> BertPretrainingBatch:
        if len(batch) != 5:
            raise ValueError(
                "BertPretrainingExperiment batches must contain "
                "(input_ids, mlm_labels, attention_mask, token_type_ids, "
                "next_sentence_labels)."
            )
        input_ids, mlm_labels, attention_mask, token_type_ids, next_sentence_labels = (
            batch
        )
        token_tensors = (input_ids, mlm_labels, attention_mask, token_type_ids)
        if any(
            not isinstance(value, Tensor) or value.ndim != 2 for value in token_tensors
        ):
            raise ValueError(
                "BERT-pretraining input IDs, MLM labels, attention mask, and "
                "token-type IDs must be rank-2 tensors."
            )
        if any(value.shape != input_ids.shape for value in token_tensors[1:]):
            raise ValueError(
                "BERT-pretraining token inputs and MLM labels must have equal shapes."
            )
        if (
            not isinstance(next_sentence_labels, Tensor)
            or next_sentence_labels.ndim != 1
        ):
            raise ValueError(
                "BERT-pretraining next-sentence labels must be a rank-1 tensor."
            )
        if next_sentence_labels.size(0) != input_ids.size(0):
            raise ValueError(
                "BERT-pretraining next-sentence labels must share the input batch "
                "dimension."
            )
        return batch

    def _prepare_model_inputs(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        token_type_ids: Tensor | None,
        *,
        token_type_vocab_size: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must be a rank-2 tensor.")
        expected_shape = tuple(input_ids.shape)
        if any(dimension < 1 for dimension in expected_shape):
            raise ValueError("input_ids must have non-empty batch and sequence axes.")
        if input_ids.dtype not in _INTEGER_DTYPES:
            raise ValueError("input_ids must use torch.int32 or torch.int64.")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.cfg.input_dim):
            raise ValueError(
                "input_ids values must be in [0, config.input_dim), received "
                f"config.input_dim={self.cfg.input_dim}."
            )

        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor):
                raise ValueError("attention_mask must be a tensor when provided.")
            if tuple(attention_mask.shape) != expected_shape:
                raise ValueError(
                    f"attention_mask must have shape {expected_shape}, received "
                    f"{tuple(attention_mask.shape)}."
                )
            if attention_mask.is_complex():
                raise ValueError("attention_mask must contain boolean or 0/1 values.")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0/1 values.")

        if token_type_ids is not None:
            if not isinstance(token_type_ids, Tensor):
                raise ValueError("token_type_ids must be a tensor when provided.")
            if tuple(token_type_ids.shape) != expected_shape:
                raise ValueError(
                    f"token_type_ids must have shape {expected_shape}, received "
                    f"{tuple(token_type_ids.shape)}."
                )
            if token_type_ids.dtype not in _INTEGER_DTYPES:
                raise ValueError("token_type_ids must use torch.int32 or torch.int64.")
            if torch.any(token_type_ids < 0) or torch.any(
                token_type_ids >= token_type_vocab_size
            ):
                raise ValueError(
                    "token_type_ids values must be in [0, token_type_vocab_size), "
                    f"received token_type_vocab_size={token_type_vocab_size}."
                )

        input_ids = input_ids.to(self.device)
        attention_mask = (
            torch.ones_like(input_ids)
            if attention_mask is None
            else attention_mask.to(self.device)
        )
        token_type_ids = (
            torch.zeros_like(input_ids)
            if token_type_ids is None
            else token_type_ids.to(self.device)
        )
        return input_ids, attention_mask, token_type_ids

    def _validate_model_output(
        self,
        output: object,
        mlm_labels: Tensor,
        next_sentence_labels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        if not isinstance(output, tuple) or len(output) != 3:
            raise ValueError(
                "BERT-pretraining outputs must be a three-item tuple containing "
                "(mlm_logits, nsp_logits, auxiliary_loss)."
            )
        mlm_logits, nsp_logits, auxiliary_loss = output
        if not isinstance(mlm_logits, Tensor) or mlm_logits.ndim != 3:
            raise ValueError(
                "BERT-pretraining MLM logits must be a rank-3 tensor with shape "
                "[batch, sequence, vocabulary]."
            )
        if mlm_logits.shape[:2] != mlm_labels.shape:
            raise ValueError(
                "BERT-pretraining MLM logits and labels must share batch and "
                "sequence dimensions."
            )
        if mlm_logits.size(-1) != self.vocab_size:
            raise ValueError(
                "BERT-pretraining MLM logits vocabulary dimension must equal "
                f"config.output_dim ({self.vocab_size}), received "
                f"{mlm_logits.size(-1)}."
            )
        if not isinstance(nsp_logits, Tensor) or nsp_logits.ndim != 2:
            raise ValueError(
                "BERT-pretraining NSP logits must be a rank-2 tensor with shape "
                "[batch, 2]."
            )
        if nsp_logits.size(0) != next_sentence_labels.size(0):
            raise ValueError(
                "BERT-pretraining NSP logits and labels must share the batch dimension."
            )
        if nsp_logits.size(1) != 2:
            raise ValueError(
                "BERT-pretraining NSP logits must contain exactly 2 classes."
            )
        resolved_auxiliary_loss = None
        if auxiliary_loss is not None:
            resolved_auxiliary_loss = self._auxiliary_loss.resolve(
                auxiliary_loss,
                reference=mlm_logits,
            )
        return mlm_logits, nsp_logits, auxiliary_loss, resolved_auxiliary_loss

    def configure_optimizers(self):
        return torch.optim.Adam(self._outer_parameters(), lr=self.learning_rate)
