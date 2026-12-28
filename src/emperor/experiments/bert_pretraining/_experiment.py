from collections.abc import Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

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
from emperor.layers import LayerState

from ._embedding import BertTextTokenEmbedding
from ._metrics import BertPretrainingMetricsLogger
from ._records import BertPretrainingBatch, BertPretrainingStepOutput
from ._validation import BertPretrainingExperimentValidator

if TYPE_CHECKING:
    from emperor.config import ConfigBase, ModelConfig
    from emperor.datasets.text.bert_pretraining import BertMaskedWordBatch
    from emperor.embedding.contextual import ByteContextualEmbeddingConfig
    from emperor.embedding.hierarchical import HierarchicalByteEmbeddingConfig
    from emperor.supervision import SupervisionPlan

    class _TextEmbeddingOptions(Protocol):
        hierarchical_embedding_config: HierarchicalByteEmbeddingConfig | None
        contextual_embedding_config: ByteContextualEmbeddingConfig | None

    class _MaskedHeadOptions(Protocol):
        decoder_weight_tying_flag: bool

    class _BoundaryOptions(Protocol):
        embedding_options: _TextEmbeddingOptions
        mlm_head_options: _MaskedHeadOptions

    class _ExperimentOptions(Protocol):
        boundary_config: _BoundaryOptions
        positional_embedding_config: ConfigBase


class BertPretrainingExperiment(ClusterExperiment):
    VALIDATOR = BertPretrainingExperimentValidator
    __training_targets: ClassVar[ContextVar[tuple[object, Tensor, Tensor] | None]] = (
        ContextVar("bert_training_targets", default=None)
    )

    def __init__(self, cfg: "ModelConfig"):
        super().__init__(cfg)
        self.cfg = cfg
        self.VALIDATOR.validate_config(cfg, "BERT-pretraining")
        self.learning_rate = cast(float, cfg.learning_rate)
        self.vocab_size = cast(int, cfg.output_dim)
        self.mlm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        self.nsp_loss_fn = nn.CrossEntropyLoss()
        self.metrics = BertPretrainingMetricsLogger()
        self._auxiliary_loss = AuxiliaryLoss("BERT-pretraining")
        self.supervision: SupervisionPlan | None = None

    def _build_token_embedding(self) -> nn.Module:
        embedding_config = self.__resolve_text_embedding_config()
        if embedding_config is None:
            return nn.Embedding(self.cfg.input_dim, self.cfg.hidden_dim)
        boundary_config = cast(
            "_ExperimentOptions", self.cfg.experiment_config
        ).boundary_config
        self.VALIDATOR.validate_untied_text_decoder(
            boundary_config.mlm_head_options.decoder_weight_tying_flag
        )
        return BertTextTokenEmbedding(
            embedding_config, self.cfg.input_dim, self.cfg.hidden_dim
        )

    def __resolve_text_embedding_config(
        self,
    ) -> "HierarchicalByteEmbeddingConfig | ByteContextualEmbeddingConfig | None":
        embedding_options = cast(
            "_ExperimentOptions", self.cfg.experiment_config
        ).boundary_config.embedding_options
        hierarchical_config = embedding_options.hierarchical_embedding_config
        contextual_config = embedding_options.contextual_embedding_config
        self.VALIDATOR.validate_embedding_selection(
            hierarchical_config, contextual_config
        )
        if contextual_config is not None:
            return contextual_config
        return hierarchical_config

    def _build_positional_embedding(self) -> nn.Module:
        if self.__uses_contextual_embeddings():
            return nn.Identity()
        return cast(
            "_ExperimentOptions", self.cfg.experiment_config
        ).positional_embedding_config.build()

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
        self.VALIDATOR.validate_vocabulary_binding(token_embedding)
        cast(BertTextTokenEmbedding, token_embedding).token_vocabulary.bind(token_texts)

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
        step_output = self._model_step_outputs(batch, supervise=False)
        self.metrics.log_validation_step(self.log_dict, step_output)
        return step_output.total_loss

    def test_step(self, batch: BertPretrainingBatch, batch_idx: int) -> Tensor:
        step_output = self._model_step_outputs(batch, supervise=False)
        self.metrics.log_test_step(self.log_dict, step_output)
        return step_output.total_loss

    def _model_step(self, batch: BertPretrainingBatch) -> Tensor:
        return self._model_step_outputs(batch).total_loss

    def _model_step_outputs(
        self,
        batch: BertPretrainingBatch,
        *,
        supervise: bool = True,
    ) -> BertPretrainingStepOutput:
        self.VALIDATOR.validate_batch_length(len(batch))
        (
            input_ids,
            mlm_labels,
            attention_mask,
            token_type_ids,
            next_sentence_labels,
        ) = batch
        self.VALIDATOR.validate_batch_tensors(
            input_ids, mlm_labels, attention_mask, token_type_ids, next_sentence_labels
        )
        input_ids = input_ids.to(self.device)
        mlm_labels = mlm_labels.to(self.device)
        attention_mask = attention_mask.to(self.device)
        token_type_ids = token_type_ids.to(self.device)
        next_sentence_labels = next_sentence_labels.to(self.device)

        # A plain forward has no targets. Bind labels only to this model's
        # matching training call, without adding them to the inference API.
        binding = None
        if (
            self.supervision is not None
            and supervise
            and self.training
            and torch.is_grad_enabled()
        ):
            binding = self.__training_targets.set((self, input_ids, mlm_labels))
        try:
            output = self.forward_for_input_tokens(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        finally:
            if binding is not None:
                self.__training_targets.reset(binding)
        mlm_logits, nsp_logits, auxiliary_loss, resolved_auxiliary_loss = (
            self._resolve_model_output(output, mlm_labels, next_sentence_labels)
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

    def _training_labels(self, input_ids: Tensor) -> Tensor | None:
        targets = self.__training_targets.get()
        if targets is None or targets[0] is not self or targets[1] is not input_ids:
            return None
        return targets[2]

    def forward_for_input_tokens(
        self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor | None]:
        return self(
            input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )

    def _prepare_model_inputs(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        token_type_ids: Tensor | None,
        *,
        token_type_vocab_size: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.VALIDATOR.validate_input_ids(input_ids, self.cfg)

        expected_shape = tuple(input_ids.shape)
        if attention_mask is not None:
            self.VALIDATOR.validate_attention_mask(attention_mask, expected_shape)

        if token_type_ids is not None:
            self.VALIDATOR.validate_token_type_ids(
                token_type_ids, expected_shape, token_type_vocab_size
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

    def _resolve_model_output(
        self,
        output: object,
        mlm_labels: Tensor,
        next_sentence_labels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        self.VALIDATOR.validate_output_fields(output)
        mlm_logits, nsp_logits, auxiliary_loss = cast(
            tuple[Tensor, Tensor, Tensor | None], output
        )
        self.VALIDATOR.validate_masked_token_logits(
            mlm_logits, mlm_labels, self.vocab_size
        )
        self.VALIDATOR.validate_next_sentence_logits(nsp_logits, next_sentence_labels)
        resolved_auxiliary_loss = None
        if auxiliary_loss is not None:
            resolved_auxiliary_loss = self._auxiliary_loss.resolve(
                auxiliary_loss,
                reference=mlm_logits,
            )
        return mlm_logits, nsp_logits, auxiliary_loss, resolved_auxiliary_loss

    def configure_optimizers(self):
        return torch.optim.Adam(self._outer_parameters(), lr=self.learning_rate)
