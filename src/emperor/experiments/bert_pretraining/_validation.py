from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.embedding.contextual import ByteContextualEmbeddingConfig
from emperor.embedding.hierarchical import HierarchicalByteEmbeddingConfig
from emperor.experiments._validation import ClusterExperimentValidator

if TYPE_CHECKING:
    from emperor.config import ModelConfig

_INTEGER_DTYPES = (torch.int32, torch.int64)


class BertPretrainingExperimentValidator(ClusterExperimentValidator):
    @staticmethod
    def validate_untied_text_decoder(weight_tying: bool) -> None:
        if weight_tying:
            raise ValueError(
                "BERT text-based embedding requires MLM decoder weight tying to be disabled."
            )

    @staticmethod
    def validate_embedding_selection(
        hierarchical_config: object, contextual_config: object
    ) -> None:
        if hierarchical_config is not None and contextual_config is not None:
            raise ValueError(
                "BERT hierarchical and contextual embeddings are mutually exclusive."
            )

    @staticmethod
    def validate_vocabulary_binding(token_embedding: object) -> None:
        from ._embedding import BertTextTokenEmbedding

        if not isinstance(token_embedding, BertTextTokenEmbedding):
            raise ValueError(
                "Token vocabulary binding requires text-based BERT embeddings."
            )

    @staticmethod
    def validate_batch_length(length: int) -> None:
        if length != 5:
            raise ValueError(
                "BertPretrainingExperiment batches must contain "
                "(input_ids, mlm_labels, attention_mask, token_type_ids, "
                "next_sentence_labels)."
            )

    @staticmethod
    def validate_batch_tensors(
        input_ids: object,
        mlm_labels: object,
        attention_mask: object,
        token_type_ids: object,
        next_sentence_labels: object,
    ) -> None:
        token_tensors = (input_ids, mlm_labels, attention_mask, token_type_ids)
        if any(
            not isinstance(value, Tensor) or value.ndim != 2 for value in token_tensors
        ):
            raise ValueError(
                "BERT-pretraining input IDs, MLM labels, attention mask, and "
                "token-type IDs must be rank-2 tensors."
            )
        input_ids = cast(Tensor, input_ids)
        if any(
            cast(Tensor, value).shape != input_ids.shape for value in token_tensors[1:]
        ):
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

    @staticmethod
    def validate_input_ids(input_ids: object, config: ModelConfig) -> None:
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
            raise ValueError("input_ids must be a rank-2 tensor.")
        if any(dimension < 1 for dimension in input_ids.shape):
            raise ValueError("input_ids must have non-empty batch and sequence axes.")
        if input_ids.dtype not in _INTEGER_DTYPES:
            raise ValueError("input_ids must use torch.int32 or torch.int64.")
        if torch.any(input_ids < 0) or torch.any(
            input_ids >= cast(int, config.input_dim)
        ):
            raise ValueError(
                "input_ids values must be in [0, config.input_dim), received "
                f"config.input_dim={config.input_dim}."
            )

    @staticmethod
    def validate_attention_mask(
        attention_mask: object, expected_shape: tuple[int, ...]
    ) -> None:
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

    @staticmethod
    def validate_token_type_ids(
        token_type_ids: object,
        expected_shape: tuple[int, ...],
        token_type_vocab_size: int,
    ) -> None:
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

    @staticmethod
    def validate_output_fields(output: object) -> None:
        if not isinstance(output, tuple) or len(cast(tuple[object, ...], output)) != 3:
            raise ValueError(
                "BERT-pretraining outputs must be a three-item tuple containing "
                "(mlm_logits, nsp_logits, auxiliary_loss)."
            )

    @staticmethod
    def validate_masked_token_logits(
        mlm_logits: object, mlm_labels: Tensor, vocab_size: int
    ) -> None:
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
        if mlm_logits.size(-1) != vocab_size:
            raise ValueError(
                "BERT-pretraining MLM logits vocabulary dimension must equal "
                f"config.output_dim ({vocab_size}), received "
                f"{mlm_logits.size(-1)}."
            )

    @staticmethod
    def validate_next_sentence_logits(
        nsp_logits: object, next_sentence_labels: Tensor
    ) -> None:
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


class BertTextEmbeddingValidator:
    @staticmethod
    def validate_embedding_config(config: object) -> None:
        if not isinstance(
            config, (HierarchicalByteEmbeddingConfig, ByteContextualEmbeddingConfig)
        ):
            raise TypeError(
                "BERT text embeddings require HierarchicalByteEmbeddingConfig or ByteContextualEmbeddingConfig."
            )

    @staticmethod
    def validate_output_dimension(
        output_dimension: int | None, hidden_dim: int
    ) -> None:
        if output_dimension != hidden_dim:
            raise ValueError(
                "BERT text embedding output dimension must equal hidden_dim."
            )


class BertPretrainingMetricsValidator:
    @staticmethod
    def validate_legacy_output_count(count: int) -> None:
        if count not in (6, 7):
            raise TypeError(
                "BertPretrainingMetricsLogger expected a "
                "BertPretrainingStepOutput or the legacy positional metrics."
            )
