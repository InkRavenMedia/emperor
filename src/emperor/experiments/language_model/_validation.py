from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.embedding.hierarchical import END_OF_DOCUMENT, END_OF_TOKEN, OUTPUT_SYMBOLS
from emperor.embedding.hierarchical.decoder import HierarchicalByteDecoderOutput
from emperor.experiments._config_validation import ExperimentConfigValidator

if TYPE_CHECKING:
    from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch

    from ._config import HierarchicalObjectiveConfig


class LanguageModelExperimentValidator(ExperimentConfigValidator):
    @staticmethod
    def validate_batch_fields(batch: tuple[Tensor, Tensor]) -> None:
        if len(batch) != 2:
            raise ValueError(
                "LanguageModelExperiment batches must contain (input_ids, labels)."
            )

    @staticmethod
    def validate_batch_dimensions(tokens: object, targets: object) -> None:
        if (
            not isinstance(tokens, Tensor)
            or not isinstance(targets, Tensor)
            or tokens.ndim != 2
            or targets.ndim != 2
        ):
            raise ValueError(
                "Language-model input IDs and labels must be rank-2 tensors."
            )
        if tokens.shape != targets.shape:
            raise ValueError(
                "Language-model input IDs and labels must have equal shapes, "
                f"received {tuple(tokens.shape)} and {tuple(targets.shape)}."
            )

    @staticmethod
    def validate_output_pair(output: tuple[object, ...]) -> None:
        if len(output) != 2:
            raise ValueError(
                "Language-model tuple outputs must contain (logits, auxiliary_loss)."
            )

    @staticmethod
    def validate_logits(logits: object, targets: Tensor, vocab_size: int) -> None:
        if not isinstance(logits, Tensor) or logits.ndim != 3:
            raise ValueError(
                "Language-model logits must be a rank-3 tensor with shape "
                "[batch, sequence, vocabulary]."
            )
        if logits.shape[:2] != targets.shape:
            raise ValueError(
                "Language-model logits and labels must share batch and sequence "
                f"dimensions, received {tuple(logits.shape)} and "
                f"{tuple(targets.shape)}."
            )
        if logits.size(-1) != vocab_size:
            raise ValueError(
                "Language-model logits vocabulary dimension must equal "
                f"config.output_dim ({vocab_size}), received "
                f"{logits.size(-1)}."
            )


class HierarchicalObjectiveValidator:
    @staticmethod
    def validate_objective(cfg: HierarchicalObjectiveConfig) -> None:
        if cfg.reduction not in ("sum", "mean"):
            raise ValueError("hierarchical objective reduction must be sum or mean")
        if not math.isfinite(cfg.auxiliary_weight) or cfg.auxiliary_weight < 0:
            raise ValueError(
                "hierarchical auxiliary_weight must be finite and nonnegative"
            )

    @staticmethod
    def validate_packed_output(
        output: object, batch: HierarchicalLanguageModelBatch
    ) -> None:
        if not isinstance(output, HierarchicalByteDecoderOutput):
            raise TypeError(
                "hierarchical batches require HierarchicalByteDecoderOutput"
            )
        if output.logits.shape != (batch.labels.numel(), OUTPUT_SYMBOLS):
            raise ValueError(
                "packed hierarchical logits must align with all byte/control labels"
            )
        if (
            batch.labels.dtype != torch.long
            or batch.labels.ndim != 1
            or bool(((batch.labels < 0) | (batch.labels >= OUTPUT_SYMBOLS)).any())
        ):
            raise ValueError(
                "packed labels must be a rank-1 long tensor of byte/control IDs"
            )

    @staticmethod
    def validate_token_offsets(token_offsets: Tensor, expected_offsets: Tensor) -> None:
        if not torch.equal(token_offsets, expected_offsets):
            raise ValueError(
                "decoder offsets must match the batch's valid prediction positions"
            )

    @staticmethod
    def validate_byte_prefixes(
        labels: Tensor, byte_indices: Tensor, prefixes: Tensor, byte_mask: Tensor
    ) -> None:
        if not torch.equal(labels[byte_indices], prefixes[byte_mask]):
            raise ValueError(
                "packed labels must align with the teacher-forced byte prefixes"
            )

    @staticmethod
    def validate_token_endings(
        controls: Tensor, lengths: Tensor, valid: Tensor
    ) -> None:
        if bool(
            (
                (controls != END_OF_TOKEN)
                & ((controls != END_OF_DOCUMENT) | (lengths[valid] != 0))
            ).any()
        ):
            raise ValueError(
                "labels must end each token with EOW, or encode EOS as a single prediction"
            )

    @staticmethod
    def validate_byte_count(batch: HierarchicalLanguageModelBatch) -> None:
        if type(batch.byte_count) is not int or batch.byte_count != int(
            batch.byte_lengths[batch.attention_mask].sum()
        ):
            raise ValueError("byte_count must equal the number of target bytes")
