"""Task-owned alignment of categorical BERT inputs with clean encoder targets."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.compression import Compression
from emperor.layers import LayerState
from emperor.supervision import SupervisionBatch
from emperor.transformer import TransformerEncoderLayerState

if TYPE_CHECKING:
    from models.bert._model import BertBackbone


class _SharedEncoderView(nn.Module):
    """Run aligned token views through the task’s shared encoder modules."""

    single_pass_encoder = True
    # The byte encoder runs on packed spellings, outside the word-coordinate space.
    supervision_roots = ("transformer",)

    def __init__(self, model: BertBackbone[Any, Any]) -> None:
        super().__init__()
        self.token_embedding = model.token_embedding
        self.token_type_embedding = model.token_type_embedding
        self.positional_embedding = model.positional_embedding
        self.embedding_layer_norm = model.embedding_layer_norm
        self.embedding_dropout = model.embedding_dropout
        self.transformer = model.transformer
        self.encoder_layer_norm = model.encoder_layer_norm


class BertEncoderView(_SharedEncoderView):
    def forward(
        self, input_ids: Tensor, *, attention_mask: Tensor, token_type_ids: Tensor
    ) -> LayerState:
        positions = self.token_embedding(input_ids) + self.positional_embedding(
            input_ids
        )
        tokens = positions + self.token_type_embedding(token_type_ids)
        embedded = self.embedding_layer_norm.before_model(LayerState(hidden=tokens))
        state = TransformerEncoderLayerState(
            hidden=self.embedding_dropout(embedded.hidden),
            key_padding_mask=attention_mask == 0,
        )
        encoded = self.transformer(state)
        output = self.encoder_layer_norm.before_model(LayerState(hidden=encoded.hidden))
        output.loss = LayerState.sum_losses(
            encoded.loss, LayerState.module_loss(self.positional_embedding)
        )
        return output


class BertTokenTargets:
    # Emperor's WordPiece trainer reserves PAD, UNK, CLS, SEP and MASK in order.
    # Prefer the bound data module's mapping when available.
    SPECIAL_IDS = (0, 1, 2, 3, 4)

    def __init__(
        self,
        input_ids: Tensor,
        labels: Tensor,
        attention_mask: Tensor,
        *,
        ignore_index: int,
        special_ids: tuple[int, ...] = SPECIAL_IDS,
    ) -> None:
        self.labels = labels
        special = input_ids.new_tensor(special_ids)
        mask_token = input_ids == special_ids[-1]
        labeled = labels != ignore_index
        ordinary = ~torch.isin(input_ids, special)
        valid = attention_mask.bool() & (ordinary | (mask_token & labeled))
        valid &= ~torch.isin(labels, special)
        valid[:, 0] = False
        # A selected token can already be visible (including a random draw
        # equal to the original). It still contributes to the primary MLM loss.
        self.hidden = valid & labeled & (input_ids != labels)
        self.clean = torch.where(self.hidden, labels.to(input_ids.dtype), input_ids)
        self.batch = SupervisionBatch(
            valid=valid,
            support=self.hidden.float(),
            input_mask=self.hidden,
            token_module="embedding_dropout",
        )

    def errors(self, logits: Tensor) -> Tensor:
        errors = torch.zeros_like(self.labels, dtype=torch.float32)
        errors[self.hidden] = F.cross_entropy(
            logits.detach()[self.hidden].float(),
            self.labels[self.hidden],
            reduction="none",
        )
        return errors


class BertWordEncoderView(_SharedEncoderView):
    """Expose the restored sequence at the task boundary, including new positions."""

    def __init__(self, model: BertBackbone[Any, Any]) -> None:
        super().__init__(model)
        self.padding_idx = (
            model.experiment_config.positional_embedding_config.padding_idx
        )

    def forward(
        self, visible: Tensor, *, words: tuple[tuple[str, ...], ...]
    ) -> TransformerEncoderLayerState:
        embedding = self.token_embedding(words, visible)
        tokens = torch.where(
            visible, 0 if self.padding_idx == 1 else 1, self.padding_idx or 0
        )
        positions = embedding.hidden + self.positional_embedding(tokens)
        hidden = positions + self.token_type_embedding(torch.zeros_like(tokens))
        embedded = self.embedding_layer_norm.before_model(LayerState(hidden))
        with Compression.capture_lengths() as sizes:
            encoded = self.transformer(
                TransformerEncoderLayerState(
                    self.embedding_dropout(embedded.hidden), key_padding_mask=~visible
                )
            )
        encoded.compression_lengths = tuple(sizes)
        encoded.hidden = self.encoder_layer_norm.before_model(
            LayerState(encoded.hidden)
        ).hidden
        encoded.loss = LayerState.sum_losses(
            encoded.hidden.new_zeros(()),
            encoded.loss,
            embedding.loss,
            LayerState.module_loss(self.positional_embedding),
        )
        return encoded
