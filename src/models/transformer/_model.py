from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.nn as nn
from torch import Tensor

from emperor.experiments.translation import TranslationExperiment
from emperor.halting import TaskReadout
from emperor.layers import (
    LayerConfig,
    LayerNormalizationDelegate,
    LayerNormPositionOptions,
    LayerState,
)
from emperor.transformer import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from models import _attention_settings, _sequence_expansion

if TYPE_CHECKING:
    from emperor.config import ConfigBase, ModelConfig
    from emperor.layers import NormalizationOptions


class _TranslationStages(Protocol):
    source_positional_embedding_config: ConfigBase
    target_positional_embedding_config: ConfigBase
    encoder_config: ConfigBase
    decoder_config: ConfigBase
    vocab_size: int
    model_dim: int
    pad_token_id: int
    source_sequence_length: int
    target_sequence_length: int
    dropout_probability: float
    bos_token_id: int
    eos_token_id: int
    encoder_output_normalization: NormalizationOptions
    decoder_output_normalization: NormalizationOptions


class TranslationModel(TranslationExperiment):
    _INTEGER_DTYPES = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }

    def __init__(self, config: ModelConfig) -> None:
        experiment = config.experiment_config
        _attention_settings.require_stages(
            experiment,
            "source_positional_embedding_config",
            "target_positional_embedding_config",
            "encoder_config",
            "decoder_config",
            "vocab_size",
            "model_dim",
            "source_sequence_length",
            "target_sequence_length",
            "dropout_probability",
            "bos_token_id",
            "eos_token_id",
        )
        super().__init__(config)
        self.experiment_config = cast("_TranslationStages", config.experiment_config)
        self.sequence_expansion_enabled = (
            _sequence_expansion.expanded_sequence_capacity(
                self.experiment_config.decoder_config, 0
            )
            > 0
        )
        experiment_config = self.experiment_config
        self.source_sequence_length = experiment_config.source_sequence_length
        self.target_sequence_length = experiment_config.target_sequence_length
        self.bos_token_id = experiment_config.bos_token_id
        self.eos_token_id = experiment_config.eos_token_id
        self.embedding_scale = math.sqrt(experiment_config.model_dim)
        shared_embedding = nn.Embedding(
            experiment_config.vocab_size,
            experiment_config.model_dim,
            padding_idx=experiment_config.pad_token_id,
        )
        self.shared_embedding = shared_embedding
        self.source_embedding = shared_embedding
        self.target_embedding = shared_embedding
        self.source_positional_embedding: nn.Module = (
            experiment_config.source_positional_embedding_config.build()
        )
        self.target_positional_embedding: nn.Module = (
            experiment_config.target_positional_embedding_config.build()
        )
        self.embedding_dropout = nn.Dropout(experiment_config.dropout_probability)
        self.encoder = experiment_config.encoder_config.build()
        self.decoder = experiment_config.decoder_config.build()
        self.encoder_layer_norm = LayerNormalizationDelegate(
            LayerConfig(
                input_dim=experiment_config.model_dim,
                output_dim=experiment_config.model_dim,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=self.experiment_config.encoder_output_normalization,
            )
        )
        self.decoder_layer_norm = LayerNormalizationDelegate(
            LayerConfig(
                input_dim=experiment_config.model_dim,
                output_dim=experiment_config.model_dim,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                normalization=self.experiment_config.decoder_output_normalization,
            )
        )
        self.output_projection = nn.Linear(
            experiment_config.model_dim,
            experiment_config.vocab_size,
            bias=False,
        )
        self.output_projection.weight = shared_embedding.weight

    def forward(
        self,
        source_ids: Tensor,
        target_input_ids: Tensor,
        align_to_input: bool = False,
    ) -> tuple[Tensor, Tensor]:
        self._validate_ids(source_ids, self.source_sequence_length, "source")
        self._validate_ids(
            target_input_ids,
            self.target_sequence_length,
            "target_input",
        )
        if source_ids.size(0) != target_input_ids.size(0):
            raise ValueError(
                "source_ids and target_input_ids must have matching batch sizes."
            )
        encoder_output, source_mask, encoder_loss = self._encode(source_ids)
        decode = self._decode_input_tokens if align_to_input else self._decode
        decoder_output, decoder_loss = decode(
            target_input_ids,
            encoder_output,
            source_mask,
        )
        auxiliary_loss = (encoder_loss + decoder_loss).reshape(())
        return self.output_projection(decoder_output), auxiliary_loss

    def forward_for_input_tokens(
        self, source_ids: Tensor, target_input_ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        if not self.sequence_expansion_enabled:
            return cast(
                tuple[Tensor, Tensor],
                super().forward_for_input_tokens(source_ids, target_input_ids),
            )
        return self(source_ids, target_input_ids, align_to_input=True)

    def _embed(self, ids: Tensor, embedding: nn.Embedding, positions: nn.Module):
        return self.embedding_dropout(
            embedding(ids) * self.embedding_scale + positions(ids)
        )

    def _embed_source(self, source_ids: Tensor) -> Tensor:
        return self._embed(
            source_ids, self.source_embedding, self.source_positional_embedding
        )

    def _embed_target(self, target_ids: Tensor) -> Tensor:
        return self._embed(
            target_ids, self.target_embedding, self.target_positional_embedding
        )

    def _encode(self, source_ids: Tensor) -> tuple[Tensor, Tensor | None, Tensor]:
        self._validate_ids(source_ids, self.source_sequence_length, "source")
        source_ids = source_ids.to(self.device, dtype=torch.long)
        padding_mask = source_ids.eq(self.pad_token_id)
        state = cast(
            TransformerEncoderLayerState,
            self.encoder(
                TransformerEncoderLayerState(
                    hidden=self._embed_source(source_ids),
                    key_padding_mask=padding_mask,
                )
            ),
        )
        loss = LayerState.sum_losses(
            state.loss, LayerState.module_loss(self.source_positional_embedding)
        )
        output = self.encoder_layer_norm.before_model(
            LayerState(hidden=state.hidden)
        ).hidden
        return (
            output,
            state.key_padding_mask,
            loss if loss is not None else output.new_zeros(()),
        )

    def _decode_input_tokens(
        self,
        target_ids: Tensor,
        encoder_output: Tensor,
        source_padding_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if self.sequence_expansion_enabled:
            return self._decode(
                target_ids, encoder_output, source_padding_mask, align_to_input=True
            )
        return self._decode(target_ids, encoder_output, source_padding_mask)

    def _decoder_inputs(self, target_ids: Tensor) -> tuple[Tensor, Tensor]:
        target_embedding = self._embed_target(target_ids)
        padding_mask = target_ids.eq(self.pad_token_id)
        return target_embedding, padding_mask

    def _predict_tokens(self, hidden: Tensor, padding: Tensor | None) -> Tensor:
        normalized = self.decoder_layer_norm.before_model(
            LayerState(hidden=hidden)
        ).hidden
        return self.output_projection(normalized)

    def _decode(
        self,
        target_ids: Tensor,
        encoder_output: Tensor,
        source_padding_mask: Tensor | None,
        align_to_input: bool = False,
    ) -> tuple[Tensor, Tensor]:
        self._validate_ids(target_ids, self.target_sequence_length, "target")
        target_ids = target_ids.to(self.device, dtype=torch.long)
        target_embedding, padding_mask = self._decoder_inputs(target_ids)
        with TaskReadout.bind(
            self._predict_tokens,
            modules=(self.decoder_layer_norm, self.output_projection),
        ):
            state = cast(
                TransformerDecoderLayerState,
                self.decoder(
                    TransformerDecoderLayerState(
                        hidden=target_embedding,
                        causal_prefix_flag=True,
                        target_key_padding_mask=padding_mask,
                        encoder_output=encoder_output,
                        encoder_padding_mask=source_padding_mask,
                    )
                ),
            )
        loss = LayerState.sum_losses(
            state.loss, LayerState.module_loss(self.target_positional_embedding)
        )
        output = self.decoder_layer_norm.before_model(
            LayerState(hidden=state.hidden)
        ).hidden
        if align_to_input:
            output = state.gather_input_tokens(output)
        return output, loss if loss is not None else output.new_zeros(())

    def _validate_ids(self, ids: object, maximum: int, /, name: str) -> None:
        if not isinstance(ids, Tensor):
            raise TypeError(f"{name}_ids must be a torch.Tensor.")
        if ids.ndim != 2:
            raise ValueError(f"{name}_ids must be a rank-2 [batch, sequence] tensor.")
        if ids.size(0) == 0 or ids.size(1) == 0:
            raise ValueError(
                f"{name}_ids must have non-empty batch and sequence dimensions."
            )
        if ids.size(1) > maximum:
            raise ValueError(
                f"{name} sequence length {ids.size(1)} exceeds maximum {maximum}."
            )
        if ids.dtype not in self._INTEGER_DTYPES:
            raise TypeError(f"{name}_ids must contain integer token IDs.")
        if bool(torch.any(ids < 0).item()) or bool(
            torch.any(ids >= self.vocab_size).item()
        ):
            raise ValueError(f"{name}_ids must be in the range [0, {self.vocab_size}).")

    @torch.no_grad()
    def generate(
        self,
        source_ids: Tensor,
        max_length: int | None = None,
    ) -> Tensor:
        if max_length is not None and (
            isinstance(max_length, bool) or not isinstance(max_length, int)
        ):
            raise TypeError("max_length must be an integer or None.")
        maximum = self.target_sequence_length if max_length is None else max_length
        if maximum < 1 or maximum > self.target_sequence_length:
            raise ValueError(
                f"max_length must be in [1, {self.target_sequence_length}]"
            )
        self._validate_ids(source_ids, self.source_sequence_length, "source")

        was_training = self.training
        try:
            self.eval()
            source_ids = source_ids.to(self.device, dtype=torch.long)
            encoder_output, source_mask, _ = self._encode(source_ids)
            generated = torch.full(
                (source_ids.size(0), maximum),
                self.pad_token_id,
                dtype=torch.long,
                device=source_ids.device,
            )
            generated[:, 0] = self.bos_token_id
            finished = torch.zeros(
                source_ids.size(0),
                dtype=torch.bool,
                device=source_ids.device,
            )
            for position in range(1, maximum):
                decoder_output, _ = self._decode_input_tokens(
                    generated[:, :position],
                    encoder_output,
                    source_mask,
                )
                next_ids = self.output_projection(decoder_output[:, -1]).argmax(-1)
                next_ids = torch.where(
                    finished,
                    torch.full_like(next_ids, self.pad_token_id),
                    next_ids,
                )
                generated[:, position] = next_ids
                finished |= next_ids.eq(self.eos_token_id)
                if bool(finished.all().item()):
                    break
            return generated
        finally:
            self.train(was_training)


class TransformerModel(TranslationModel):
    def _validate_ids(self, ids: object, maximum: int, name: str) -> None:
        super()._validate_ids(ids, maximum, name)
