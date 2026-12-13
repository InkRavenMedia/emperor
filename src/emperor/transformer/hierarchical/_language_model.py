import copy
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from emperor.embedding.hierarchical import HAT_PROTOCOL_VERSION
from emperor.embedding.hierarchical.decoder import (
    ByteGenerationOptions,
    ByteTokenGenerationOutput,
    HierarchicalByteDecoderOutput,
)
from emperor.layers import LayerNormalizationDelegate, LayerState
from emperor.nn import Module, freeze_forward_schedules, grouped_forward_calls
from emperor.transformer import TransformerDecoderLayerState

from ._batch import HierarchicalLanguageModelBatch, TokenExample
from ._config import HierarchicalLanguageModelConfig
from ._generation import TextGeneration
from ._records import HierarchicalTextGenerationOutput
from ._validation import HierarchicalLanguageModelValidator

if TYPE_CHECKING:

    class _CheckpointHooks(Protocol):
        def register_load_state_dict_pre_hook(
            self, hook: Callable[..., None]
        ) -> object: ...

    class _ByteEncoder(Protocol):
        byte_embedding: nn.Embedding

        def prepare_tokens(
            self, token_texts: Sequence[Sequence[str | bytes]], attention_mask: Tensor
        ) -> object: ...

        def __call__(
            self, token_texts: Sequence[Sequence[str | bytes]], attention_mask: Tensor
        ) -> LayerState: ...

    class _GenerationChecks(Protocol):
        def validate_options(self, options: object) -> None: ...

    class _ByteDecoder(Protocol):
        VALIDATOR: _GenerationChecks
        byte_embedding: nn.Embedding

        def validate_prefixes(
            self, byte_prefix_ids: Tensor, byte_lengths: Tensor, attention_mask: Tensor
        ) -> None: ...

        def __call__(
            self, conditioning: Tensor, prefixes: Tensor, lengths: Tensor, mask: Tensor
        ) -> HierarchicalByteDecoderOutput: ...

        def generate_token(
            self,
            conditioning: Tensor,
            *,
            prefix: bytes,
            max_new_bytes: int,
            options: ByteGenerationOptions,
            generator: torch.Generator | None,
        ) -> ByteTokenGenerationOutput: ...


class HierarchicalLanguageModel(Module):
    """Compose independent token encoding, causal context, and byte prediction.

    Context/target shifting belongs to the batch codec; the backbone output at
    slot i predicts that slot's next-token target. BOS is a learned vector added
    by this integration. See docs/hierarchical-implementation-review.md for the
    v2 mapping and the differences from the released TFree-HAT models.
    """

    VALIDATOR = HierarchicalLanguageModelValidator

    def __init__(
        self,
        cfg: HierarchicalLanguageModelConfig,
        overrides: HierarchicalLanguageModelConfig | None = None,
    ) -> None:
        self.VALIDATOR.validate_config_types(cfg, overrides)
        super().__init__()
        overridden_config = self._override_config(cfg, overrides)
        self.cfg = copy.deepcopy(overridden_config)
        resolved = self.VALIDATOR.resolve_config(self.cfg)
        self._max_batch = resolved.max_batch
        self._sequence_length = resolved.sequence_length
        self._max_token_bytes = resolved.max_token_bytes
        self.encoder = cast("_ByteEncoder", resolved.embedding.build())
        self.backbone = resolved.backbone.build()
        self.decoder = cast("_ByteDecoder", resolved.decoding.build())
        # One C in HAT equations 1 and 4; standalone components still own a table.
        self.decoder.byte_embedding = self.encoder.byte_embedding
        self.register_buffer(
            "_hat_protocol_version", torch.tensor(HAT_PROTOCOL_VERSION)
        )
        cast("_CheckpointHooks", self).register_load_state_dict_pre_hook(
            self.__validate_checkpoint
        )
        self.positions = (
            resolved.positions.build() if resolved.positions is not None else None
        )
        if resolved.positions is not None:
            self._position_marker = (resolved.positions.padding_idx or 0) + 1
        self.input_normalization = (
            LayerNormalizationDelegate(resolved.input_normalization)
            if resolved.input_normalization is not None
            else None
        )
        self.output_normalization = (
            LayerNormalizationDelegate(resolved.output_normalization)
            if resolved.output_normalization is not None
            else None
        )
        self.dropout = nn.Dropout(resolved.dropout)
        beginning_features = torch.empty(resolved.context_dim)
        self.beginning_of_document = nn.Parameter(beginning_features)
        beginning_feature_count = self.beginning_of_document.numel()
        initialization_scale = beginning_feature_count**-0.5
        nn.init.normal_(self.beginning_of_document, std=initialization_scale)

    @staticmethod
    def __validate_checkpoint(
        module: nn.Module,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        *_: object,
    ) -> None:
        version = state_dict.get(prefix + "_hat_protocol_version")
        if (
            version is None
            or version.numel() != 1
            or version.item() != HAT_PROTOCOL_VERSION
        ):
            raise RuntimeError(
                "Incompatible HAT checkpoint protocol. Legacy independent embeddings "
                "and 258-symbol heads cannot be converted losslessly; use the original "
                "model or an explicit checkpoint conversion."
            )
        encoder = state_dict.get(prefix + "encoder.byte_embedding.weight")
        decoder = state_dict.get(prefix + "decoder.byte_embedding.weight")
        if (
            encoder is not None
            and decoder is not None
            and not torch.equal(encoder, decoder)
        ):
            raise RuntimeError(
                "Checkpoint contains conflicting shared character embeddings"
            )

    def _condition(
        self, batch: HierarchicalLanguageModelBatch, *, predict_bytes: bool = False
    ) -> LayerState:
        self.VALIDATOR.validate_batch(batch, self._sequence_length)
        device = self.beginning_of_document.device
        valid_tokens = batch.attention_mask.to(device)
        beginning_tokens = batch.bos_mask.to(device)
        encoder_mask = valid_tokens & ~beginning_tokens
        groups = self.__sequence_groups(valid_tokens)
        if predict_bytes:
            self.decoder.validate_prefixes(
                batch.byte_prefix_ids, batch.byte_lengths, valid_tokens
            )
        self.encoder.prepare_tokens(batch.context_texts, encoder_mask)

        encoded_state = self.encoder(batch.context_texts, attention_mask=encoder_mask)
        conditioning_features = torch.where(
            beginning_tokens[..., None],
            self.beginning_of_document,
            encoded_state.hidden,
        )
        return self.__condition_sequence_groups(
            conditioning_features, groups, encoded_state.loss
        )

    def __sequence_groups(self, valid_tokens: Tensor) -> list[tuple[int, Tensor]]:
        """Validate all group capacities before the first stochastic layer runs."""
        lengths = valid_tokens.sum(-1)
        groups: list[tuple[int, Tensor]] = []
        group_lengths = lengths.cpu().bincount().nonzero().flatten()
        for length in group_lengths.unbind():
            sequence_length = int(length)
            row_indices = (lengths == sequence_length).nonzero().flatten()
            if sequence_length:
                self.VALIDATOR.validate_backbone_batch_size(
                    len(row_indices), self._max_batch
                )
            groups.append((sequence_length, row_indices))
        return groups

    def __condition_sequence_groups(
        self,
        token_features: Tensor,
        groups: list[tuple[int, Tensor]],
        auxiliary_loss: Tensor | None,
    ) -> LayerState:
        valid_token_count = sum(length * len(indices) for length, indices in groups)
        conditioning_features = torch.zeros_like(token_features)
        with grouped_forward_calls() as group_schedule:
            for sequence_length, row_indices in groups:
                with group_schedule():
                    if not sequence_length:
                        continue
                    group_row_count = len(row_indices)
                    group_features = token_features[row_indices, :sequence_length]
                    decoded_state = self.__condition_sequence_group(group_features)
                    conditioning_features[row_indices, :sequence_length] = (
                        decoded_state.hidden
                    )
                    if decoded_state.loss is not None:
                        group_token_count = group_row_count * sequence_length
                        group_weight = group_token_count / valid_token_count
                        weighted_group_loss = decoded_state.loss * group_weight
                        auxiliary_loss = LayerState.sum_losses(
                            auxiliary_loss, weighted_group_loss
                        )
        return LayerState(hidden=conditioning_features, loss=auxiliary_loss)

    def __condition_sequence_group(self, token_features: Tensor) -> LayerState:
        positioned_features = token_features
        if self.positions is not None:
            position_ids = torch.full(
                token_features.shape[:2],
                self._position_marker,
                dtype=torch.long,
                device=token_features.device,
            )
            positioned_features = token_features + self.positions(position_ids)
        normalized_input = LayerState(hidden=positioned_features)
        if self.input_normalization is not None:
            normalized_input = self.input_normalization.before_model(normalized_input)
            normalized_input = self.input_normalization.after_model(normalized_input)
            normalized_input = self.input_normalization.after_residual(normalized_input)
        backbone_features = self.dropout(normalized_input.hidden)
        backbone_input = TransformerDecoderLayerState(hidden=backbone_features)
        decoded_state: LayerState = self.backbone(backbone_input)
        output_state = LayerState(hidden=decoded_state.hidden, loss=decoded_state.loss)
        if self.output_normalization is not None:
            output_state = self.output_normalization.before_model(output_state)
            output_state = self.output_normalization.after_model(output_state)
            output_state = self.output_normalization.after_residual(output_state)
        return output_state

    def forward(
        self, batch: HierarchicalLanguageModelBatch
    ) -> HierarchicalByteDecoderOutput:
        conditioning_state = self._condition(batch, predict_bytes=True)
        decoded_output = self.decoder(
            conditioning_state.hidden,
            batch.byte_prefix_ids,
            batch.byte_lengths,
            batch.attention_mask,
        )
        auxiliary_loss = LayerState.sum_losses(
            decoded_output.loss, conditioning_state.loss
        )
        return HierarchicalByteDecoderOutput(
            decoded_output.logits, decoded_output.token_offsets, auxiliary_loss
        )

    def generate_text(
        self,
        prompt: str | HierarchicalTextGenerationOutput = "",
        *,
        max_new_tokens: int = 32,
        max_new_bytes: int = 256,
        options: ByteGenerationOptions | None = None,
        prompt_is_complete: bool = False,
        roll_context: bool = False,
    ) -> HierarchicalTextGenerationOutput:
        generation_options = ByteGenerationOptions() if options is None else options
        self.decoder.VALIDATOR.validate_options(generation_options)
        self.VALIDATOR.validate_text_generation_limits(
            max_new_tokens, max_new_bytes, prompt_is_complete
        )
        if type(roll_context) is not bool:
            raise TypeError("roll_context must be bool")
        generation = TextGeneration(
            prompt,
            prompt_is_complete=prompt_is_complete,
            max_token_bytes=self._max_token_bytes,
            options=generation_options,
            validator=self.VALIDATOR,
        )
        training_states = [(child, child.training) for child in self.modules()]
        try:
            self.eval()
            with torch.no_grad(), freeze_forward_schedules():
                return generation.generate_tokens(
                    self.__generate_next_token,
                    max_new_tokens=max_new_tokens,
                    max_new_bytes=max_new_bytes,
                    sequence_length=self._sequence_length,
                    roll_context=roll_context,
                )
        finally:
            for child, was_training in training_states:
                child.training = was_training

    def __generate_next_token(
        self,
        completed_tokens: list[bytes],
        *,
        prefix: bytes,
        max_new_bytes: int,
        options: ByteGenerationOptions,
        generator: torch.Generator | None,
    ) -> ByteTokenGenerationOutput:
        conditioning = self.__next_token_conditioning(completed_tokens)
        return self.decoder.generate_token(
            conditioning,
            prefix=prefix,
            max_new_bytes=max_new_bytes,
            options=options,
            generator=generator,
        )

    def __next_token_conditioning(self, completed_tokens: list[bytes]) -> Tensor:
        context_tokens = ([""] + completed_tokens)[-self._sequence_length :]
        context_token_count = len(context_tokens)
        includes_beginning = len(completed_tokens) < self._sequence_length
        remaining_context_count = context_token_count - 1
        beginning_mask = [includes_beginning] + [False] * remaining_context_count
        generation_example: TokenExample = {
            "context_texts": context_tokens,
            "target_texts": [None] * context_token_count,
            "bos_mask": beginning_mask,
        }
        generation_batch = HierarchicalLanguageModelBatch.collate([generation_example])
        conditioning_state = self._condition(generation_batch)
        return conditioning_state.hidden[0, -1]
