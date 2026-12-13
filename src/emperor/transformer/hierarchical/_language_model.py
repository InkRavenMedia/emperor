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
from ._records import HierarchicalTextGenerationOutput
from ._text import HierarchicalTextCodec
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
        if isinstance(prompt, HierarchicalTextGenerationOutput):
            self.VALIDATOR.validate_continuation(prompt, prompt_is_complete)
            completed_tokens = list(prompt.completed_tokens)
            partial_token = prompt.partial_token
            prompt_bytes = prompt.data
            generator_state = prompt.generator_state
        else:
            completed_tokens, partial_token = self.__split_prompt(
                prompt, prompt_is_complete
            )
            prompt_bytes = prompt.encode("utf-8")
            generator_state = None

        sampling_generator = self.__sampling_generator(
            generation_options, generator_state
        )
        training_states = [(child, child.training) for child in self.modules()]
        try:
            self.eval()
            with torch.no_grad(), freeze_forward_schedules():
                return self.__generate_text_tokens(
                    prompt_bytes,
                    completed_tokens,
                    partial_token,
                    max_new_tokens,
                    max_new_bytes,
                    generation_options,
                    sampling_generator,
                    roll_context,
                )
        finally:
            for child, was_training in training_states:
                child.training = was_training

    @staticmethod
    def __sampling_generator(
        options: ByteGenerationOptions, state: Tensor | None
    ) -> torch.Generator | None:
        if state is not None:
            return torch.Generator().set_state(state.cpu())
        if not options.do_sample and options.seed is None:
            return None
        seed = (
            options.seed
            if options.seed is not None
            else int(torch.randint(2**63 - 1, ()))
        )
        return torch.Generator().manual_seed(seed)

    def __split_prompt(
        self, prompt: str, prompt_is_complete: bool
    ) -> tuple[list[bytes], bytes]:
        codec = HierarchicalTextCodec(self._max_token_bytes)
        completed = list(codec.split_text(prompt))
        partial = ""
        if completed and not prompt_is_complete and not completed[-1][-1].isspace():
            partial = completed.pop()
        return [word.encode("utf-8") for word in completed], partial.encode("utf-8")

    def __generate_text_tokens(
        self,
        prompt_bytes: bytes,
        completed_tokens: list[bytes],
        partial_token: bytes,
        max_new_tokens: int,
        max_new_bytes: int,
        options: ByteGenerationOptions,
        sampling_generator: torch.Generator | None,
        roll_context: bool,
    ) -> HierarchicalTextGenerationOutput:
        generated_data = bytearray(prompt_bytes)
        generated_byte_count = 0
        generated_token_count = 0
        stop_reason = "token_budget"
        while generated_token_count < max_new_tokens:
            if generated_byte_count >= max_new_bytes:
                stop_reason = "byte_budget"
                break
            if not roll_context and len(completed_tokens) + 1 > self._sequence_length:
                stop_reason = "context_limit"
                break
            conditioning = self.__next_token_conditioning(completed_tokens)
            generated_token = self.decoder.generate_token(
                conditioning,
                prefix=partial_token,
                max_new_bytes=max_new_bytes - generated_byte_count,
                options=options,
                generator=sampling_generator,
            )
            generated_data.extend(generated_token.data[len(partial_token) :])
            generated_byte_count += generated_token.new_bytes
            partial_token = generated_token.data
            if generated_token.stop_reason != "end_of_token":
                stop_reason = generated_token.stop_reason
                break
            completed_tokens.append(partial_token)
            partial_token = b""
            generated_token_count += 1
        return HierarchicalTextGenerationOutput(
            bytes(generated_data),
            stop_reason,
            generated_byte_count,
            generated_token_count,
            tuple(completed_tokens),
            partial_token,
            sampling_generator.get_state() if sampling_generator is not None else None,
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
