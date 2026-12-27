import copy
from typing import cast

import torch
from torch import Tensor, nn

from emperor._validation import DistributedForward
from emperor.config import ConfigBase
from emperor.embedding.hierarchical import BYTE_VALUES, OUTPUT_SYMBOLS
from emperor.embedding.hierarchical._config_tree import ByteConfigTree
from emperor.embedding.hierarchical._resolution import ByteStackResolutionMixin
from emperor.layers import LayerState
from emperor.nn import ForwardSchedule, Module

from ._config import HierarchicalByteDecoderConfig
from ._generation import HierarchicalByteGenerator
from ._records import (
    ByteGenerationOptions,
    ByteTokenGenerationOutput,
    HierarchicalByteDecoderOutput,
)
from ._validation import HierarchicalByteDecoderValidator


class HierarchicalByteDecoder(ByteStackResolutionMixin, Module):
    VALIDATOR = HierarchicalByteDecoderValidator

    def __init__(
        self,
        cfg: HierarchicalByteDecoderConfig,
        overrides: HierarchicalByteDecoderConfig | None = None,
    ):
        self.VALIDATOR.validate_config_types(cfg, overrides)
        super().__init__()
        overridden_config = self._override_config(cfg, overrides)
        self.cfg = copy.deepcopy(overridden_config)
        self._max_group_tokens = self.__resolve_config(self.cfg)
        self.byte_embedding = nn.Embedding(
            BYTE_VALUES, cast(int, self.cfg.byte_embedding_dim)
        )
        self.byte_position = (
            self.cfg.byte_position_config.build()
            if self.cfg.byte_position_config is not None
            else None
        )
        self.conditioning_projection = cast(
            ConfigBase, self.cfg.conditioning_projection_config
        ).build()
        self.decoder = cast(ConfigBase, self.cfg.decoder_config).build()
        self.output_projection = cast(
            ConfigBase, self.cfg.output_projection_config
        ).build()
        self.generation = HierarchicalByteGenerator(self)

    @classmethod
    def __resolve_config(cls, cfg: HierarchicalByteDecoderConfig) -> int:
        cls.VALIDATOR.validate_decoder_config(cfg)
        cls._resolve_positions(
            cfg.byte_position_config,
            cfg.decoder_config,
            "decoder",
            cfg.byte_embedding_dim,
            cfg.max_token_bytes,
        )
        cls._resolve_projection(
            cfg.conditioning_projection_config,
            cfg.conditioning_dim,
            cfg.byte_embedding_dim,
            "conditioning_projection_config",
        )
        cls._resolve_projection(
            cfg.output_projection_config,
            cfg.byte_embedding_dim,
            OUTPUT_SYMBOLS,
            "output_projection_config",
        )
        cls.VALIDATOR.validate_independence(cfg)
        return cls.__resolve_decoder(cfg)

    @classmethod
    def __resolve_decoder(cls, cfg: HierarchicalByteDecoderConfig) -> int:
        decoder_config = cfg.decoder_config
        decoder_stack = getattr(decoder_config, "decoder_stack_config", None)
        cls.VALIDATOR.validate_decoder_stack(decoder_config, decoder_stack)
        cls._resolve_stack_dimensions(
            decoder_stack, cfg.byte_embedding_dim, "decoder_config.decoder_stack_config"
        )
        allowed_attention_paths = cls.__resolve_decoder_attention_paths(cfg)
        batch_bounds: list[int] = []
        for config_path, child_config in ByteConfigTree(cfg, "hierarchical").items():
            if not hasattr(child_config, "batch_first_flag"):
                continue
            cls.VALIDATOR.validate_decoder_attention(
                child_config, config_path, allowed_attention_paths
            )
            batch_bounds.append(
                cls._resolve_attention_dimensions(
                    child_config,
                    config_path,
                    cfg.byte_embedding_dim,
                    cfg.max_token_bytes,
                )
            )
        cls.VALIDATOR.validate_decoder_attention_present(batch_bounds)
        return min(batch_bounds)

    @classmethod
    def __resolve_decoder_attention_paths(
        cls, cfg: HierarchicalByteDecoderConfig
    ) -> set[str]:
        paths: set[str] = set()
        for path, child in ByteConfigTree(cfg.decoder_config, "decoder_config").items():
            if hasattr(child, "self_attention_config") and hasattr(
                child, "feed_forward_config"
            ):
                cls._resolve_dimension(
                    child, "embedding_dim", cfg.byte_embedding_dim, path
                )
                cls.VALIDATOR.validate_prefix_conditioning(child, path)
                paths.add(f"{path}.self_attention_config")
        return paths

    def generate_token(
        self,
        conditioning: Tensor,
        *,
        prefix: str | bytes = "",
        max_new_bytes: int | None = None,
        options: ByteGenerationOptions | None = None,
        generator: torch.Generator | None = None,
    ) -> ByteTokenGenerationOutput:
        generation_options = ByteGenerationOptions() if options is None else options
        return self.generation.generate(
            conditioning, prefix, max_new_bytes, generation_options, generator
        )

    def validate_prefixes(
        self, byte_prefix_ids: Tensor, byte_lengths: Tensor, attention_mask: Tensor
    ) -> None:
        self.VALIDATOR.validate_active_prefixes(
            self.cfg,
            *self.__prepare_prefixes(
                byte_prefix_ids,
                byte_lengths,
                attention_mask,
                attention_mask.shape,
                self.byte_embedding.weight.device,
            ),
            max_group_tokens=self._max_group_tokens,
        )

    def __prepare_prefixes(
        self,
        prefixes: Tensor,
        lengths: Tensor,
        mask: Tensor | None,
        batch_shape: torch.Size,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.VALIDATOR.validate_prefix_tensors(prefixes, lengths, mask, batch_shape)
        if mask is None:
            mask = torch.ones(lengths.shape, dtype=torch.bool, device=device)
        byte_lengths = lengths.to(device=device, dtype=torch.long)
        byte_prefix_ids = prefixes.to(device=device, dtype=torch.long)
        return byte_prefix_ids, byte_lengths, mask.to(device=device)

    def forward(
        self,
        conditioning: Tensor,
        byte_prefix_ids: Tensor,
        byte_lengths: Tensor,
        attention_mask: Tensor | None = None,
    ) -> HierarchicalByteDecoderOutput:
        device = self.byte_embedding.weight.device
        self.VALIDATOR.validate_conditioning_tensor(self.cfg, conditioning, device)
        byte_prefix_ids, byte_lengths, valid_tokens = self.__prepare_prefixes(
            byte_prefix_ids,
            byte_lengths,
            attention_mask,
            conditioning.shape[:2],
            device,
        )
        self.VALIDATOR.validate_active_prefixes(
            self.cfg, byte_prefix_ids, byte_lengths, valid_tokens
        )
        token_offsets = self.__build_token_offsets(byte_lengths, valid_tokens)
        total_positions = int(token_offsets[-1])
        DistributedForward.check_conditional(self)
        if total_positions == 0:
            return self.__empty_predictions(conditioning, token_offsets)

        valid_token_indices = valid_tokens.reshape(-1).nonzero().flatten()
        selected_byte_lengths = byte_lengths.reshape(-1)[valid_token_indices]
        self.VALIDATOR.validate_prefix_group_sizes(
            selected_byte_lengths, self._max_group_tokens
        )
        conditioning_state = self.__project_conditioning(
            conditioning, valid_token_indices
        )
        decoded_state = self.__decode_prefix_groups(
            byte_prefix_ids,
            selected_byte_lengths,
            valid_token_indices,
            token_offsets,
            total_positions,
            conditioning_state,
        )
        return self.__project_predictions(decoded_state, token_offsets)

    def __build_token_offsets(self, byte_lengths, valid_tokens):
        flat_byte_lengths = byte_lengths.reshape(-1)
        flat_valid_tokens = valid_tokens.reshape(-1)
        unmasked_prediction_counts = flat_byte_lengths + 1
        prediction_counts = torch.where(
            flat_valid_tokens, unmasked_prediction_counts, 0
        )
        initial_offset = prediction_counts.new_zeros(1)
        cumulative_positions = prediction_counts.cumsum(0)
        token_offsets = torch.cat((initial_offset, cumulative_positions))
        return token_offsets

    def __empty_predictions(self, conditioning, token_offsets):
        empty_logits = conditioning.new_empty((0, OUTPUT_SYMBOLS))
        auxiliary_loss = conditioning.new_zeros(())
        return HierarchicalByteDecoderOutput(
            empty_logits, token_offsets, auxiliary_loss
        )

    def __project_conditioning(self, conditioning, valid_token_indices):
        flat_conditioning = conditioning.reshape(-1, self.cfg.conditioning_dim)
        selected_conditioning = flat_conditioning[valid_token_indices]
        projection_input = LayerState(hidden=selected_conditioning)
        return self.conditioning_projection(projection_input)

    def __decode_prefix_groups(
        self,
        byte_prefix_ids,
        selected_byte_lengths,
        valid_token_indices,
        token_offsets,
        total_positions,
        conditioning_state,
    ):
        auxiliary_loss = conditioning_state.loss
        if auxiliary_loss is None:
            auxiliary_loss = conditioning_state.hidden.new_zeros(())
        packed_features = None
        offset_count = token_offsets.numel()
        flat_token_count = offset_count - 1
        flat_prefixes = byte_prefix_ids.reshape(
            flat_token_count, byte_prefix_ids.shape[-1]
        )
        packed_shape = (total_positions, self.cfg.byte_embedding_dim)
        with ForwardSchedule.grouped_calls() as group_schedule:
            for byte_length in selected_byte_lengths.unique().tolist():
                with group_schedule():
                    compact_indices = (
                        (selected_byte_lengths == byte_length).nonzero().flatten()
                    )
                    original_indices = valid_token_indices[compact_indices]
                    byte_ids = flat_prefixes[original_indices, :byte_length]
                    encoded_features, group_loss = self.__decode_prefix_group(
                        conditioning_state.hidden, compact_indices, byte_ids
                    )
                    if packed_features is None:
                        packed_features = encoded_features.new_zeros(packed_shape)
                    packed_positions = self.__group_prediction_positions(
                        token_offsets, original_indices, byte_length
                    )
                    flat_positions = packed_positions.flatten()
                    flat_features = encoded_features.reshape(
                        -1, self.cfg.byte_embedding_dim
                    )
                    packed_features[flat_positions] = flat_features
                    group_position_count = packed_positions.numel()
                    group_weight = group_position_count / total_positions
                    weighted_group_loss = group_loss * group_weight
                    auxiliary_loss = auxiliary_loss + weighted_group_loss
        return LayerState(hidden=cast(Tensor, packed_features), loss=auxiliary_loss)

    def __decode_prefix_group(self, conditioning_features, compact_indices, byte_ids):
        conditioning_prefix = conditioning_features[compact_indices, None]
        byte_embeddings = self.byte_embedding(byte_ids)
        prefixed_embeddings = torch.cat((conditioning_prefix, byte_embeddings), dim=1)
        prediction_count = byte_ids.shape[-1] + 1
        position_shape = (len(compact_indices), prediction_count)
        position_ids = byte_ids.new_zeros(position_shape)
        positioned_embeddings = prefixed_embeddings
        if self.byte_position is not None:
            positioned_embeddings = prefixed_embeddings + self.byte_position(
                position_ids
            )
        return self.decoder(target_token_embeddings=positioned_embeddings)

    def __group_prediction_positions(
        self, token_offsets, original_indices, byte_length
    ):
        prediction_count = byte_length + 1
        relative_positions = torch.arange(
            prediction_count, device=original_indices.device
        )
        group_offsets = token_offsets[original_indices, None]
        packed_positions = group_offsets + relative_positions
        return packed_positions

    def __project_predictions(self, decoded_state, token_offsets):
        projection_input = LayerState(hidden=decoded_state.hidden)
        projected_state = self.output_projection(projection_input)
        auxiliary_loss = decoded_state.loss
        if projected_state.loss is not None:
            auxiliary_loss = auxiliary_loss + projected_state.loss
        scalar_loss = auxiliary_loss.reshape(())
        return HierarchicalByteDecoderOutput(
            projected_state.hidden, token_offsets, scalar_loss
        )
