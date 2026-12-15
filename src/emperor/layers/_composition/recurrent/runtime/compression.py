"""Soft dispatch to a shorter sequence for one recurrent transition."""

from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import cast

import torch
from torch import Tensor, nn

from emperor._validation import AdaptiveGroupingTraversal, RecurrentSlotLayout
from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.config import RecurrentCompressionConfig
from emperor.layers._composition.recurrent.runtime.sequence_layout import (
    RecurrentSequenceLayout,
)
from emperor.layers._state import LayerState
from emperor.linears import LinearLayerConfig
from emperor.nn import ForwardSchedule, Module, SoftSlotRouting


class RecurrentTokenCompressor(Module):
    def __init__(
        self,
        config: RecurrentCompressionConfig,
        overrides: RecurrentCompressionConfig | None = None,
    ):
        super().__init__()
        if not isinstance(config, RecurrentCompressionConfig):
            raise TypeError("compression_config must be a RecurrentCompressionConfig.")
        self.cfg = self._override_config(config, overrides)
        feature_dim = self.cfg.input_dim
        if type(feature_dim) is not int or feature_dim <= 0:
            raise ValueError("Compression input_dim must be a positive feature width.")
        if type(self.cfg.max_slots) is not int or self.cfg.max_slots <= 0:
            raise ValueError(
                "Recurrent compression max_slots must be a positive integer."
            )
        self.max_slots = self.cfg.max_slots
        self.scorer = self.__build_scorer(self.cfg.scorer_config, feature_dim)
        self._batch_scores = getattr(self.scorer, "supports_batched_scoring", False)

    def __build_scorer(
        self, scorer_config: LinearLayerConfig | None, feature_dim: int
    ) -> nn.Module:
        if scorer_config is None:
            scorer_config = LinearLayerConfig(bias_flag=True)
        if not isinstance(scorer_config, LinearLayerConfig):
            raise TypeError(
                "Compression scorer_config must be a linear or adaptive linear config."
            )
        for name, expected in (
            ("input_dim", feature_dim),
            ("output_dim", self.max_slots),
        ):
            value = getattr(scorer_config, name)
            if value is not None and value != expected:
                raise ValueError(
                    f"Compression scorer {name} must be {expected}, got {value}."
                )
        slot_scorer_config = self.configure_block(
            scorer_config, include_row_groups=True
        )
        return slot_scorer_config.build(
            LinearLayerConfig(input_dim=feature_dim, output_dim=self.max_slots)
        )

    def configure_block(
        self, config: ConfigBase, *, include_row_groups: bool = False
    ) -> ConfigBase:
        if not any(AdaptiveGroupingTraversal(config, root="compression").configs()):
            return config
        resolved = deepcopy(config)
        for _, augmentation in AdaptiveGroupingTraversal(
            resolved, root="compressed block"
        ).configs():
            grouping = augmentation.grouping_config
            if include_row_groups or grouping.scope.name == "SEQUENCE":
                augmentation.grouping_config = grouping.for_recurrent_slots()
        return resolved

    def forward(
        self, block: nn.Module, state: LayerState, *, complete_prefix: bool = False
    ) -> LayerState:
        self.__validate_input(state)
        batch_first, implicit_causal = RecurrentSequenceLayout.block_layout(
            block, state.hidden
        )
        sequence_first = not batch_first and state.hidden.ndim >= 3
        if sequence_first and state.hidden.ndim > 3:
            raise ValueError("Sequence-first attention expects one batch dimension.")
        batch_first_hidden = (
            state.hidden.transpose(0, 1) if sequence_first else state.hidden
        )
        batch_state = self.__prepare_sequence_batch(
            state, batch_first_hidden, sequence_first
        )
        if batch_state.hidden.size(-2) == 0:
            return state

        layout = RecurrentSequenceLayout(batch_state)
        if not complete_prefix and layout.requires_prefixes(implicit_causal):
            transition = partial(
                self._process_sequences, block, sequence_first=sequence_first
            )
            result = layout.run_prefixes(transition)
        else:
            result = self._process_sequences(block, batch_state, sequence_first)

        restored = result.hidden.reshape_as(batch_first_hidden)
        if sequence_first:
            restored = restored.transpose(0, 1)
        return replace(state, hidden=restored, loss=result.loss)

    @staticmethod
    def __validate_input(state: LayerState) -> None:
        if (
            getattr(state, "probabilities", None) is not None
            or getattr(state, "indices", None) is not None
        ):
            raise ValueError(
                "Compressed blocks must compute expert routing on their slot inputs."
            )
        if state.hidden.ndim < 2:
            raise ValueError(
                "Recurrent compression requires a feature-last token sequence."
            )

    @staticmethod
    def __prepare_sequence_batch(
        state: LayerState, batch_first_hidden: Tensor, sequence_first: bool
    ) -> LayerState:
        batch_state = replace(state, hidden=batch_first_hidden)
        for key in ("input_mask", "skip_mask"):
            mask = getattr(state, key, None)
            if sequence_first and mask is not None:
                setattr(batch_state, key, mask.transpose(0, 1))
        if batch_first_hidden.ndim > 3:
            batch_state.hidden = batch_first_hidden.flatten(0, -3)
            last_batch_axis = batch_first_hidden.ndim - 3
            for key in (
                "target_key_padding_mask",
                "key_padding_mask",
                "input_mask",
                "skip_mask",
            ):
                mask = getattr(batch_state, key, None)
                if mask is not None:
                    setattr(batch_state, key, mask.flatten(0, last_batch_axis))
        return batch_state

    def _process_sequences(
        self, block: nn.Module, state: LayerState, sequence_first: bool
    ) -> LayerState:
        unbatched = state.hidden.ndim == 2
        tokens = state.hidden.unsqueeze(0) if unbatched else state.hidden
        batch_size, token_count, _ = tokens.shape
        padding = RecurrentSequenceLayout(state).token_padding_mask()
        if padding is not None and unbatched:
            padding = padding.unsqueeze(0)

        if padding is None and batch_size:
            caller_loss = state.loss
            batch_indices = torch.arange(batch_size, device=tokens.device)
            output, bucket_loss = self._run_bucket(
                block, state, tokens, batch_indices, batch_size, sequence_first
            )
            loss = LayerState.sum_losses(caller_loss, bucket_loss)
        else:
            valid_tokens = (
                ~padding
                if padding is not None
                else tokens.new_ones((batch_size, token_count), dtype=torch.bool)
            )
            output, loss = self.__run_length_buckets(
                block, state, tokens, valid_tokens, sequence_first
            )
        return replace(
            state, hidden=output.squeeze(0) if unbatched else output, loss=loss
        )

    def __run_length_buckets(
        self,
        block: nn.Module,
        state: LayerState,
        tokens: Tensor,
        valid_tokens: Tensor,
        sequence_first: bool,
    ) -> tuple[Tensor, Tensor | None]:
        # A single block call per valid length keeps padding out of both models.
        loss = state.loss
        batch_size = tokens.size(0)
        sequence_lengths = valid_tokens.sum(-1)
        output = tokens.masked_fill(~valid_tokens[..., None], 0)
        bucket_lengths = cast(list[int], sequence_lengths.unique().tolist())
        for length in bucket_lengths:
            if length == 0:
                continue
            batch_indices = (sequence_lengths == length).nonzero(as_tuple=True)[0]
            token_positions = valid_tokens[batch_indices].nonzero(as_tuple=True)[1]
            token_indices = (
                batch_indices[:, None],
                token_positions.reshape(-1, length),
            )
            bucket_tokens = tokens[token_indices]
            bucket_output, bucket_loss = self._run_bucket(
                block,
                state,
                bucket_tokens,
                batch_indices,
                batch_size,
                sequence_first,
            )
            output = output.index_put(token_indices, bucket_output)
            loss = LayerState.sum_losses(loss, bucket_loss)
        return output, loss

    def _run_bucket(
        self,
        block: nn.Module,
        state: LayerState,
        features: Tensor,
        batch: Tensor,
        batch_size: int,
        sequence_first: bool,
    ) -> tuple[Tensor, Tensor | None]:
        slot_count = min(features.size(1), self.max_slots)
        scored = self._score(features)
        logits = scored.hidden[..., :slot_count]
        routing = SoftSlotRouting()
        slots = routing.compress_tokens(features, logits)

        unbatched = state.hidden.ndim == 2
        if unbatched:
            slot_hidden = slots.squeeze(0)
        elif sequence_first:
            slot_hidden = slots.transpose(0, 1)
        else:
            slot_hidden = slots
        slot_state = self._slot_state(
            state, slot_hidden, batch, batch_size, slot_count, sequence_first
        )
        with RecurrentSlotLayout.bind(slot_count, batch_first=not sequence_first):
            result = block(slot_state)
        self.__validate_slot_output(result, slot_hidden)

        if unbatched:
            processed_slots = result.hidden.unsqueeze(0)
        elif sequence_first:
            processed_slots = result.hidden.transpose(0, 1)
        else:
            processed_slots = result.hidden
        restored_tokens = routing.decompress_slots(processed_slots)
        return restored_tokens, LayerState.sum_losses(scored.loss, result.loss)

    @staticmethod
    def __validate_slot_output(result: object, slot_hidden: Tensor) -> None:
        if (
            not isinstance(result, LayerState)
            or not isinstance(result.hidden, Tensor)
            or result.hidden.shape != slot_hidden.shape
        ):
            raise ValueError(
                "A compressed recurrent block must preserve its slot sequence shape."
            )
        if (
            result.hidden.dtype != slot_hidden.dtype
            or result.hidden.device != slot_hidden.device
        ):
            raise ValueError(
                "A compressed recurrent block must preserve hidden dtype and device."
            )
        if getattr(result, "sequence_expansions", ()):
            raise ValueError(
                "Sequence expansion inside a compressed recurrent block has no token mapping."
            )

    def _score(self, features: Tensor) -> LayerState:
        if getattr(self.scorer, "adaptive_cfg", None) is not None:
            with RecurrentSlotLayout.bind(features.size(1)):
                if self._batch_scores:
                    with ForwardSchedule.batched_calls(
                        features.size(0), features.size(1)
                    ):
                        return LayerState.run_tensor_module(self.scorer, features)
                example_scores = [
                    LayerState.run_tensor_module(self.scorer, example)
                    for example in features
                ]
            return LayerState(
                torch.stack([scores.hidden for scores in example_scores]),
                LayerState.sum_losses(*(scores.loss for scores in example_scores)),
            )
        flat_scores = LayerState.run_tensor_module(self.scorer, features.flatten(0, 1))
        return replace(
            flat_scores,
            hidden=flat_scores.hidden.reshape(*features.shape[:2], self.max_slots),
        )

    @classmethod
    def _slot_state(
        cls,
        state: LayerState,
        hidden: Tensor,
        batch: Tensor,
        batch_size: int,
        slot_count: int,
        sequence_first: bool,
    ) -> LayerState:
        updates: dict[str, object] = {
            "hidden": hidden,
            "loss": None,
            "residual_state": None,
            "halting_state": None,
        }
        for name in (
            "attention_mask",
            "target_attention_mask",
            "key_padding_mask",
            "target_key_padding_mask",
        ):
            if hasattr(state, name):
                updates[name] = None
        for key in ("input_mask", "skip_mask"):
            if getattr(state, key, None) is not None:
                updates[key] = torch.ones_like(hidden[..., :1], dtype=torch.bool)
        if hasattr(state, "sequence_expansions"):
            updates.update(sequence_expansions=(), _expansion_position_offset=None)

        encoder_output = getattr(state, "encoder_output", None)
        if encoder_output is not None and encoder_output.ndim == 3:
            updates["encoder_output"] = encoder_output.index_select(
                1 if sequence_first else 0, batch
            )
        encoder_padding = getattr(state, "encoder_padding_mask", None)
        if encoder_padding is not None and encoder_padding.ndim == 2:
            updates["encoder_padding_mask"] = encoder_padding.index_select(0, batch)
        cross_mask = getattr(state, "cross_attention_mask", None)
        if cross_mask is not None:
            updates["cross_attention_mask"] = cls.__slot_cross_attention_mask(
                cross_mask, batch, batch_size, slot_count
            )
        return replace(state, **updates)

    @staticmethod
    def __slot_cross_attention_mask(
        cross_mask: Tensor, batch_indices: Tensor, batch_size: int, slot_count: int
    ) -> Tensor:
        shared_mask = cross_mask[..., :1, :]
        if not torch.equal(cross_mask, shared_mask.expand_as(cross_mask)):
            raise ValueError(
                "Recurrent compression requires shared cross-attention source restrictions across target positions."
            )
        if shared_mask.ndim == 3 and shared_mask.size(0) != 1:
            # Multi-head masks pack batch and head into one axis.
            per_head = shared_mask.reshape(batch_size, -1, 1, shared_mask.size(-1))
            shared_mask = per_head.index_select(0, batch_indices).flatten(0, 1)
        return shared_mask.expand(
            *shared_mask.shape[:-2], slot_count, shared_mask.size(-1)
        )
