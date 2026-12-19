"""Coordinate a compression round trip without owning the wrapped block."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import nullcontext
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    AdaptiveGroupingTraversal,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
)
from emperor.compression._config import CompressionConfig
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    RestorationOptions,
)
from emperor.compression._projection import TokenProjection
from emperor.compression._validation import CompressionValidator
from emperor.config import ConfigBase
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.layers import LayerState

    _Block = Callable[[LayerState], LayerState]


class Compression(Module, ABC):
    """Call the wrapped model in a shorter space and restore the caller's state."""

    VALIDATOR = CompressionValidator

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__()
        self.cfg = self._override_config(config, overrides)
        self.VALIDATOR.validate(self.cfg)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.max_slots = cast(int, self.cfg.max_slots)
        self.axis = self.cfg.axis or CompressionAxisOptions.SEQUENCE
        self.option = self.cfg.option or CompressionOptions.SOFT_SLOT
        self.restoration_option = (
            self.cfg.restoration_option or RestorationOptions.DECOMPRESS
        )
        self.__fixed_length = (
            self.cfg.sequence_length if self.cfg.requires_fixed_sequence else None
        )
        self._projection = TokenProjection(
            channels=self.input_dim,
            sequence=self.axis is CompressionAxisOptions.SEQUENCE,
            shared=bool(self.cfg.share_parameters_flag),
        )
        self.generator_model: nn.Module | None = None
        self.generator_gate: nn.Parameter | None = None
        self.__grouped_inputs: tuple[ConfigBase, ...] | None = None

    def _prepare_generator(self) -> ConfigBase | None:
        """Bind the suffix width before either direction allocates parameters."""
        assert self.cfg.sequence_length is not None
        self.__suffix_length = self.cfg.sequence_length - self.max_slots
        if self.__suffix_length == 0:
            return None
        return self._projection.prepare(
            self.cfg.generator_model_config, self.max_slots, self.__suffix_length
        )

    def _build_generator(self, config: ConfigBase | None) -> None:
        if config is None:
            return
        self.generator_model = config.build()
        self.__batch_generator = self._projection.can_batch(self.generator_model)
        if self.cfg.generator_gate_flag:
            self.generator_gate = nn.Parameter(torch.tensor(0.01))

    def __restore_sequence(
        self, processed: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        if self.restoration_option is RestorationOptions.DECOMPRESS:
            return self._decompress(processed, context, state_type)
        if self.generator_model is None:
            return processed, None
        suffix, loss = self._projection.project(
            self.generator_model,
            processed,
            self.__suffix_length,
            state_type,
            self.__batch_generator,
        )
        if self.generator_gate is not None:
            suffix = suffix * self.generator_gate
        return torch.cat((processed, suffix), dim=1), loss

    @abstractmethod
    def _compress(
        self, hidden: Tensor, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None, object]:
        """Return the compressed tensor, optional loss and call-local routing context."""

    @abstractmethod
    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        """Restore the compressed axis after running the block."""

    def configure_block(
        self, config: ConfigBase, *, include_row_groups: bool = False
    ) -> ConfigBase:
        if not any(AdaptiveGroupingTraversal(config, root="compression").configs()):
            if not include_row_groups and self.__grouped_inputs is None:
                self.__grouped_inputs = ()
            return config

        resolved = deepcopy(config)
        if not include_row_groups:
            # One compressor can serve several transitions, including both
            # clocks of a hierarchical recurrent model.
            direct = self.VALIDATOR.direct_groupings(resolved)
            self.__grouped_inputs = (self.__grouped_inputs or ()) + direct
            if self.axis is CompressionAxisOptions.FEATURE:
                return resolved

        for _, child in AdaptiveGroupingTraversal(
            resolved, root="compressed block"
        ).configs():
            augmentation = cast("AdaptiveParameterAugmentationConfig", child)
            grouping = augmentation.grouping_config
            assert grouping is not None and grouping.scope is not None
            if include_row_groups or grouping.scope.name == "SEQUENCE":
                augmentation.grouping_config = grouping.for_recurrent_slots()
        return resolved

    def __validate_grouped_inputs(
        self, block: _Block, sequence_length: int, *, batch_first: bool
    ) -> None:
        direct = self.__grouped_inputs
        if direct is None:
            # A public compressor can also wrap a previously built model.
            direct = self.VALIDATOR.direct_groupings(getattr(block, "cfg", None))
        if direct:
            AdaptiveGroupingTraversal(
                direct, root="compressed block"
            ).validate_sequence_input(
                sequence_length=sequence_length,
                input_order="BATCH_FIRST" if batch_first else "SEQUENCE_FIRST",
            )

    def forward(
        self, block: _Block, state: LayerState, *, complete_prefix: bool = False
    ) -> LayerState:
        self.VALIDATOR.validate_input(state, self.input_dim, self.axis)
        if self.axis is CompressionAxisOptions.FEATURE:
            return self.__process_features(block, state)

        # A Layer passes its model-processing method. Stacks and transitions
        # pass their registered child module directly.
        owner = (
            block if isinstance(block, nn.Module) else getattr(block, "__self__", None)
        )
        if not isinstance(owner, nn.Module):
            raise TypeError("Compression expects a module or one of its bound methods.")
        batch_first, implicit_causal = RecurrentSequenceLayout.block_layout(
            owner, state.hidden
        )
        self.__check_fixed_sequence(owner, state, batch_first, implicit_causal)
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

    def __check_fixed_sequence(
        self,
        owner: nn.Module,
        state: LayerState,
        batch_first: bool,
        implicit_causal: bool,
    ) -> None:
        # Check the caller layout before SoftSlot can consume masks, create
        # prefixes or gather padding buckets around an inner fixed-length map.
        length = self.__fixed_length
        error = self.VALIDATOR.fixed_sequence_error(state, batch_first, implicit_causal)
        if error is not None and (
            length is not None
            or any(
                isinstance(child, Compression) and child.__fixed_length is not None
                for child in owner.modules()
            )
        ):
            raise ValueError(error)
        if length is not None and state.hidden.size(-2) != length:
            raise ValueError(
                f"Fixed sequence expected sequence_length={length}, "
                f"got {state.hidden.size(-2)}."
            )

    def __process_features(self, block: _Block, state: LayerState) -> LayerState:
        if state.hidden.numel() == 0:
            return state
        slots, compression_loss, context = self._compress(state.hidden, type(state))
        # FEATURE preserves each row. Shallow copies retain a sampler's
        # skip_mask, including one attached dynamically to a LayerState.
        inner = copy(state)
        inner.hidden = slots
        inner.loss = inner.residual_state = inner.halting_state = None
        layout = (
            RecurrentSlotLayout.bind(slots.size(-2), batch_first=True)
            if slots.ndim >= 3
            else nullcontext()
        )
        with layout:
            self.__validate_grouped_inputs(
                block, slots.size(-2) if slots.ndim >= 3 else 1, batch_first=True
            )
            result = block(inner)
        self.VALIDATOR.validate_block_output(result, slots)
        hidden, decompression_loss = self._decompress(
            result.hidden, context, type(state)
        )
        loss = state.sum_losses(
            state.loss, compression_loss, result.loss, decompression_loss
        )
        restored = copy(result)
        restored.hidden = hidden
        restored.loss = loss
        restored.residual_state = state.residual_state
        restored.halting_state = state.halting_state
        return restored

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
        self, block: _Block, state: LayerState, sequence_first: bool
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
                block, state, tokens, batch_indices, sequence_first
            )
            loss = state.sum_losses(caller_loss, bucket_loss)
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
        block: _Block,
        state: LayerState,
        tokens: Tensor,
        valid_tokens: Tensor,
        sequence_first: bool,
    ) -> tuple[Tensor, Tensor | None]:
        # A single block call per valid length keeps padding out of both models.
        loss = state.loss
        sequence_lengths = valid_tokens.sum(-1)
        output = tokens.masked_fill(~valid_tokens[..., None], 0)
        bucket_lengths = sorted({int(length) for length in sequence_lengths.cpu()})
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
                sequence_first,
            )
            output = output.index_put(token_indices, bucket_output)
            loss = state.sum_losses(loss, bucket_loss)
        return output, loss

    def _run_bucket(
        self,
        block: _Block,
        state: LayerState,
        features: Tensor,
        batch: Tensor,
        sequence_first: bool,
    ) -> tuple[Tensor, Tensor | None]:
        slots, compression_loss, context = self._compress(features, type(state))
        slot_count = slots.size(1)
        unbatched = state.hidden.ndim == 2
        if unbatched:
            slot_hidden = slots.squeeze(0)
        elif sequence_first:
            slot_hidden = slots.transpose(0, 1)
        else:
            slot_hidden = slots
        slot_state = self._slot_state(
            state, slot_hidden, batch, slot_count, sequence_first
        )
        with RecurrentSlotLayout.bind(slot_count, batch_first=not sequence_first):
            self.__validate_grouped_inputs(
                block, slot_count, batch_first=not sequence_first
            )
            result = block(slot_state)
        self.VALIDATOR.validate_block_output(result, slot_hidden)

        if unbatched:
            processed_slots = result.hidden.unsqueeze(0)
        elif sequence_first:
            processed_slots = result.hidden.transpose(0, 1)
        else:
            processed_slots = result.hidden
        restored_tokens, restoration_loss = self.__restore_sequence(
            processed_slots, context, type(state)
        )
        return restored_tokens, state.sum_losses(
            compression_loss, result.loss, restoration_loss
        )

    @classmethod
    def _slot_state(
        cls,
        state: LayerState,
        hidden: Tensor,
        batch: Tensor,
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
            batch_size = state.hidden.size(0) if state.hidden.ndim == 3 else 1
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
