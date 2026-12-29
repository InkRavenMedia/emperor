from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

import torch
from torch import Tensor, nn

from emperor._validation import (
    AdaptiveGroupingTraversal,
    DistributedForward,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
)
from emperor.compression._config import CompressionConfig
from emperor.compression._methods import CompressionMethodConfig
from emperor.compression._options import (
    CompressionAxisOptions,
    RestorationOptions,
)
from emperor.compression._projection import RowProjection, TokenProjection
from emperor.compression._validation import CompressionValidator
from emperor.config import ConfigBase
from emperor.nn import ForwardSchedule, Module
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.layers import LayerState

    _Block = Callable[[LayerState], LayerState]
    _Groups = tuple[
        list[tuple[int, Tensor]], Callable[[], AbstractContextManager[None]]
    ]

    class _CountVector(Protocol):
        def tolist(self) -> list[int]: ...


@dataclass(frozen=True)
class OutputQueries:
    original: Tensor
    positions: Tensor | None = None


class Compression(Module, ABC):
    supervision_site = "COMPRESSION"
    VALIDATOR = CompressionValidator
    METHOD_CONFIG: ClassVar[type[CompressionMethodConfig] | None] = None
    owns_internal_sequence_layout = True
    stable_slots = False
    _lengths: ClassVar[ContextVar[list[tuple[int, int, int]] | None]] = ContextVar(
        "compression_lengths", default=None
    )

    @classmethod
    @contextmanager
    def capture_lengths(cls) -> Generator[list[tuple[int, int, int]], None, None]:
        """Collect actual input, processing and restored lengths per valid-length bucket."""
        lengths: list[tuple[int, int, int]] = []
        token = cls._lengths.set(lengths)
        try:
            yield lengths
        finally:
            cls._lengths.reset(token)

    @classmethod
    def bind_expanding_sequence(cls, owner: nn.Module) -> None:
        """Keep learned soft slots stable even for prefixes shorter than the slot bank."""
        for child in owner.modules():
            if isinstance(child, cls) and child.axis is CompressionAxisOptions.SEQUENCE:
                child.stable_slots = True

    def _active_slots(self, length: int) -> int:
        return self.slot_budget if self.stable_slots else min(length, self.slot_budget)

    def __init__(
        self, config: CompressionConfig, overrides: CompressionConfig | None = None
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_overrides(config, overrides)
        self.cfg = deepcopy(self._override_config(config, overrides))
        self.VALIDATOR.validate(self.cfg, implementation=type(self))
        self.input_dim = cast(int, self.cfg.input_dim)
        self.max_slots = cast(int, self.cfg.max_slots)
        self.axis = self.cfg.axis or CompressionAxisOptions.SEQUENCE
        self.option = self.cfg.selected_option
        self.restoration_option = (
            self.cfg.restoration_option or RestorationOptions.DECOMPRESS
        )
        self.__fixed_length = (
            self.cfg.sequence_length if self.cfg.requires_fixed_sequence else None
        )
        if self.cfg.patch_layout is not None:
            self.__fixed_length = self.cfg.patch_layout.length
        self.use_native_decoder = self.cfg.use_native_decoder
        self.feature_width = self.cfg.feature_width
        self.slot_budget = self.cfg.slot_budget
        self._projection = TokenProjection(
            channels=self.input_dim,
            sequence=self.axis is CompressionAxisOptions.SEQUENCE,
            shared=bool(self.cfg.share_parameters_flag),
        )
        self.generator_model: nn.Module | None = None
        self.generator_gate: nn.Parameter | None = None
        self.__grouped_inputs: tuple[ConfigBase, ...] | None = None
        self.decoder: nn.Module | None = None
        if self.METHOD_CONFIG is not None:
            generator = None
            if self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
                generator = self._prepare_generator()
                self._projection.bind_channel_sharing(generator)
            self._build_restoration(generator)

    def _prepare_generator(self) -> ConfigBase | None:
        assert self.cfg.sequence_length is not None
        self.__suffix_length = self.cfg.sequence_length - self.max_slots
        if self.__suffix_length == 0:
            return None
        return self._projection.prepare(
            self.cfg.generator_model_config, self.max_slots, self.__suffix_length
        )

    @staticmethod
    def _temperature(value: float, scores: Tensor) -> float:
        dtype = torch.promote_types(scores.dtype, torch.float32)
        device = scores.device.type
        if scores.dtype == torch.float16 or (
            scores.dtype != torch.float64
            and torch.is_autocast_enabled(device)
            and torch.get_autocast_dtype(device) == torch.float16
        ):
            dtype = torch.float16
        return max(value, torch.finfo(dtype).eps)

    def _build_restoration(self, generator: ConfigBase | None) -> None:
        decoder = self.cfg.resolved_decoder()
        if decoder is not None:
            self.decoder = decoder.build()
        if generator is None:
            return
        self.generator_model = generator.build()
        self.__batch_generator = self._projection.can_batch(self.generator_model)
        if self.cfg.generator_gate_flag:
            self.generator_gate = nn.Parameter(torch.tensor(0.01))

    def __restore_sequence(
        self,
        original: Tensor,
        processed: Tensor,
        context: object,
        positions: Tensor | None,
        state_type: type[LayerState],
    ) -> tuple[Tensor, Tensor | None]:
        if self.decoder is not None and not self.use_native_decoder:
            return self.decoder(original, processed, positions, state_type)
        if self.restoration_option is RestorationOptions.DECOMPRESS:
            if positions is not None and isinstance(context, OutputQueries):
                context = replace(context, positions=positions)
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
        pass

    @abstractmethod
    def _decompress(
        self, hidden: Tensor, context: object, state_type: type[LayerState]
    ) -> tuple[Tensor, Tensor | None]:
        pass

    def configure_block(
        self, config: ConfigBase, *, include_row_groups: bool = False
    ) -> ConfigBase:
        if not any(AdaptiveGroupingTraversal(config, root="compression").configs()):
            if not include_row_groups and self.__grouped_inputs is None:
                self.__grouped_inputs = ()
            return config

        resolved = deepcopy(config)
        if not include_row_groups:
            direct = self.__direct_groupings(resolved)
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

    @classmethod
    def __direct_groupings(cls, config: object) -> tuple[ConfigBase, ...]:
        visits = AdaptiveGroupingTraversal(config, root="compressed block").visits()
        direct: list[ConfigBase] = []
        for visit in visits:
            cls.VALIDATOR.validate_grouping_scope(visit)
            if not visit.row_scope:
                direct.append(visit.config)
        return tuple(direct)

    def __block_groupings(self, block: _Block) -> tuple[ConfigBase, ...]:
        if self.__grouped_inputs is not None:
            return self.__grouped_inputs
        return self.__direct_groupings(getattr(block, "cfg", None))

    def forward(
        self, block: _Block, state: LayerState, *, complete_prefix: bool = False
    ) -> LayerState:
        self.VALIDATOR.validate_input(state, self.input_dim, self.axis)
        scope = SupervisionContext.current()
        if scope is not None and scope.bypass:
            return block(state)
        owner = (
            block if isinstance(block, nn.Module) else getattr(block, "__self__", None)
        )
        DistributedForward.check_modules(self.__conditional_modules(block, owner))
        if self.axis is CompressionAxisOptions.FEATURE:
            return self.__process_features(block, state)

        self.VALIDATOR.validate_block_owner(owner)
        owner = cast(nn.Module, owner)
        batch_first, implicit_causal = RecurrentSequenceLayout.block_layout(
            owner, state.hidden
        )
        self.VALIDATOR.validate_fixed_sequence(
            self, owner, state, batch_first, implicit_causal, self.__fixed_length
        )
        sequence_first = not batch_first and state.hidden.ndim >= 3
        self.VALIDATOR.validate_sequence_first_rank(state, sequence_first)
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

    def __conditional_modules(
        self, block: _Block, owner: object
    ) -> Iterable[nn.Module]:
        yield from self.modules()
        if not isinstance(owner, nn.Module):
            return
        resolve = getattr(type(owner), "compressed_block_module", None)
        target = owner
        if block is not owner and callable(resolve):
            target = cast(nn.Module, resolve(owner, block))
        yield from target.modules()

    @staticmethod
    def contains_fixed_sequence(owner: nn.Module) -> bool:
        return any(
            isinstance(child, Compression) and child.__fixed_length is not None
            for child in owner.modules()
        )

    def __process_features(self, block: _Block, state: LayerState) -> LayerState:
        if state.hidden.numel() == 0:
            return state
        sequence_first = (
            state.hidden.ndim >= 3
            and RecurrentSlotLayout.current_batch_first() is False
        )
        features = state.hidden.transpose(0, 1) if sequence_first else state.hidden
        slots, compression_loss, context = self._compress(features, type(state))
        inner = copy(state)
        inner.hidden = slots.transpose(0, 1) if sequence_first else slots
        inner.loss = inner.residual_state = inner.halting_state = None
        layout = (
            RecurrentSlotLayout.bind(
                slots.size(-2),
                batch_first=not sequence_first,
                position_ids=RecurrentSlotLayout.current_positions(),
            )
            if slots.ndim >= 3
            else nullcontext()
        )
        with layout:
            self.VALIDATOR.validate_grouped_inputs(
                self.__block_groupings(block),
                slots.size(-2) if slots.ndim >= 3 else 1,
                batch_first=not sequence_first,
            )
            block_input = inner.hidden
            result = block(inner)
        self.VALIDATOR.validate_block_output(result, block_input)
        hidden, decompression_loss = self._decompress(
            result.hidden.transpose(0, 1) if sequence_first else result.hidden,
            context,
            type(state),
        )
        loss = state.sum_losses(
            state.loss, compression_loss, result.loss, decompression_loss
        )
        restored = copy(result)
        restored.hidden = hidden.transpose(0, 1) if sequence_first else hidden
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
        positions = RecurrentSlotLayout.current_positions()
        if positions is not None:
            positions = positions[..., :token_count].reshape(batch_size, token_count)
        padding = RecurrentSequenceLayout(state).token_padding_mask()
        if padding is not None and unbatched:
            padding = padding.unsqueeze(0)

        scope = SupervisionContext.current()
        if scope is not None and scope.bypass_views and batch_size:
            bypass = torch.isin(
                scope.rows // scope.batch_size,
                scope.rows.new_tensor(scope.bypass_views),
            )
            if bypass.all():
                return block(state)
            if bypass.any():
                return self.__paired_sequences(
                    block, state, sequence_first, scope, bypass, positions
                )
        if padding is None and batch_size:
            caller_loss = state.loss
            batch_indices = torch.arange(batch_size, device=tokens.device)
            output, bucket_loss = self._run_bucket(
                block, state, tokens, batch_indices, sequence_first, positions
            )
            loss = state.sum_losses(caller_loss, bucket_loss)
        else:
            valid_tokens = (
                ~padding
                if padding is not None
                else tokens.new_ones((batch_size, token_count), dtype=torch.bool)
            )
            output, loss = self.__run_length_buckets(
                block, state, tokens, valid_tokens, sequence_first, positions
            )
        return replace(
            state, hidden=output.squeeze(0) if unbatched else output, loss=loss
        )

    def __paired_sequences(
        self,
        block: _Block,
        state: LayerState,
        sequence_first: bool,
        scope: SupervisionContext,
        bypass: Tensor,
        positions: Tensor | None,
    ) -> LayerState:
        """Pad compressed rows for a shared block, then restore only those rows."""

        rows = (~bypass).nonzero().flatten()
        tokens = state.hidden
        size, length, _ = tokens.shape
        original_width = (
            scope.slot_dimensions[1] if scope.slot_dimensions is not None else length
        )
        features = tokens[rows, :original_width]
        with scope.select_rows(rows, scope.visit):
            slots, compression_loss, context = self._compress(features, type(state))
        width = slots.size(1)
        counts = getattr(context, "counts", None)
        if not isinstance(counts, Tensor):
            counts = rows.new_full(rows.shape, width)
        lengths = rows.new_full((size,), length).index_copy(0, rows, counts)
        padding = torch.arange(length, device=rows.device)[None, :] >= lengths[:, None]
        padded = torch.nn.functional.pad(slots, (0, 0, 0, length - width))
        hidden = tokens.index_copy(0, rows, padded)
        if sequence_first:
            hidden = hidden.transpose(0, 1)
        batch = torch.arange(size, device=rows.device)
        inner = self._slot_state(state, hidden, batch, length, sequence_first)
        inner = inner.with_key_padding(padding)
        with (
            scope.padded_slots(length, width),
            RecurrentSlotLayout.bind(length, batch_first=not sequence_first),
        ):
            assert scope.run_slots is not None
            processed = scope.run_slots(self, block, inner, batch, sequence_first)
        output = (
            processed.hidden.transpose(0, 1) if sequence_first else processed.hidden
        )
        with scope.select_rows(rows, scope.visit):
            restored, restoration_loss = self.__restore_sequence(
                features,
                output[rows, :width],
                context,
                None if positions is None else positions[rows, :original_width],
                type(state),
            )
        return replace(
            state,
            hidden=output.index_copy(
                0,
                rows,
                torch.nn.functional.pad(restored, (0, 0, 0, length - original_width)),
            ),
            loss=state.sum_losses(
                state.loss, compression_loss, processed.loss, restoration_loss
            ),
        )

    def _per_image_models(self) -> Iterable[nn.Module]:
        if self.generator_model is not None:
            yield self.generator_model
        for module in self.modules():
            if isinstance(module, RowProjection):
                yield module

    @contextmanager
    def _count_groups(
        self, block: _Block, counts: list[int], device: torch.device
    ) -> Generator[_Groups, None, None]:
        if len(set(counts)) < 2:
            yield self._batches_by_count(counts, device, ordered=False), nullcontext
            return
        owner = (
            block if isinstance(block, nn.Module) else getattr(block, "__self__", None)
        )
        compressors = [
            compressor
            for compressor in self.__conditional_modules(block, owner)
            if isinstance(compressor, Compression)
        ]
        if all(
            compressor.METHOD_CONFIG is None and compressor.decoder is None
            for compressor in compressors
        ):
            yield self._batches_by_count(counts, device, ordered=False), nullcontext
            return
        ordered: frozenset[nn.Module] = frozenset()
        if ForwardSchedule.advances_per_call():
            ordered = frozenset(
                child
                for compressor in compressors
                for model in compressor._per_image_models()
                for child in model.modules()
                if child.training
                and isinstance(getattr(child, "schedule", None), ForwardSchedule)
            )
        batches = self._batches_by_count(counts, device, ordered=bool(ordered))
        with ForwardSchedule.grouped_calls(ordered=ordered) as group:
            yield batches, group

    @staticmethod
    def _count_values(counts: Tensor) -> list[int]:
        return cast("_CountVector", counts).tolist()

    @staticmethod
    def _batches_by_count(
        counts: list[int], device: torch.device, *, ordered: bool
    ) -> list[tuple[int, Tensor]]:
        pairs = [(size, row) for row, size in enumerate(counts) if size]
        if not pairs:
            return []
        if not ordered:
            pairs.sort()
        sizes: list[int] = []
        lengths: list[int] = []
        for size, entries in groupby(pairs, key=itemgetter(0)):
            sizes.append(size)
            lengths.append(sum(1 for _ in entries))
        rows = torch.tensor([row for _, row in pairs], device=device)
        return list(zip(sizes, rows.split_with_sizes(lengths), strict=True))

    def __run_length_buckets(
        self,
        block: _Block,
        state: LayerState,
        tokens: Tensor,
        valid_tokens: Tensor,
        sequence_first: bool,
        positions: Tensor | None,
    ) -> tuple[Tensor, Tensor | None]:
        loss = state.loss
        lengths = self._count_values(valid_tokens.sum(-1))
        output = tokens.masked_fill(~valid_tokens[..., None], 0)
        with self._count_groups(block, lengths, tokens.device) as (batches, group):
            for length, batch_indices in batches:
                token_positions = valid_tokens[batch_indices].nonzero(as_tuple=True)[1]
                token_indices = (
                    batch_indices[:, None],
                    token_positions.reshape(-1, length),
                )
                with group():
                    bucket_output, bucket_loss = self._run_bucket(
                        block,
                        state,
                        tokens[token_indices],
                        batch_indices,
                        sequence_first,
                        positions=token_indices[1]
                        if positions is None
                        else positions[token_indices],
                    )
                output.index_put_(token_indices, bucket_output)
                loss = state.sum_losses(loss, bucket_loss)
        return output, loss

    def _run_bucket(
        self,
        block: _Block,
        state: LayerState,
        features: Tensor,
        batch: Tensor,
        sequence_first: bool,
        positions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        slots, compression_loss, context = self._compress(features, type(state))
        return self._run_slots(
            block,
            state,
            features,
            batch,
            sequence_first,
            slots,
            context,
            positions,
            compression_loss,
        )

    def _run_slots(
        self,
        block: _Block,
        state: LayerState,
        features: Tensor,
        batch: Tensor,
        sequence_first: bool,
        slots: Tensor,
        context: object,
        positions: Tensor | None,
        compression_loss: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        slot_count = slots.size(1)
        self.VALIDATOR.validate_decoder_capacity(self, features.size(1), slot_count)
        unbatched = state.hidden.ndim == 2
        slot_hidden = slots.squeeze(0) if unbatched else slots
        if sequence_first:
            slot_hidden = slots.transpose(0, 1)
        slot_state = self._slot_state(
            state, slot_hidden, batch, slot_count, sequence_first
        )
        with RecurrentSlotLayout.bind(slot_count, batch_first=not sequence_first):
            self.VALIDATOR.validate_grouped_inputs(
                self.__block_groupings(block),
                slot_count,
                batch_first=not sequence_first,
            )
            scope = SupervisionContext.current()
            if scope is not None and scope.run_slots is not None:
                result = scope.run_slots(self, block, slot_state, batch, sequence_first)
            else:
                result = block(slot_state)
        self.VALIDATOR.validate_block_output(result, slot_hidden)

        processed_slots = result.hidden.unsqueeze(0) if unbatched else result.hidden
        if sequence_first:
            processed_slots = result.hidden.transpose(0, 1)
        restored_tokens, restoration_loss = self.__restore_sequence(
            features, processed_slots, context, positions, type(state)
        )
        lengths = self._lengths.get()
        if lengths is not None:
            lengths.append((features.size(1), slot_count, restored_tokens.size(1)))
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

    @classmethod
    def __slot_cross_attention_mask(
        cls, cross_mask: Tensor, batch_indices: Tensor, batch_size: int, slot_count: int
    ) -> Tensor:
        shared_mask = cross_mask[..., :1, :]
        cls.VALIDATOR.validate_shared_cross_attention_mask(cross_mask, shared_mask)
        if shared_mask.ndim == 3 and shared_mask.size(0) != 1:
            per_head = shared_mask.reshape(batch_size, -1, 1, shared_mask.size(-1))
            shared_mask = per_head.index_select(0, batch_indices).flatten(0, 1)
        return shared_mask.expand(
            *shared_mask.shape[:-2], slot_count, shared_mask.size(-1)
        )
