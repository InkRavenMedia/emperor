from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Self, cast

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.transformer.sequence_expansion._config import (
    ExpansionOwner,
    ExpansionPolicy,
)
from emperor.transformer.sequence_expansion._layout import ExpandedTokenLayout
from emperor.transformer.sequence_expansion._validation.state import (
    SequenceExpansionStateValidator,
)


@dataclass(frozen=True)
class SequenceExpansionRecord:
    input_padding_mask: Tensor
    selected_counts: Tensor
    count_logits: Tensor
    selected_probabilities: Tensor
    position_ids: Tensor
    owner: ExpansionOwner = ExpansionOwner.LAYER
    event: int = 1
    capacity: Tensor | None = None
    proposed_counts: Tensor | None = None
    explored: bool = False
    minimum: int = 1
    prior_counts: Tensor | None = None

    @property
    def stopped(self) -> Tensor:
        if self.minimum or self.capacity is None or self.explored:
            return torch.zeros_like(self.selected_counts, dtype=torch.bool)
        return (self.selected_counts == 0) & (self.capacity > 0)

    @property
    def generated_mask(self) -> Tensor:
        return self.position_ids >= 0

    @property
    def token_indices(self) -> Tensor:
        input_counts = (~self.input_padding_mask).sum(1)
        offsets = torch.arange(self.position_ids.size(1), device=input_counts.device)
        indices = input_counts.unsqueeze(1) + offsets.unsqueeze(0)
        return indices.masked_fill(~self.generated_mask, -1)

    @property
    def output_length(self) -> int:
        output_counts = (~self.input_padding_mask).sum(1) + self.selected_counts
        return int(output_counts.max().item())

    def gather_generated(self, hidden: Tensor) -> Tensor:
        indices = self.token_indices.clamp_min(0).unsqueeze(-1)
        generated = hidden.gather(1, indices.expand(-1, -1, hidden.size(2)))
        return generated.masked_fill(~self.generated_mask.unsqueeze(-1), 0)


@dataclass(frozen=True)
class SequenceExpansionResult:
    hidden: Tensor
    key_padding_mask: Tensor
    expansion: SequenceExpansionRecord
    loss: Tensor | None = None


@dataclass
class SequenceExpansionState(LayerState, ABC):
    VALIDATOR = SequenceExpansionStateValidator

    sequence_expansions: tuple["SequenceExpansionRecord", ...] = field(
        default=(), kw_only=True
    )
    _expansion_position_offset: Tensor | None = field(
        default=None, kw_only=True, repr=False
    )

    compression_lengths: tuple[tuple[int, int, int], ...] = field(
        default=(), kw_only=True
    )
    _prior_stopped: Tensor | None = field(default=None, kw_only=True, repr=False)
    _prior_counts: Tensor | None = field(default=None, kw_only=True, repr=False)
    _prior_exploration: bool | None = field(default=None, kw_only=True, repr=False)
    expansion_events: tuple[tuple[ExpansionOwner, int, str], ...] = field(
        default=(), kw_only=True
    )

    @property
    def generated_counts(self) -> Tensor:
        counts = self.hidden.new_zeros(self.hidden.size(0), dtype=torch.long)
        for record in self.sequence_expansions:
            counts = counts + record.selected_counts
        return counts

    @property
    def spent(self) -> Tensor:
        counts = self.generated_counts
        return counts if self._prior_counts is None else counts + self._prior_counts

    @property
    def exploration(self) -> bool | None:
        if self.sequence_expansions:
            return self.sequence_expansions[0].explored
        return self._prior_exploration

    @property
    def stopped(self) -> Tensor:
        stopped = self._prior_stopped
        if stopped is None:
            stopped = torch.zeros(
                self.hidden.size(0), device=self.hidden.device, dtype=torch.bool
            )
        for record in self.sequence_expansions:
            stopped = stopped | record.stopped
        return stopped

    @property
    def logical_lengths(self) -> Tensor:
        if self.expansion_position_offset is not None:
            return self.expansion_position_offset
        return (~self.resolve_expansion_padding_mask()).sum(1)

    def remaining_capacity(self, policy: ExpansionPolicy, maximum: int) -> Tensor:
        return policy.capacity(self.logical_lengths, self.spent, maximum).masked_fill(
            self.stopped, 0
        )

    @property
    def original_indices(self) -> Tensor:
        """Map each observed input column to its current row, with -1 for padding."""
        if not self.sequence_expansions:
            padding = self.resolve_expansion_padding_mask()
            indices = torch.arange(padding.size(1), device=padding.device).expand_as(
                padding
            )
        else:
            padding = self.sequence_expansions[0].input_padding_mask
            indices = (~padding).long().cumsum(1) - 1
        return indices.masked_fill(padding, -1)

    @property
    def generated_indices(self) -> Tensor:
        counts = self.generated_counts
        offsets = torch.arange(int(counts.max().item()), device=counts.device)
        original = (~self.resolve_expansion_padding_mask()).sum(1) - counts
        return (original[:, None] + offsets).masked_fill(offsets >= counts[:, None], -1)

    @property
    def birth_events(self) -> Tensor:
        padding = self.resolve_expansion_padding_mask()
        events = padding.long().neg()
        for record in self.sequence_expansions:
            rows, tokens = record.generated_mask.nonzero(as_tuple=True)
            events[rows, record.token_indices[rows, tokens]] = record.event
        return events

    def gather_generated_tokens(self, hidden: Tensor) -> Tensor:
        indices = self.generated_indices
        gathered = hidden.gather(
            1, indices.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        )
        return gathered.masked_fill((indices < 0).unsqueeze(-1), 0)

    @property
    @abstractmethod
    def expansion_padding_mask(self) -> Tensor | None:
        pass

    @expansion_padding_mask.setter
    @abstractmethod
    def expansion_padding_mask(self, value: Tensor | None) -> None:
        pass

    @property
    def expansion_context(self) -> dict[str, tuple[SequenceExpansionRecord, ...]]:
        if self.sequence_expansions:
            return {"sequence_expansions": self.sequence_expansions}
        return {}

    @property
    def expansion_position_offset(self) -> Tensor | None:
        return self._expansion_position_offset

    def apply_expansion(self, result: SequenceExpansionResult) -> None:
        if self._expansion_position_offset is not None:
            self._expansion_position_offset = (
                self._expansion_position_offset + result.expansion.selected_counts
            )
        self.resize_expansion_masks(result.hidden.size(1))
        self.hidden = result.hidden
        self.expansion_padding_mask = result.key_padding_mask
        self.sequence_expansions = (*self.sequence_expansions, result.expansion)
        self.align_history(self.residual_state, result.expansion.input_padding_mask)

    def grew_since(self, source: LayerState) -> bool:
        return len(self.sequence_expansions) > len(
            self.__matching_state(source).sequence_expansions
        )

    def align_residual_history(self, history: object, source: LayerState) -> None:
        if history is not None and self.grew_since(source):
            self.align_history(
                history, self.__matching_state(source).resolve_expansion_padding_mask()
            )

    def align_history(self, history: object, source_padding: Tensor) -> None:
        align = getattr(history, "align_layout", None)
        if callable(align):
            align(source_padding, self.resolve_expansion_padding_mask())

    def gather_input_tokens(self, hidden: Tensor) -> Tensor:
        if not self.sequence_expansions:
            return hidden
        mapping = self.original_indices
        original_padding = mapping < 0
        original_indices = mapping.clamp_min(0)
        original_hidden = hidden.gather(
            1, original_indices.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        )
        return original_hidden.masked_fill(original_padding.unsqueeze(-1), 0)

    def align_recurrent_hidden(
        self,
        hidden: Tensor,
        *,
        initial: Tensor | None = None,
        source_state: LayerState | None = None,
    ) -> Tensor:
        if not self.sequence_expansions and not (
            isinstance(source_state, SequenceExpansionState)
            and source_state.sequence_expansions
        ):
            return super().align_recurrent_hidden(
                hidden, initial=initial, source_state=source_state
            )
        if source_state is None:
            source_padding = self.sequence_expansions[-1].input_padding_mask
            self.VALIDATOR.validate_alignment_source_shape(source_padding, hidden)
        else:
            source = self.__matching_state(source_state)
            source_padding = source.resolve_expansion_padding_mask()
        layout = ExpandedTokenLayout(hidden, source_padding)
        return layout.align_to(self.resolve_expansion_padding_mask(), initial=initial)

    def __matching_state(self, state: LayerState) -> Self:
        self.VALIDATOR.validate_matching_state(self, state)
        return cast(Self, state)

    def resolve_expansion_padding_mask(self) -> Tensor:
        padding = self.expansion_padding_mask
        if padding is None:
            return torch.zeros(
                self.hidden.shape[:2], dtype=torch.bool, device=self.hidden.device
            )
        return padding if padding.dtype == torch.bool else padding.isneginf()

    def _commit_expansion_context(self, context: LayerState) -> Self:
        context = self.__matching_state(context)
        self.expansion_padding_mask = context.expansion_padding_mask
        self.sequence_expansions = context.sequence_expansions
        self.expansion_events = context.expansion_events
        self._prior_counts = context._prior_counts
        self._prior_stopped = context._prior_stopped
        self._prior_exploration = context._prior_exploration
        self._expansion_position_offset = context._expansion_position_offset
        return context

    def detach_recurrent_context(self) -> Self:
        return replace(
            self,
            sequence_expansions=tuple(
                replace(
                    record,
                    count_logits=record.count_logits.detach(),
                    selected_probabilities=record.selected_probabilities.detach(),
                )
                for record in self.sequence_expansions
            ),
        )

    def select_recurrent_tokens(self, selected: LayerState) -> Self:
        selected = self.__matching_state(selected)
        if self.hidden.ndim != 3:
            return selected
        valid_counts = self.logical_lengths
        return replace(
            selected,
            sequence_expansions=(),
            _expansion_position_offset=valid_counts,
            _prior_counts=self.spent,
            _prior_exploration=self.exploration,
            _prior_stopped=self.stopped,
            expansion_events=(),
        )

    def merge_recurrent_tokens(
        self, selected: LayerState, hidden: Tensor
    ) -> LayerState:
        selected = self.__matching_state(selected)
        if not selected.sequence_expansions:
            return replace(
                self,
                hidden=hidden,
                loss=selected.loss,
                expansion_events=self.expansion_events + selected.expansion_events,
            )
        base_padding_mask = self.resolve_expansion_padding_mask()
        generated_hidden, generated_padding = self.__selected_generated_tokens(selected)
        layout = ExpandedTokenLayout(hidden, base_padding_mask)
        hidden, merged_padding = layout.append(generated_hidden, generated_padding)
        merged_state = replace(
            self,
            hidden=hidden,
            loss=selected.loss,
            expansion_events=self.expansion_events + selected.expansion_events,
            sequence_expansions=self.sequence_expansions
            + self.__rebase_selected_expansions(
                selected.sequence_expansions, base_padding_mask
            ),
        )
        merged_state.expansion_padding_mask = merged_padding
        merged_state.resize_expansion_masks(hidden.size(1))
        return merged_state

    def __selected_generated_tokens(
        self, selected: "SequenceExpansionState"
    ) -> tuple[Tensor, Tensor]:
        selected_input_counts = (
            ~selected.sequence_expansions[0].input_padding_mask
        ).sum(1)
        selected_output_counts = (~selected.resolve_expansion_padding_mask()).sum(1)
        generated_counts = selected_output_counts - selected_input_counts
        offsets = torch.arange(
            int(generated_counts.max().item()), device=selected.hidden.device
        )
        generated_padding = offsets.unsqueeze(0) >= generated_counts.unsqueeze(1)
        generated_indices = selected_input_counts.unsqueeze(1) + offsets.unsqueeze(0)
        generated_indices = generated_indices.masked_fill(generated_padding, 0)
        generated_hidden = selected.hidden.gather(
            1, generated_indices.unsqueeze(-1).expand(-1, -1, selected.hidden.size(2))
        )
        return generated_hidden, generated_padding

    def __rebase_selected_expansions(
        self, records: tuple[SequenceExpansionRecord, ...], padding_mask: Tensor
    ) -> tuple[SequenceExpansionRecord, ...]:
        rebased_records: list[SequenceExpansionRecord] = []
        for record in records:
            rebased_records.append(replace(record, input_padding_mask=padding_mask))
            valid_counts = (~padding_mask).sum(1) + record.selected_counts
            positions = torch.arange(
                int(valid_counts.max().item()), device=padding_mask.device
            )
            padding_mask = positions.unsqueeze(0) >= valid_counts.unsqueeze(1)
        return tuple(rebased_records)

    def resize_expansion_masks(self, sequence_length: int) -> None:
        pass
