from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Self

import torch
from torch import Tensor

from emperor.layers import LayerState
from emperor.transformer.sequence_expansion._layout import ExpandedTokenLayout


@dataclass(frozen=True)
class SequenceExpansionRecord:
    input_padding_mask: Tensor
    selected_counts: Tensor
    count_logits: Tensor
    selected_probabilities: Tensor
    position_ids: Tensor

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
    sequence_expansions: tuple["SequenceExpansionRecord", ...] = field(
        default=(), kw_only=True
    )
    _expansion_position_offset: Tensor | None = field(
        default=None, kw_only=True, repr=False
    )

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

    def gather_input_tokens(self, hidden: Tensor) -> Tensor:
        if not self.sequence_expansions:
            return hidden
        original_padding = self.sequence_expansions[0].input_padding_mask
        original_indices = (~original_padding).long().cumsum(dim=1).sub(1).clamp_min(0)
        original_hidden = hidden.gather(
            1, original_indices.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        )
        return original_hidden.masked_fill(original_padding.unsqueeze(-1), 0)

    def validate_recurrent_shape(self, previous_hidden: Tensor) -> None:
        if self.hidden.shape == previous_hidden.shape:
            return
        if (
            self.hidden.ndim != 3
            or previous_hidden.ndim != 3
            or self.hidden.size(0) != previous_hidden.size(0)
            or self.hidden.size(2) != previous_hidden.size(2)
            or self.hidden.size(1) == 0
            or not self.sequence_expansions
            or self.expansion_padding_mask is None
            or self.expansion_padding_mask.shape != self.hidden.shape[:2]
            or self.sequence_expansions[-1].output_length != self.hidden.size(1)
        ):
            super().validate_recurrent_shape(previous_hidden)

    def _validate_recurrent_masks(self, output: LayerState) -> None:
        context = self.__matching_state(output)
        previous = self.sequence_expansions
        current = context.sequence_expansions
        if len(current) < len(previous) or any(
            before is not after
            for before, after in zip(previous, current, strict=False)
        ):
            raise ValueError("Recurrent transition must preserve expansion records.")
        if len(previous) == len(current):
            super()._validate_recurrent_masks(output)
            return
        # A recorded expansion may resize token masks. Its output layout
        # must still account for every valid position of each sample.
        padding = context.expansion_padding_mask
        if (
            padding is None
            or padding.shape != output.hidden.shape[:2]
            or not torch.equal(
                (~context.__resolve_padding_mask()).sum(1),
                (~self.__resolve_padding_mask()).sum(1)
                + sum(record.selected_counts for record in current[len(previous) :]),
            )
        ):
            raise ValueError("SequenceExpansion must preserve token padding alignment.")
        for name in ("target_attention_mask", "cross_attention_mask", "attention_mask"):
            if getattr(self, name, None) is not None and getattr(output, name) is None:
                raise ValueError(f"SequenceExpansion must preserve {name}.")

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
            if source_padding.shape != hidden.shape[:2]:
                raise ValueError(
                    "SequenceExpansion alignment requires the source_state for an earlier layout."
                )
        else:
            source = self.__matching_state(source_state)
            source_padding = source.__resolve_padding_mask()
        layout = ExpandedTokenLayout(hidden, source_padding)
        return layout.align_to(self.__resolve_padding_mask(), initial=initial)

    def __matching_state(self, state: LayerState) -> Self:
        if not isinstance(state, type(self)):
            raise TypeError(
                f"SequenceExpansion requires a matching {type(self).__name__}."
            )
        return state

    def __resolve_padding_mask(self) -> Tensor:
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
        valid_counts = (~self.__resolve_padding_mask()).sum(1)
        return replace(
            selected,
            sequence_expansions=(),
            _expansion_position_offset=valid_counts,
        )

    def merge_recurrent_tokens(
        self, selected: LayerState, hidden: Tensor
    ) -> LayerState:
        selected = self.__matching_state(selected)
        if not selected.sequence_expansions:
            return super().merge_recurrent_tokens(selected, hidden)
        base_padding_mask = self.__resolve_padding_mask()
        generated_hidden, generated_padding = self.__selected_generated_tokens(selected)
        layout = ExpandedTokenLayout(hidden, base_padding_mask)
        hidden, merged_padding = layout.append(generated_hidden, generated_padding)
        merged_state = replace(
            self,
            hidden=hidden,
            loss=selected.loss,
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
        selected_output_counts = (~selected.__resolve_padding_mask()).sum(1)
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
