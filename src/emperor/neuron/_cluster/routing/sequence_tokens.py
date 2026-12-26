from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from emperor.neuron._neuron.core import Neuron
    from emperor.transformer import TransformerEncoderLayerState


@dataclass(frozen=True)
class SequenceTokens:
    hidden: Tensor
    padding: Tensor
    attention_mask: Tensor | None = None
    preserve_positions: bool = False
    key_bias: Tensor | None = None

    @classmethod
    def validate_masks(
        cls, hidden: Tensor, padding_mask: Tensor | None, attention_mask: Tensor | None
    ) -> None:
        batch, length = hidden.shape[:2]
        cls.__validate_mask_values("key_padding_mask", padding_mask)
        cls.__validate_mask_values("attention_mask", attention_mask)
        if padding_mask is not None and padding_mask.shape != (batch, length):
            raise ValueError(f"key_padding_mask must have shape {(batch, length)}.")
        if attention_mask is None:
            return
        if attention_mask.ndim not in (2, 3) or attention_mask.shape[-2:] != (
            length,
            length,
        ):
            raise ValueError(
                "attention_mask must be square over the sequence, with rank 2 or 3."
            )
        if attention_mask.ndim == 3:
            leading = attention_mask.size(0)
            if leading != 1 and not (
                (batch == 0 and leading == 0)
                or (batch > 0 and leading > 0 and leading % batch == 0)
            ):
                raise ValueError(
                    "attention_mask leading size must be 1 or batch × heads."
                )

    @staticmethod
    def __validate_mask_values(name: str, mask: object) -> None:
        if mask is None:
            return
        if not isinstance(mask, Tensor) or not (
            mask.dtype == torch.bool or mask.is_floating_point()
        ):
            raise TypeError(f"{name} must be a Boolean or floating tensor.")
        if mask.is_floating_point() and not (mask.isfinite() | mask.isneginf()).all():
            raise ValueError(f"{name} may contain only finite values or -inf.")

    @classmethod
    def from_state(
        cls, state: TransformerEncoderLayerState, *, preserve_positions: bool = False
    ) -> SequenceTokens:
        hidden = state.hidden
        mask = state.key_padding_mask
        preserve_positions = preserve_positions or state.attention_mask is not None
        bias = None
        if mask is None:
            padding = torch.zeros(
                hidden.shape[:2], dtype=torch.bool, device=hidden.device
            )
        else:
            mask = mask.to(hidden.device)
            if mask.dtype == torch.bool:
                padding = mask
            else:
                padding = mask.isneginf()
                finite_bias = mask.masked_fill(padding, 0)
                if (
                    mask.requires_grad
                    or state.attention_mask is not None
                    or finite_bias.any()
                ):
                    bias = finite_bias
            if not preserve_positions:
                order = padding.long().argsort(dim=1, stable=True)
                hidden = hidden.gather(1, order.unsqueeze(-1).expand_as(hidden))
                padding = padding.gather(1, order)
                if bias is not None:
                    bias = bias.gather(1, order)
            hidden = hidden.masked_fill(padding.unsqueeze(-1), 0)
        return cls(hidden, padding, state.attention_mask, preserve_positions, bias)

    def key_padding_mask(self) -> Tensor | None:
        if self.key_bias is not None:
            return self.key_bias.masked_fill(self.padding, -torch.inf)
        return self.padding if self.padding.any() else None

    def state(self) -> TransformerEncoderLayerState:
        from emperor.transformer import TransformerEncoderLayerState

        return TransformerEncoderLayerState(
            hidden=self.hidden,
            key_padding_mask=self.key_padding_mask(),
            attention_mask=self.attention_mask,
        )

    def rows(self, indices: Tensor) -> SequenceTokens:
        return self.with_row_masks(
            indices,
            hidden=self.hidden.index_select(0, indices),
            padding=self.padding.index_select(0, indices),
        )

    def value_rows(self, indices: Tensor) -> SequenceTokens:
        """Gather a residual or branch response without its routing masks."""
        return SequenceTokens(
            self.hidden.index_select(0, indices),
            self.padding.index_select(0, indices),
            preserve_positions=self.preserve_positions,
        )

    def with_row_masks(
        self, indices: Tensor, *, hidden: Tensor, padding: Tensor
    ) -> SequenceTokens:
        mask = self.attention_mask
        if mask is not None and mask.ndim == 3 and mask.size(0) > 1:
            by_head = mask.reshape(self.hidden.size(0), -1, *mask.shape[1:])
            mask = by_head.index_select(0, indices.to(mask.device)).flatten(0, 1)
        return SequenceTokens(
            hidden,
            padding,
            mask,
            self.preserve_positions,
            self.key_bias.index_select(0, indices)
            if self.key_bias is not None
            else None,
        )

    def pad_to(self, length: int) -> SequenceTokens:
        extra = length - self.hidden.shape[1]
        if extra == 0:
            return self
        return replace(
            self,
            hidden=F.pad(self.hidden, (0, 0, 0, extra)),
            padding=F.pad(self.padding, (0, extra), value=True),
            key_bias=F.pad(self.key_bias, (0, extra))
            if self.key_bias is not None
            else None,
        )

    def select_output(
        self, use_current: Tensor, other: SequenceTokens
    ) -> SequenceTokens:
        """Select values and their valid slots together, keeping route masks."""
        # A separate continuation keeps the original gradient accumulation
        # order when the same raw output also feeds residual history.
        if self is other and not self.hidden.requires_grad:
            return self
        padding = self.padding
        if padding is not other.padding:
            padding = torch.where(use_current[:, None], padding, other.padding)
        hidden = torch.where(use_current[:, None, None], self.hidden, other.hidden)
        return replace(self, hidden=hidden, padding=padding)

    def process_birth_parent(self, parent: Neuron) -> Tensor:
        result = parent(self.state())
        return self.restore_expanded_positions(result).hidden

    def restore_expanded_positions(
        self, result: TransformerEncoderLayerState
    ) -> TransformerEncoderLayerState:
        if not self.preserve_positions or not result.sequence_expansions:
            return result
        if self.attention_mask is not None:
            raise ValueError("Sequence expansion cannot resize an attention_mask.")
        generated_counts = sum(
            (event.selected_counts for event in result.sequence_expansions),
            self.padding.new_zeros(self.padding.size(0), dtype=torch.long),
        )
        generated_slots = torch.arange(
            int(generated_counts.max().item()), device=self.hidden.device
        )
        padding = torch.cat(
            (self.padding, generated_slots >= generated_counts[:, None]), dim=1
        )
        indices = (~padding).long().cumsum(1).sub(1).clamp_min(0)
        hidden = result.hidden.gather(
            1, indices.unsqueeze(-1).expand(-1, -1, result.hidden.size(2))
        )
        hidden = hidden.masked_fill(padding.unsqueeze(-1), 0)
        return replace(result, hidden=hidden, key_padding_mask=padding)

    def summary(self) -> Tensor:
        count = (~self.padding).sum(dim=1, keepdim=True).clamp_min(1)
        values = self.hidden.masked_fill(self.padding.unsqueeze(-1), 0)
        dtype = self.hidden.dtype
        accumulation_dtype = (
            torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        )
        count = count.to(accumulation_dtype)
        mean = values.sum(dim=1, dtype=accumulation_dtype) / count
        if values.size(1) > 1 and dtype in (
            torch.float32,
            torch.float64,
            torch.bfloat16,
        ):
            self.__recover_overflowed_means(values, count, mean)
        return mean.to(dtype)

    @staticmethod
    def __recover_overflowed_means(values: Tensor, count: Tensor, mean: Tensor) -> None:
        result = mean.detach()
        if not result.numel() or (
            result.device.type == "cpu" and math.isfinite(float(result.abs().amax()))
        ):
            return

        # Dividing by a non-power-of-two count can still overflow when
        # rounded terms sum near the dtype limit. Both buffers are private.
        scale = 1 << (values.size(1) - 1).bit_length()
        scaled = values.detach().div_(scale)
        recovered = scaled.sum(dim=1, dtype=mean.dtype) / (count / scale)
        # Correct only the value. The original sum and division already give
        # the exact 1/count derivative. Scaling that gradient by scale/count
        # first could overflow on a heavily padded row.
        torch.where(result.isfinite(), result, recovered, out=result)

    @classmethod
    def read_history(
        cls,
        neuron: Neuron,
        result: TransformerEncoderLayerState,
        history: list[SequenceTokens],
        rows: Tensor | None = None,
    ) -> TransformerEncoderLayerState:
        residual = neuron.sequence_residual
        if residual is None:
            return result
        current = cls.from_state(
            result, preserve_positions=history[0].preserve_positions
        )
        sources = [
            (source if rows is None else source.value_rows(rows)).pad_to(
                current.hidden.shape[1]
            )
            for source in history
        ]
        residual_state = residual.new_state(sources[0].hidden)
        for source in sources[1:]:
            residual_state.append(source.hidden)
        padding = [source.padding for source in sources]
        padding.append(current.padding)
        residual_state.next_source_padding = torch.stack(padding)
        mixed = residual(
            current.hidden,
            sources[-1].hidden,
            residual_state=residual_state,
        )
        return replace(
            result, hidden=mixed, key_padding_mask=current.key_padding_mask()
        )
