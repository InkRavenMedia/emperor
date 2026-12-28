from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from emperor._validation.layout import RecurrentSlotLayout

if TYPE_CHECKING:
    from torch import Tensor, nn

    from emperor.layers import LayerState


class RecurrentSequenceLayoutValidator:
    @staticmethod
    def validate_block_layouts(layouts: set[bool]) -> None:
        if len(layouts) > 1:
            raise ValueError(
                "Recurrent compression requires a consistent block sequence layout."
            )

    @staticmethod
    def validate_padding_mask_shape(padding: Tensor | None, state: LayerState) -> None:
        if padding is not None and padding.shape != state.hidden.shape[:-1]:
            raise ValueError(
                "Recurrent compression padding mask must match batch and token dimensions."
            )

    @staticmethod
    def validate_attention_mask_shape(mask: Tensor, length: int) -> None:
        if mask.ndim not in (2, 3) or mask.shape[-2:] != (length, length):
            raise ValueError(
                "Recurrent self-attention masks must match the token sequence."
            )

    @staticmethod
    def validate_causal_mask(blocked: Tensor) -> None:
        import torch

        causal = torch.ones_like(blocked, dtype=torch.bool).triu(1)
        if not torch.equal(blocked, causal):
            raise ValueError(
                "Recurrent compression supports unrestricted or causal self-attention masks."
            )

    @staticmethod
    def validate_mask_values(mask: Tensor, blocked: Tensor | None) -> None:
        if blocked is None or not ((mask == 0) | blocked).all():
            raise ValueError(
                "Recurrent compression requires boolean or zero/-inf attention masks."
            )


@dataclass(frozen=True)
class RecurrentSequenceLayout:
    VALIDATOR = RecurrentSequenceLayoutValidator

    state: LayerState

    @staticmethod
    def layout_modules(module: nn.Module) -> Iterator[nn.Module]:
        """Visit children that consume the enclosing layout, once per shared module."""
        pending = [module]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if id(current) in seen or getattr(
                current, "owns_internal_sequence_layout", False
            ):
                continue
            seen.add(id(current))
            yield current
            pending.extend(current.children())

    @classmethod
    def block_layout(cls, block: nn.Module, hidden: Tensor) -> tuple[bool, bool]:
        layouts: set[bool] = set()
        implicit_causal = False
        for module in cls.layout_modules(block):
            cfg = getattr(module, "cfg", None)
            batch_first = getattr(cfg, "batch_first_flag", None)
            if (
                batch_first is None
                and hidden.ndim == 3
                and hasattr(cfg, "batch_first_flag")
            ):
                batch_first = RecurrentSlotLayout.resolve_batch_first(
                    hidden, None, getattr(cfg, "batch_size", None)
                )
            if batch_first is not None:
                layouts.add(batch_first)
            implicit_causal |= getattr(cfg, "causal_attention_mask_flag", False) is True
        cls.VALIDATOR.validate_block_layouts(layouts)
        # A layout-neutral nested block still consumes the enclosing slot layout.
        inherited = RecurrentSlotLayout.current_batch_first()
        return next(iter(layouts), inherited is not False), implicit_causal

    def token_padding_mask(self) -> Tensor | None:
        state = self.state
        mask = getattr(
            state, "target_key_padding_mask", getattr(state, "key_padding_mask", None)
        )
        padding = self.__blocked(mask) if mask is not None else None
        for key in ("input_mask", "skip_mask"):
            active = getattr(state, key, None)
            if active is not None:
                inactive = ~active.squeeze(-1)
                padding = inactive if padding is None else padding | inactive
        self.VALIDATOR.validate_padding_mask_shape(padding, state)
        return padding

    def requires_prefixes(self, implicit_causal: bool) -> bool:
        state = self.state
        implicit_causal = implicit_causal or getattr(state, "causal_prefix_flag", False)
        mask = getattr(
            state, "target_attention_mask", getattr(state, "attention_mask", None)
        )
        if mask is None:
            return implicit_causal
        length = state.hidden.size(-2)
        self.VALIDATOR.validate_attention_mask_shape(mask, length)
        blocked = self.__blocked(mask)
        if not blocked.any():
            return implicit_causal
        self.VALIDATOR.validate_causal_mask(blocked)
        return True

    def run_prefixes(
        self, transition: Callable[[LayerState], LayerState]
    ) -> LayerState:
        state = self.state
        import torch

        endpoints: list[Tensor] = []
        loss = state.loss
        padding = self.token_padding_mask()
        for end in range(1, state.hidden.size(-2) + 1):
            endpoint_padding = (
                None if padding is None else padding[..., end - 1 : end, None]
            )
            if endpoint_padding is not None and endpoint_padding.all():
                endpoint = state.hidden[..., end - 1 : end, :]
            else:
                result = transition(self.__prefix_state(end))
                endpoint = result.hidden[..., -1:, :]
                loss = state.sum_losses(loss, result.loss)
                del result
            if endpoint_padding is not None:
                endpoint = endpoint.masked_fill(endpoint_padding, 0)
            else:
                # Do not keep full restored prefixes alive through endpoint views.
                endpoint = endpoint.clone()
            endpoints.append(endpoint)
        return replace(state, hidden=torch.cat(endpoints, dim=-2), loss=loss)

    def __prefix_state(self, end: int) -> LayerState:
        import torch

        state = self.state
        updates = {"hidden": state.hidden[..., :end, :], "loss": None}
        for name in ("key_padding_mask", "target_key_padding_mask"):
            mask = getattr(state, name, None)
            if mask is not None:
                prefix = mask[..., :end]
                endpoint = prefix[..., -1:]
                updates[name] = (
                    prefix | endpoint
                    if mask.dtype == torch.bool
                    else torch.minimum(prefix, endpoint)
                )
        for name in ("attention_mask", "target_attention_mask"):
            mask = getattr(state, name, None)
            if mask is not None:
                updates[name] = mask[..., :end, :end]
        cross_mask = getattr(state, "cross_attention_mask", None)
        if cross_mask is not None:
            updates["cross_attention_mask"] = cross_mask[..., :end, :]
        for key in ("input_mask", "skip_mask"):
            mask = getattr(state, key, None)
            if mask is not None:
                prefix = mask[..., :end, :]
                updates[key] = prefix & prefix[..., -1:, :]
        return replace(state, **updates)

    @classmethod
    def __blocked(cls, mask: Tensor) -> Tensor:
        import torch

        if mask.dtype == torch.bool:
            return mask
        blocked = mask.isneginf() if mask.is_floating_point() else None
        cls.VALIDATOR.validate_mask_values(mask, blocked)
        return cast("Tensor", blocked)
