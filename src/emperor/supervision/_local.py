"""Mask a fresh copy at a selected boundary while preserving the original state."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast
from weakref import ref

import torch
from torch import Tensor, nn

from emperor.supervision._context import SupervisionContext, SupervisionSite
from emperor.supervision._masking import RepresentationMask
from emperor.supervision._teacher import Reference
from emperor.supervision._validation.local import LocalValidator

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._trace import Trace


class LocalReplay:
    VALIDATOR = LocalValidator

    def __init__(self, trace: Trace, generator: torch.Generator | None) -> None:
        self._trace = ref(trace)
        self.generator = generator
        self.slot_valid: Tensor | None = None
        self.views: dict[tuple[object, ...], SupervisionContext] = {}
        self.by_path: dict[str, list[Binding]] = {}

    @property
    def trace(self) -> Trace:
        owner = self._trace()
        assert owner is not None
        return owner

    def request(self, binding: Binding) -> SupervisionContext:
        key = (binding.mask.option, binding.mask.ratio, binding.site, binding.paths)
        if key not in self.views:
            self.views[key] = SupervisionContext(self.trace.context.rows)
            for path in binding.paths:
                self.by_path.setdefault(path, []).append(binding)
        return self.views[key]

    @staticmethod
    def __masked_halting(state: Any, mask: Tensor) -> Any:
        if state is None:
            return None
        # Retain step counts and the live halting decision. Zero hidden history
        # and restart probability mass for a position whose features were hidden.
        fork = copy(state)
        positions = mask.any(dim=-1)
        for name, value in cast(dict[str, object], vars(state)).items():
            if not isinstance(value, Tensor) or not value.is_floating_point():
                continue
            if name in (
                "output_hidden",
                "raw_hidden",
                "accumulated_hidden",
                "gate_input",
            ):
                setattr(fork, name, value.masked_fill(mask, 0))
            elif value.shape[: positions.ndim] == positions.shape:
                expand = positions.view(
                    *positions.shape, *([1] * (value.ndim - positions.ndim))
                )
                setattr(
                    fork,
                    name,
                    value.masked_fill(
                        expand, 1 if name == "continuation_probability" else 0
                    ),
                )
        return fork

    @classmethod
    def __masked_layer(cls, state: Any, mask: Tensor) -> Any:
        residual = state.residual_state
        return replace(
            state,
            hidden=state.hidden.masked_fill(mask, 0),
            loss=None,
            halting_state=cls.__masked_halting(state.halting_state, mask),
            residual_state=None if residual is None else residual.masked_fork(mask),
        )

    def __masked_input(
        self, state: Any, mask: Tensor, path: str, state_fields: tuple[str, ...] = ()
    ) -> Any:
        if isinstance(state, Tensor):
            return state.masked_fill(mask, 0)
        if not hasattr(state, "output_hidden"):
            return self.__masked_layer(state, mask)
        self.VALIDATOR.validate_recurrence(state, state_fields, path)
        fields = {
            name: getattr(state, name).masked_fill(mask, 0) for name in state_fields
        }
        source = state.fixed_input_source
        residual = state.residual_state
        return replace(
            state,
            context_state=self.__masked_layer(state.context_state, mask),
            fixed_input_source=None
            if source is None
            else self.__masked_layer(source, mask),
            halting_state=self.__masked_halting(state.halting_state, mask),
            residual_state=None if residual is None else residual.masked_fork(mask),
            **fields,
        )

    def __replica_block(self, block: Any) -> Callable[[Any], Any]:
        if isinstance(block, nn.Module):
            return Reference.replica(block, observer=self.trace)
        owner = getattr(block, "__self__", None)
        self.VALIDATOR.validate_owner(owner)
        assert owner is not None
        replica = Reference.replica(owner, observer=self.trace)
        return getattr(replica, block.__name__)

    def __invoke(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        mask: Tensor,
        path: str,
        site: SupervisionSite,
    ) -> Any:
        if site is SupervisionSite.SLOT:
            return self.__replica_block(module)(
                self.__masked_input(args[0], mask, path)
            )
        replica = Reference.replica(module, observer=self.trace)
        call = list(args)
        named = dict(kwargs)
        if site is SupervisionSite.COMPRESSION:
            # Compression may receive the owning layer's bound method.
            state = self.__masked_input(call[1], mask, path)
            shadow = self.__replica_block(call[0])
            return replica(shadow, state, **named)
        fields = getattr(module, "supervision_state_fields", ())
        if call:
            call[0] = self.__masked_input(call[0], mask, path, fields)
        else:
            key = next(iter(named))
            named[key] = self.__masked_input(named[key], mask, path, fields)
        return replica(*call, **named)

    def slot_support(self, hidden: Tensor, sequence_first: bool, prefix: int) -> Tensor:
        self.VALIDATOR.validate_slot_layout(hidden, sequence_first)
        valid = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        valid[:, :prefix] = False
        return valid

    def capture(
        self,
        path: str,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        slot_valid: Tensor | None = None,
    ) -> None:
        parent = self.trace.context
        slot = slot_valid is not None
        stream = path + "#slots" if slot else path
        for binding in self.by_path.get(path, ()):
            if (binding.site is SupervisionSite.SLOT) != slot:
                continue
            context = self.request(binding)
            context.rows, context.visit = parent.rows, parent.visit
            context.recurrence = parent.recurrence
            position = 1 if binding.site is SupervisionSite.COMPRESSION else 0
            incoming = args[position] if args else next(iter(kwargs.values()))
            hidden = self.trace.hidden(incoming)
            layout = parent.layout if hidden.ndim == 2 else None
            if layout is not None:
                hidden = layout.aligned(hidden)
            neuron = binding.site is SupervisionSite.NEURON
            if not torch.is_grad_enabled():
                context.observe(stream, hidden, neuron=neuron, tracked=False)
                continue
            self.VALIDATOR.validate_layout(hidden, parent.rows.numel(), path)
            if slot_valid is not None:
                valid = slot_valid
            elif self.slot_valid is not None:
                valid = self.slot_valid
            else:
                valid = self.trace.batch.valid[parent.rows]
            padding = getattr(incoming, "key_padding_mask", None)
            if padding is not None and padding.shape == valid.shape:
                valid = valid & ~padding.bool()
            if parent.recurrence.active is not None:
                valid = valid & parent.recurrence.active
            option = binding.mask.option
            ratio = binding.mask.ratio
            assert option is not None and ratio is not None
            mask = RepresentationMask.sample(
                hidden, valid, option, ratio, generator=self.generator
            )
            with (
                Reference.isolate(hidden.device, gradients=True),
                SupervisionContext.bind(None),
            ):
                applied = layout.flatten(mask) if layout is not None else mask
                result = self.__invoke(
                    module, args, kwargs, applied, path, binding.site
                )
                output = self.trace.hidden(result)
                if layout is not None:
                    output = layout.aligned(output)
            context.observe(
                stream,
                output,
                neuron=neuron,
                valid=valid,
                weights=mask.float().mean(-1),
            )
