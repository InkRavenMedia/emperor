"""Mask a fresh copy at a selected boundary while preserving the original state."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast
from weakref import ref

import torch
from torch import Tensor, nn

from emperor.supervision._context import SupervisionContext, SupervisionSite
from emperor.supervision._layout import ProjectionLayout
from emperor.supervision._masking import RepresentationMask
from emperor.supervision._packing import Batch
from emperor.supervision._validation.local import LocalValidator

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._trace import Trace


class LocalViews:
    VALIDATOR = LocalValidator

    def __init__(self, trace: Trace, generator: torch.Generator | None) -> None:
        self._trace = ref(trace)
        self.generator = generator
        self.frames: list[LocalFrame | None] = []
        self.depth = 0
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

    def owner(self, trace: Trace) -> None:
        self._trace = ref(trace)

    def slot_support(self, hidden: Tensor, sequence_first: bool, prefix: int) -> Tensor:
        self.VALIDATOR.validate_slot_layout(hidden, sequence_first)
        valid = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        valid[:, :prefix] = False
        return valid

    def begin(
        self,
        path: str,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        slot_valid: Tensor | None = None,
    ) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
        slot = slot_valid is not None
        bindings = [
            b
            for b in self.by_path.get(path, ())
            if (b.site is SupervisionSite.SLOT) == slot
        ]
        if not bindings:
            return None
        self.frames.append(None)
        parent = self.trace.context
        rows = parent.rows
        indices = (rows < parent.batch_size).nonzero().flatten()
        if not indices.numel():
            return None
        if (
            parent.recurrence.active is not None
            and not parent.recurrence.active[indices].any()
        ):
            return None
        original = rows[indices]
        position = int(bindings[0].site is SupervisionSite.COMPRESSION)
        if position:
            self.VALIDATOR.validate_owner(
                args[0]
                if isinstance(args[0], nn.Module)
                else getattr(args[0], "__self__", None)
            )
        incoming = args[position] if args else next(iter(kwargs.values()))
        raw = self.trace.hidden(incoming)
        layout = parent.layout if raw.ndim == 2 else None
        axis = int(self.trace.sequence_first and raw.ndim == 3)
        ordered = layout.aligned(raw) if layout else raw.transpose(0, axis)
        self.VALIDATOR.validate_layout(ordered, rows.numel(), path)
        hidden = ordered[indices]
        valid = slot_valid if slot else self.slot_valid
        valid = self.trace.batch.valid[original] if valid is None else valid[indices]
        padding = getattr(incoming, "key_padding_mask", None)
        if padding is not None and padding.shape == ordered.shape[:2]:
            valid = valid & ~padding[indices].bool()
        active = parent.recurrence.active
        if active is not None:
            valid = valid & active[indices]
        physical = indices
        if layout is not None:
            # Compact projections can be time-major or omit padded positions.
            coordinates = torch.arange(rows.numel(), device=rows.device)[
                :, None, None
            ].expand(-1, layout.length, 1)
            row_ids = layout.flatten(coordinates).flatten()
            physical = (rows[row_ids] < parent.batch_size).nonzero().flatten()
        count = raw.size(axis)
        source = Batch.take(incoming, count, physical, axis)
        stream = path + "#slots" if slot else path
        copies: list[Any] = []
        destinations: list[tuple[SupervisionContext, Tensor, bool]] = []
        for binding in bindings:
            context = self.request(binding)
            context.rows, context.visit = original, parent.visit
            context.recurrence = parent.recurrence
            neuron = binding.site is SupervisionSite.NEURON
            if not torch.is_grad_enabled():
                context.observe(stream, hidden, neuron=neuron, tracked=False)
                continue
            option, ratio = binding.mask.option, binding.mask.ratio
            assert option is not None and ratio is not None
            width = hidden.size(1)
            if parent.slot_dimensions and width == parent.slot_dimensions[0]:
                width = parent.slot_dimensions[1]
            mask = RepresentationMask.sample(
                hidden[:, :width],
                valid[:, :width],
                option,
                ratio,
                generator=self.generator,
            )
            if width < hidden.size(1):
                mask = torch.nn.functional.pad(mask, (0, 0, 0, hidden.size(1) - width))
            applied = mask.transpose(0, axis)
            if layout:
                applied = layout.flatten(
                    mask.new_zeros((rows.numel(), *mask.shape[1:])).index_copy(
                        0, indices, mask
                    )
                )[physical]
            copies.append(
                self.__masked_input(
                    source,
                    applied,
                    path,
                    getattr(module, "supervision_state_fields", ()),
                )
            )
            destinations.append((context, mask.float().mean(-1), neuron))
        if not copies:
            return None
        self.frames[-1] = LocalFrame(
            rows,
            active,
            layout,
            self.slot_valid,
            stream,
            indices,
            valid,
            axis,
            count,
            destinations,
        )
        parent.rows = torch.cat(
            [
                rows,
                *[
                    original + parent.batch_size * (parent.view_count + self.depth + i)
                    for i in range(len(copies))
                ],
            ]
        )
        self.depth += len(copies)
        if active is not None:
            parent.recurrence.active = Batch.append(
                active, rows.numel(), [active[indices]] * len(copies)
            )
        if self.slot_valid is not None:
            self.slot_valid = Batch.append(
                self.slot_valid, rows.numel(), [self.slot_valid[indices]] * len(copies)
            )
        if layout:
            coords = torch.arange(
                parent.rows.numel() * layout.length, device=rows.device
            ).reshape(parent.rows.numel(), layout.length, 1)
            compact = layout.flatten(coords[: rows.numel()]).flatten()
            extras = (
                compact[physical] % layout.length
                + torch.searchsorted(indices, compact[physical] // layout.length)
                * layout.length
            )
            selected = torch.cat(
                [
                    compact,
                    *[
                        extras + (rows.numel() + i * indices.numel()) * layout.length
                        for i in range(len(copies))
                    ],
                ]
            )
            parent.layout = ProjectionLayout(
                parent.rows.numel(), layout.length, True, selected
            )
        packed = Batch.append(incoming, count, copies, axis)
        # Root modules may take a separate batch-first padding mask even
        # when hidden states use a time-major layout.
        kwargs = dict(kwargs)
        for key, value in kwargs.items():
            if (
                key.endswith("padding_mask")
                and isinstance(value, Tensor)
                and value.ndim
                and value.size(0) == rows.numel()
            ):
                kwargs[key] = Batch.append(
                    value, rows.numel(), [value[indices]] * len(copies)
                )
        if args:
            return (*args[:position], packed, *args[position + 1 :]), kwargs
        return args, {**kwargs, next(iter(kwargs)): packed}

    def finish(self, path: str, result: Any, *, slot: bool = False) -> Any:
        if not any(
            (b.site is SupervisionSite.SLOT) == slot for b in self.by_path.get(path, ())
        ):
            return result
        frame = self.frames.pop()
        if frame is None:
            return result
        parent = self.trace.context
        hidden = self.trace.hidden(result)
        total = hidden.size(frame.axis)
        ordered = (
            parent.layout.aligned(hidden)
            if frame.layout and parent.layout
            else hidden.transpose(0, frame.axis)
        )
        parent.rows = frame.rows
        parent.layout = frame.layout
        self.slot_valid = frame.slot_valid
        self.depth -= len(frame.destinations)
        if frame.active is not None:
            parent.recurrence.active = frame.active[frame.indices]
        start = frame.rows.numel()
        for context, weights, neuron in frame.destinations:
            end = start + frame.indices.numel()
            context.observe(
                frame.stream,
                ordered[start:end],
                neuron=neuron,
                valid=frame.valid,
                weights=weights,
            )
            start = end
        parent.recurrence.active = frame.active
        return Batch.take(result, total, slice(0, frame.count), frame.axis)


@dataclass
class LocalFrame:
    rows: Tensor
    active: Tensor | None
    layout: ProjectionLayout | None
    slot_valid: Tensor | None
    stream: str
    indices: Tensor
    valid: Tensor
    axis: int
    count: int
    destinations: list[tuple[SupervisionContext, Tensor, bool]]
