"""Plan only the views and observation sites that the selected objectives need."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn

from emperor.supervision._context import SupervisionContext
from emperor.supervision._masking import RepresentationMask
from emperor.supervision._operations import ViewOperations
from emperor.supervision._options import MaskingOptions, SupervisionOptions
from emperor.supervision._packing import Batch
from emperor.supervision._teacher import MovingAverage
from emperor.supervision._trace import Trace

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import SupervisionBatch
    from emperor.supervision._plan import SupervisionPlan
    from emperor.supervision._variants.jacobian_matching import DirectionalResponse


@dataclass
class InputView:
    inputs: Tensor
    mask: Tensor | None
    context: SupervisionContext
    decay: float | None
    gradients: bool
    full_precision: bool
    bindings: list[Binding] = field(default_factory=list["Binding"])


class Views:
    """One forward's input masks, aligned references and ordinary student computation."""

    def __init__(
        self,
        plan: SupervisionPlan,
        encoder: nn.Module,
        student: Tensor,
        clean: Tensor | None,
        batch: SupervisionBatch,
        kwargs: dict[str, Any],
    ) -> None:
        self.plan = plan
        self.encoder = encoder
        self.student = student
        self.clean = clean
        self.batch = batch
        self.kwargs = kwargs
        self.generator = torch.Generator(device=student.device)
        self.generator.manual_seed((plan.mask_seed + plan.mask_step) % (2**63 - 1))
        self.reference_inputs: dict[float, Tensor] = {}
        live_sites = tuple(
            b
            for b in plan.bindings
            if b.local or b.mask.option is MaskingOptions.SPATIAL
        )
        self.live = Trace(batch, live_sites, generator=self.generator)
        self.masks: dict[tuple[MaskingOptions, float], Tensor] = {}
        self.partial_masks: dict[tuple[int, float], Tensor] = {}
        self.extra: dict[tuple[int, int, float | None, bool, bool], InputView] = {}
        self.differences: list[DirectionalResponse] = []

    def run(self) -> Any:
        if not self.extra and not self.live.local.by_path:
            return self.live.run(self.encoder, self.student, self.kwargs)
        axis = int(self.kwargs.get("batch_first") is False)
        count = self.student.size(axis)
        task = self.live.context
        views = [
            InputView(
                self.student, None, task, None, True, False, list(self.live.bindings)
            ),
            *self.extra.values(),
        ]
        groups = len(views)
        packed = Trace(self.batch, self.plan.bindings, generator=self.generator)
        packed.local = self.live.local
        packed.local.owner(packed)
        packed.context.rows = torch.arange(count * groups, device=self.student.device)
        masks = [v.mask for v in views]
        if any(mask is not None for mask in masks):
            width = max(m.size(-1) for m in masks if m is not None)
            empty = self.batch.valid.new_zeros((*self.batch.valid.shape, width))
            packed.token_mask = torch.cat(
                [empty if m is None else m.expand_as(empty) for m in masks]
            )
        if groups > 1:
            inputs = torch.cat(
                [v.inputs if v.gradients else v.inputs.detach() for v in views],
                dim=axis,
            )
            kwargs = {
                key: torch.cat([value] * groups)
                if isinstance(value, Tensor) and value.ndim and value.size(0) == count
                else value
                for key, value in self.kwargs.items()
            }
        else:
            inputs, kwargs = self.student, self.kwargs
        packed.context.batch_size = count
        packed.context.view_count = groups
        packed.context.bypass_views = tuple(
            i for i, v in enumerate(views) if v.context.bypass
        )
        averages = {
            decay: dict[int, Tensor](
                cast(MovingAverage, average).bindings(self.encoder)
            )
            for decay, average in zip(
                self.plan.decays, self.plan.encoder_averages, strict=True
            )
        }
        operations = ViewOperations(
            packed.context,
            [averages[v.decay] if v.decay is not None else {} for v in views],
            [v.full_precision for v in views],
            axis,
            inputs,
            self.differences[0].paths[0] if self.differences else None,
        )
        if operations.mixed:
            packed.context.low_precision = operations.low_precision
        try:
            with operations:
                output = packed.run(self.encoder, inputs, kwargs, operations)
        finally:
            packed.context.low_precision = None
        low = id(packed.hidden(output)) in operations.low
        for index, view in enumerate(views):
            paths = {
                path
                for binding in view.bindings
                for path in (*binding.paths, binding.target_path)
                if path is not None
            }
            paths.update(path + "#slots" for path in packed.slot_paths if index == 0)
            view.context.collect_cooperation = any(
                b.cfg.option is SupervisionOptions.NEURON_COOPERATION
                for b in view.bindings
            )
            view.context.extract(
                packed.context, index, paths, view.mask, view.gradients
            )
        if groups > 1:
            output = Batch.take(output, groups * count, slice(0, count), axis)
            if low:
                dtype = torch.get_autocast_dtype(inputs.device.type)
                if isinstance(output, Tensor):
                    output = output.to(dtype)
                else:
                    output.hidden = output.hidden.to(dtype)
        for response in self.differences:
            response.compute()
        return output

    def masked(self, binding: Binding) -> tuple[SupervisionContext, Tensor | None]:
        if binding.mask.option is MaskingOptions.SPATIAL:
            return self.live.context, None
        ratio = binding.mask.ratio
        if ratio is None:
            ratio = self.batch.mask_ratio
        option = binding.mask.option
        assert option is not None
        key = (option, ratio)
        if key not in self.masks:
            # Only shape and device are used. Avoid allocating a token tensor.
            template = self.batch.support.unsqueeze(-1).expand(
                -1, -1, self.plan.hidden_dim
            )
            self.masks[key] = RepresentationMask.sample(
                template, self.batch.valid, option, ratio, generator=self.generator
            )
        mask = self.masks[key]
        return self.require(binding, self.student, mask=mask), mask

    def reference_input(self, binding: Binding) -> Tensor:
        fraction = binding.teacher.mask_fraction or 0.0
        if fraction not in self.reference_inputs:
            self.reference_inputs[fraction] = RepresentationMask.reference(
                self.student,
                self.clean,
                self.batch.input_mask,
                fraction,
                generator=self.generator,
            )
        return self.reference_inputs[fraction]

    def reference(
        self, binding: Binding, token_mask: Tensor | None
    ) -> SupervisionContext:
        fraction = binding.teacher.mask_fraction or 0.0
        inputs = self.reference_input(binding)
        partial = None
        if token_mask is not None and fraction:
            key = (id(token_mask), fraction)
            if key not in self.partial_masks:
                draw = torch.rand(
                    token_mask.shape, device=token_mask.device, generator=self.generator
                )
                self.partial_masks[key] = token_mask & (draw < fraction)
            partial = self.partial_masks[key]
        return self.require(binding, inputs, teacher=True, mask=partial)

    def require(
        self,
        binding: Binding,
        inputs: Tensor,
        *,
        teacher: bool = False,
        mask: Tensor | None = None,
        bypass: bool = False,
        full_precision: bool = False,
    ) -> SupervisionContext:
        decay = binding.decay if teacher else None
        gradients = not teacher or binding.joint
        key = (id(inputs), id(mask), decay, bypass, full_precision)
        if key not in self.extra:
            context = SupervisionContext(self.live.context.rows, bypass=bypass)
            self.extra[key] = InputView(
                inputs, mask, context, decay, gradients, full_precision
            )
        view = self.extra[key]
        view.gradients |= gradients
        view.bindings.append(binding)
        return view.context
