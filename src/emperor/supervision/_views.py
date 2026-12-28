"""Plan only the views and observation sites that the selected objectives need."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn

from emperor.supervision._context import SupervisionContext
from emperor.supervision._masking import RepresentationMask
from emperor.supervision._options import MaskingOptions
from emperor.supervision._teacher import MovingAverage, Reference
from emperor.supervision._trace import Trace

if TYPE_CHECKING:
    from emperor.supervision._binding import Binding
    from emperor.supervision._context import SupervisionBatch
    from emperor.supervision._plan import SupervisionPlan
    from emperor.supervision._variants.jacobian_matching import DirectionalResponse


@dataclass
class Replay:
    inputs: Tensor
    mask: Tensor | None
    context: SupervisionContext
    decay: float | None
    gradients: bool
    full_precision: bool
    bindings: list[Binding] = field(default_factory=list["Binding"])

    def run(self, views: Views) -> None:
        device = self.inputs.device
        precision = (
            torch.autocast(device_type=device.type, enabled=False)
            if self.full_precision
            else nullcontext()
        )
        with Reference.isolate(device, gradients=self.gradients), precision:
            average = None
            if self.decay is not None:
                index = views.plan.decays.index(self.decay)
                average = cast(MovingAverage, views.plan.encoder_averages[index])
            replica = Reference.replica(views.encoder, average)
            trace = Trace(
                views.batch,
                tuple(self.bindings),
                context=self.context,
                token_mask=self.mask,
            )
            trace.run(replica, self.inputs, views.kwargs)


class Views:
    """One forward's input masks, isolated runs and ordinary student computation."""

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
        self.live = Trace(batch, live_sites, student=True, generator=self.generator)
        self.masks: dict[tuple[MaskingOptions, float], Tensor] = {}
        self.partial_masks: dict[tuple[int, float], Tensor] = {}
        self.replays: dict[tuple[int, int, float | None, bool, bool, bool], Replay] = {}
        self.differences: list[DirectionalResponse] = []

    def run(self) -> Any:
        for replay in self.replays.values():
            replay.run(self)
        output = self.live.run(self.encoder, self.student, self.kwargs)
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
        return self.replay(binding, self.student, mask=mask), mask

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
        return self.replay(binding, inputs, teacher=True, mask=partial)

    def replay(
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
        key = (id(inputs), id(mask), decay, gradients, bypass, full_precision)
        if key not in self.replays:
            context = SupervisionContext(self.live.context.rows, bypass=bypass)
            self.replays[key] = Replay(
                inputs, mask, context, decay, gradients, full_precision
            )
        replay = self.replays[key]
        replay.bindings.append(binding)
        return replay.context
