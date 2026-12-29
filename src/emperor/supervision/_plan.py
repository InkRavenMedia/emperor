"""One registered set of heads and teacher buffers per task, one context per forward."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor, nn

from emperor.supervision._binding import Binding, SiteSelection
from emperor.supervision._config import SupervisionConfig
from emperor.supervision._context import Stream, SupervisionBatch, SupervisionContext
from emperor.supervision._diagnostics import TermDiagnostics
from emperor.supervision._measurement import Measurement
from emperor.supervision._options import SupervisionOptions, TargetOptions
from emperor.supervision._readout import Readouts
from emperor.supervision._teacher import MovingAverage, Reference
from emperor.supervision._trace import Trace
from emperor.supervision._validation.binding import SupervisionPlanValidator
from emperor.supervision._views import Views

if TYPE_CHECKING:
    from emperor.supervision._base import Supervision
    from emperor.supervision._binding import SiteSettings
    from emperor.supervision._context import Event, SupervisionSite
    from emperor.supervision._validation.recurrence import AnswerWindow


@dataclass
class SupervisedPass:
    """Finish deferred terms after the ordinary task has produced its readouts."""

    output: Any
    context: SupervisionContext
    batch: SupervisionBatch
    measurements: list[
        tuple[Binding, Supervision, SupervisionContext, SupervisionContext]
    ]
    readouts: Readouts | None
    diagnostics: dict[str, Tensor]
    coverage: dict[str, Tensor]
    seed: int = 0
    batch_first: bool = field(default=True, kw_only=True)
    _settled: Tensor | None = field(default=None, init=False, repr=False)

    def classify(self, classifier: nn.Module) -> Tensor:
        """Let the primary classifier share its call with aligned output views."""
        if self.readouts is None or self.readouts.classifier is None:
            task = Trace.hidden(self.output)
            return classifier(task[:, 0] if self.batch_first else task[0])
        stream = Stream("", 0)
        views: list[tuple[Event, float | None]] = [
            (self.context.events[stream][1], None)
        ]
        for binding, _, source, target in self.measurements:
            if (
                binding.cfg.option is not SupervisionOptions.CLASSIFICATION_CONSISTENCY
                or "" not in binding.streams
            ):
                continue
            if source is not self.context:
                views.append((source.events[stream][1], None))
            if binding.target is TargetOptions.CURRENT and target is not self.context:
                views.append((target.events[stream][1], binding.decay))
        if len(views) == 1:
            return classifier(views[0][0].hidden[:, 0])
        return self.readouts.packed(classifier, views)

    def loss(
        self, *, logits: Tensor | None = None, errors: Tensor | None = None
    ) -> Tensor | None:
        if self._settled is not None or not self.measurements:
            return self._settled
        try:
            self._settled = self.__measure(logits, errors)
            return self._settled
        finally:
            self.measurements.clear()
            self.context.events.clear()
            self.context.mixtures.clear()
            self.context.halts.clear()
            self.readouts = None

    def __measure(self, logits: Tensor | None, errors: Tensor | None) -> Tensor | None:
        readouts = self.readouts
        assert readouts is not None
        readouts.task_outputs(self.context, logits, errors)
        total = None
        prepared: list[tuple[Measurement, SupervisionContext, SupervisionContext]] = []
        for index, (binding, objective, source, targets) in enumerate(
            self.measurements
        ):
            measurement = Measurement(
                binding,
                objective,
                self.batch,
                readouts,
                (self.seed + index) % (2**63 - 1),
            )
            if binding.cfg.diagnostics_flag:
                measurement.reduction.diagnostics = TermDiagnostics(
                    self.diagnostics, f"{index}.{binding.identity}", self.batch.support
                )
            measurement.prepare(source, targets)
            prepared.append((measurement, source, targets))
        for index, (measurement, source, targets) in enumerate(prepared):
            binding = measurement.binding
            contribution = measurement.evaluate(source, targets)
            # A rank can have no matching routes, labeled rows, or eligible
            # horizons. Preserve a zero gradient path to conditional heads.
            if (
                not contribution.requires_grad
                or binding.cfg.option is SupervisionOptions.AUXILIARY_TASK_DISCOVERY
            ):
                contribution = (
                    contribution
                    + self.context.events[Stream("", 0)][1].hidden.flatten()[:0].sum()
                )
                for parameter in measurement.objective.parameters():
                    contribution = contribution + parameter.flatten()[:0].sum()
            key = f"{index}.{binding.identity}"
            count = measurement.reduction.count
            self.coverage[key] = (count > 0).float().sum().detach() / max(
                count.numel(), 1
            )
            if binding.cfg.diagnostics_flag:
                self.diagnostics[key + ".loss"] = contribution.detach()
                self.diagnostics[key + ".coverage"] = self.coverage[key]
                self.diagnostics[key + ".events"] = count.new_tensor(
                    measurement.reduction.events
                )
            total = contribution if total is None else total + contribution
        return total


class SupervisionPlan(nn.Module):
    VALIDATOR = SupervisionPlanValidator

    @classmethod
    def validate_site(
        cls,
        site: SupervisionSite,
        settings: tuple[SupervisionConfig, ...],
        *,
        hidden_dim: int,
        num_classes: int | None = None,
        window: AnswerWindow | None = None,
        slot_budget: int | None = None,
    ) -> None:
        # Omit the window only for a known single-pass boundary.
        cls.VALIDATOR.validate_site(
            tuple(
                Binding(site, cfg, (cfg.path or "*",), cfg.target_path)
                for cfg in SupervisionConfig.resolve_many(settings, location=site.name)
            ),
            window,
            hidden_dim,
            num_classes,
            slot_budget,
        )

    @classmethod
    def for_model(
        cls,
        encoder: nn.Module,
        *,
        hidden_dim: int,
        settings: SiteSettings | None = None,
        classifier: nn.Module | None = None,
        num_classes: int | None = None,
    ) -> SupervisionPlan | None:
        bindings = SiteSelection(encoder).bind(
            settings or {}, hidden_dim, num_classes, classifier=classifier is not None
        )
        if not bindings:
            return None
        return cls(bindings, encoder, classifier, hidden_dim)

    def __init__(
        self,
        bindings: tuple[Binding, ...],
        encoder: nn.Module,
        classifier: nn.Module | None,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mask_step = 0
        self.mask_seed = torch.initial_seed()
        self.bindings = bindings
        self.identity = tuple(repr(binding) for binding in bindings)
        self.needs_errors = any(
            binding.cfg.option is SupervisionOptions.DIFFICULTY_PREDICTION
            for binding in bindings
        )
        self.needs_classifier = any(binding.readout for binding in bindings)
        self.objectives = nn.ModuleList(binding.cfg.build() for binding in bindings)
        self.decays = tuple(
            sorted(
                {value for binding in bindings if (value := binding.decay) is not None}
            )
        )
        self.encoder_averages = nn.ModuleList(
            MovingAverage(encoder, d) for d in self.decays
        )
        self.class_decays = tuple(
            d for d in self.decays if any(b.decay == d and b.readout for b in bindings)
        )
        self.class_averages = nn.ModuleList(
            MovingAverage(classifier, d)
            for d in self.class_decays
            if classifier is not None
        )
        self.diagnostics: dict[str, Tensor] = {}
        self.coverage: dict[str, Tensor] = {}

    def get_extra_state(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "mask_step": self.mask_step,
            "mask_seed": self.mask_seed,
        }

    def set_extra_state(self, state: dict[str, object]) -> None:
        self.VALIDATOR.validate_checkpoint(state, self.identity)
        self.mask_step = cast(int, state["mask_step"])
        self.mask_seed = cast(int, state["mask_seed"])

    def update_teacher(
        self, encoder: nn.Module, classifier: nn.Module | None = None
    ) -> None:
        pending: list[tuple[MovingAverage, MovingAverage.Update]] = []
        for averages, module, role in (
            (self.encoder_averages, encoder, "encoder"),
            (self.class_averages, classifier, "classifier"),
        ):
            for child in averages:
                average = cast(MovingAverage, child)
                pending.append((average, average.prepare(module, role)))
        for average, update in pending:
            average.commit(update)

    def aligned_prefix(
        self,
        encoder: nn.Module,
        visible: Tensor,
        *,
        student: dict[str, Any],
        clean: dict[str, Any],
        batch: SupervisionBatch,
    ) -> SupervisedPass:
        """Isolate variable-length references and align events on observed input coordinates."""
        self.VALIDATOR.validate(batch)
        self.diagnostics = {}
        self.coverage = {}
        live = Trace(batch, self.bindings)
        live.observed_prefix = True
        references: dict[tuple[float | None, bool], SupervisionContext] = {}
        measurements: list[
            tuple[Binding, Supervision, SupervisionContext, SupervisionContext]
        ] = []
        for binding, objective in zip(self.bindings, self.objectives, strict=True):
            key = (binding.decay, binding.joint)
            if key not in references:
                average = (
                    None
                    if binding.decay is None
                    else cast(
                        MovingAverage,
                        self.encoder_averages[self.decays.index(binding.decay)],
                    )
                )
                with Reference.isolate(visible.device, gradients=binding.joint):
                    replica = Reference.replica(encoder, average)
                    reference = Trace(batch, self.bindings)
                    reference.observed_prefix = True
                    reference.run(replica, visible, clean)
                    references[key] = reference.context
            measurements.append(
                (binding, cast("Supervision", objective), live.context, references[key])
            )
        output = live.run(encoder, visible, student)
        self.mask_step += 1
        return SupervisedPass(
            output,
            live.context,
            batch,
            measurements,
            Readouts(live.context, None, {}),
            self.diagnostics,
            self.coverage,
            self.mask_seed + self.mask_step,
        )

    def forward(
        self,
        encoder: nn.Module,
        student: Tensor,
        clean: Tensor | None = None,
        *,
        batch: SupervisionBatch,
        classifier: nn.Module | None = None,
        encoder_kwargs: dict[str, Any] | None = None,
    ) -> SupervisedPass:
        kwargs = encoder_kwargs or {}
        if not self.training or not encoder.training or not torch.is_grad_enabled():
            empty = SupervisionContext(batch.support.new_empty((0,), dtype=torch.long))
            return SupervisedPass(
                encoder(student, **kwargs),
                empty,
                batch,
                [],
                None,
                self.diagnostics,
                self.coverage,
                batch_first=kwargs.get("batch_first") is not False,
            )
        self.VALIDATOR.validate(batch)
        self.VALIDATOR.validate_input(
            student,
            batch,
            batch_first=kwargs.get("batch_first") is not False,
            needs_classifier=self.needs_classifier,
            classifier=classifier,
        )
        self.diagnostics = {}
        self.coverage = {}
        views = Views(self, encoder, student, clean, batch, kwargs)
        measurements: list[
            tuple[Binding, Supervision, SupervisionContext, SupervisionContext]
        ] = []
        for binding, module in zip(self.bindings, self.objectives, strict=True):
            objective = cast("Supervision", module)
            source, target = objective.pair(views, binding)
            measurements.append((binding, objective, source, target))
        output = views.run()
        averages = {
            d: cast(MovingAverage, a)
            for d, a in zip(self.class_decays, self.class_averages, strict=True)
        }
        self.mask_step += 1
        readouts = Readouts(
            views.live.context, classifier if self.needs_classifier else None, averages
        )
        return SupervisedPass(
            output,
            views.live.context,
            batch,
            measurements,
            readouts,
            self.diagnostics,
            self.coverage,
            self.mask_seed + self.mask_step,
            batch_first=kwargs.get("batch_first") is not False,
        )
