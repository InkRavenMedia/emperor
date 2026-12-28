"""Viability checks for source steps before allocating a supervision head."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, cast

from emperor.supervision._options import FrequencyOptions

if TYPE_CHECKING:
    from torch import nn

    from emperor.layers import RecurrentIterationSchedule
    from emperor.supervision._binding import Binding
    from emperor.supervision._config import TemporalSupervisionConfig

    class AnswerWindow(Protocol):
        """The resolved schedule bounds, independent of the live forward counter."""

        @property
        def maximum_tracked_updates(self) -> int: ...

        def tracked_answer_windows(self) -> Iterator[range]: ...


class RecurrentSupervisionValidationMixin:
    @classmethod
    def validate_gradient_window(
        cls, binding: Binding, modules: dict[str, nn.Module]
    ) -> None:
        """A child projection inherits the answer window of its enclosing step."""

        target = binding.target_path
        paths = binding.paths if target is None else (*binding.paths, target)
        recurrent_owners: dict[str, str] = {}
        low_paths: set[str] = set()
        checked: set[RecurrentIterationSchedule] = set()
        for path in paths:
            parts = path.split(".")
            for index in range(len(parts), 0, -1):
                prefix = ".".join(parts[:index])
                if (
                    getattr(modules.get(prefix), "supervision_site", None)
                    != "RECURRENT"
                ):
                    continue
                owner = modules.get(prefix.rpartition(".")[0])
                schedule: RecurrentIterationSchedule | None = getattr(
                    owner, "recurrent_iteration_schedule", None
                )
                if schedule is None:
                    continue
                # Subclasses can add unmasked memory. Require an explicit state
                # contract on each supported step, never inherit it by accident.
                if not vars(type(modules[prefix])).get("supervision_state_fields"):
                    raise ValueError(
                        f"{binding.identity} at {prefix} requires a standard, TRM or HRM state layout. Choose a completed output outside the reasoning loop."
                    )
                recurrent_owners[path] = prefix
                if schedule.iteration_unit == "high_cycle":
                    low = prefix + ".low_model"
                    if path == low or path.startswith(low + "."):
                        if path == target:
                            raise ValueError(
                                f"{binding.identity} cannot target HRM low states at {path}. Choose high_model."
                            )
                        low_paths.add(path)
                        break
                if path != target and schedule not in checked:
                    cls.validate_answer_schedule(binding, path, schedule.bounds)
                    checked.add(schedule)
                break
        if target is not None and recurrent_owners.get(target) != recurrent_owners.get(
            binding.paths[0]
        ):
            raise ValueError(
                f"{binding.identity} at {binding.paths[0]} needs target_path in the same recurrent block."
            )
        if low_paths and len(low_paths) == len(binding.paths):
            raise ValueError(
                f"{binding.identity} at {binding.cfg.path} only selects HRM low states. Choose high_model."
            )

    @staticmethod
    def validate_answer_schedule(
        binding: Binding, path: str, schedule: AnswerWindow
    ) -> None:
        cfg = binding.cfg
        location = f"{binding.identity} at {path}"
        minimum = maximum = 0
        if binding.temporal and binding.target_path is None:
            temporal = cast("TemporalSupervisionConfig", cfg)
            offsets = temporal.prediction_horizons or (1,)
            weights = temporal.future_weights or (1.0,) * len(offsets)
            horizons = tuple(i for i, w in zip(offsets, weights, strict=True) if w > 0)
            minimum, maximum = min(horizons), max(horizons)
        if schedule.maximum_tracked_updates <= maximum:
            raise ValueError(
                f"{location} needs at least {maximum + 1} answer updates in the gradient window, got {schedule.maximum_tracked_updates}."
            )
        if (
            cfg.frequency in (FrequencyOptions.EVERY, FrequencyOptions.RANDOM)
            and cfg.event_weights is None
        ):
            return

        remaining = set(cfg.steps or ())
        furthest = -1
        for window in schedule.tracked_answer_windows():
            if len(window) <= minimum:
                continue
            latest = window[-1] - minimum
            eligible: range | tuple[int, ...]
            if cfg.steps is not None:
                eligible = tuple(
                    step for step in cfg.steps if window.start <= step <= latest
                )
                remaining.difference_update(eligible)
            elif cfg.frequency is FrequencyOptions.LAST and cfg.event_weights is None:
                eligible = (latest,)
            else:
                stride = cfg.interval or 1
                first = window.start + (-window.start) % stride
                eligible = range(first, latest + 1, stride)
            if not eligible:
                continue
            event_weights = cfg.event_weights
            if event_weights is not None:
                last = eligible[-1] if isinstance(eligible, range) else max(eligible)
                if len(event_weights) < last:
                    raise ValueError(
                        f"{location} requires event_weights through update {last}."
                    )
                participating = tuple(
                    step for step in eligible if event_weights[step - 1] > 0
                )
                if not participating:
                    continue
                earliest = (
                    participating[-1]
                    if cfg.frequency is FrequencyOptions.LAST
                    else min(participating)
                )
            else:
                earliest = eligible[0] if isinstance(eligible, range) else min(eligible)
            furthest = max(furthest, window[-1] - earliest)

        if remaining:
            raise ValueError(
                f"{location} has no eligible gradient window for steps {sorted(remaining)} and the requested horizon."
            )
        if furthest < 0 and cfg.event_weights is not None:
            raise ValueError(
                f"{location} requires positive event_weights at eligible updates in the gradient window."
            )
        if furthest < maximum:
            raise ValueError(
                f"{location} has no eligible source in the gradient window for the selected frequency and horizon {maximum}."
            )
