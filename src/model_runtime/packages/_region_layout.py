"""Resolve one-based placement independently of growth, routing and visit order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from emperor.neuron import NeuronClusterConfig

_Point = tuple[int, int, int]
_Rule = dict[str, Any]


def _corner(value: object, label: str) -> _Point:
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{label} requires three coordinates.")
    parts = tuple(cast(tuple[object, ...] | list[object], value))
    if len(parts) != 3:
        raise ValueError(f"{label} requires three coordinates.")
    if any(type(size) is not int or size < 1 for size in parts):
        raise ValueError(f"{label} requires positive integers.")
    return cast(_Point, parts)


def _rule(value: str | _Rule) -> _Rule:
    return {"model": value} if isinstance(value, str) else value


@dataclass(frozen=True)
class RegionLayout:
    capacity: _Point
    initial: _Point
    document: dict[str, Any]

    @classmethod
    def from_grid(
        cls, grid: NeuronClusterConfig, document: dict[str, Any]
    ) -> RegionLayout:
        capacity = _corner(
            (
                grid.x_axis_total_neurons,
                grid.y_axis_total_neurons,
                grid.z_axis_total_neurons,
            ),
            "Grid",
        )
        initial = _corner(
            (
                grid.initial_x_axis_total_neurons or capacity[0],
                grid.initial_y_axis_total_neurons or capacity[1],
                grid.initial_z_axis_total_neurons or capacity[2],
            ),
            "Initial grid",
        )
        return cls(capacity, initial, document)

    def assignments(self) -> list[_Rule]:
        # Earlier boxes always win overlaps, including explicit planes/volumes
        # placed across several generated rings.
        boxes: list[_Rule] = []
        for box in self.document.get("boxes", []):
            minimum = _corner(box.get("minimum"), "Box minimum")
            maximum = _corner(box.get("maximum"), "Box maximum")
            if any(
                not low <= high <= cap
                for low, high, cap in zip(minimum, maximum, self.capacity, strict=True)
            ):
                raise ValueError("Box requires minimum <= maximum <= grid capacity.")
            boxes.append(dict(box, minimum=minimum, maximum=maximum))
        if {"core", "rings", "shells", "distribute", "planes"} & self.document.keys():
            boxes.extend(self._centered())
        if "default" in self.document:
            boxes.append(
                dict(
                    _rule(self.document["default"]),
                    minimum=(1, 1, 1),
                    maximum=self.capacity,
                )
            )
        if not boxes:
            raise ValueError("Provide at least one core, ring, shell, box or default.")
        return boxes

    def _centered(self) -> list[_Rule]:
        shells = "shells" in self.document
        if shells and ("rings" in self.document or "planes" in self.document):
            raise ValueError("Use either planar rings or three-dimensional shells.")
        margins = tuple(
            maximum - initial
            for maximum, initial in zip(self.capacity, self.initial, strict=True)
        )
        mode = "shells" if shells else "rings"
        participating = margins if shells else margins[:2]
        if mode in self.document or "distribute" in self.document:
            if len(set(participating)) != 1 or margins[0] % 2:
                raise ValueError(
                    f"Complete {mode} require equal margins and matching parity."
                )
        count = margins[0] // 2
        steps = self._assign_steps(mode, count)
        if "core" in self.document:
            steps[0] = self.document["core"]
        if "planes" in self.document and not steps:
            raise ValueError("planes requires a core, ring or distribution assignment.")
        if "distribute" in self.document:
            # A band endpoint already covers all radii since its predecessor.
            # Only the innermost box needs protection when core was omitted.
            steps.setdefault(0, self.document.get("default", {}))
            return [self._box(radius, value) for radius, value in sorted(steps.items())]
        # Nested boxes fill outwards. Close a skipped range with its own
        # fallback before an outer assignment can cover that range.
        boxes: list[_Rule] = []
        previous = -1
        for radius, value in sorted(steps.items()):
            if radius > previous + 1:
                boxes.append(self._box(radius - 1, self.document.get("default", {})))
            boxes.append(self._box(radius, value))
            previous = radius
        return boxes

    def _box(self, radius: int, value: str | _Rule) -> _Rule:
        lows: list[int] = []
        highs: list[int] = []
        for capacity, initial in zip(self.capacity, self.initial, strict=True):
            start = (capacity - initial) // 2 + 1
            lows.append(start - radius)
            highs.append(start + initial - 1 + radius)
        if "shells" not in self.document:
            planes = self.document.get("planes", "middle")
            if planes == "all":
                lows[2], highs[2] = 1, self.capacity[2]
            elif planes == "middle" and self.capacity[2] % 2:
                lows[2] = highs[2] = self.capacity[2] // 2 + 1
            else:
                raise ValueError(
                    "Choose planes='all' or 'middle' on an odd-depth grid."
                )
        return dict(_rule(value), minimum=tuple(lows), maximum=tuple(highs))

    def _assign_steps(self, mode: str, count: int) -> dict[int, str | _Rule]:
        explicit = {
            int(key): value for key, value in self.document.get(mode, {}).items()
        }
        if any(index > count for index in explicit):
            raise ValueError(f"Grid has room for only {count} complete {mode}.")
        choices = self.document.get("distribute", [])
        if not choices:
            return explicit
        if len(choices) > count:
            raise ValueError(f"More distribution entries than available {mode}.")
        # Give each choice a contiguous band. Inner choices receive any
        # remainder first. Keep only the outer endpoint of each band so large
        # sparse grids cost O(named bands + explicit assignments).
        width, extra = divmod(count, len(choices))
        steps = dict(explicit)
        end = 0
        for index, choice in enumerate(choices):
            start = end + 1
            end += width + int(index < extra)
            for radius in explicit:
                if start < radius <= end:
                    steps.setdefault(radius - 1, choice)
            steps.setdefault(end, choice)
        return steps
