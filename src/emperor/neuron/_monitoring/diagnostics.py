from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

if TYPE_CHECKING:
    from typing import Literal, Protocol

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._trace import NeuronClusterTrace

    class _CoordinateRows(Protocol):
        def unique(
            self, *, dim: int | None, return_inverse: Literal[True]
        ) -> tuple[Tensor, Tensor]: ...


@dataclass(frozen=True)
class NeuronObservation:
    trace: "NeuronClusterTrace"
    auxiliary_loss: Tensor

    @classmethod
    def capture(
        cls,
        trace: "NeuronClusterTrace",
        total_loss: Tensor,
        incoming_loss: Tensor | None,
        *,
        shared_trace: bool,
    ) -> "NeuronObservation":
        contribution = total_loss.detach()
        if incoming_loss is not None:
            contribution = contribution - incoming_loss
        else:
            contribution = contribution.clone()
        return cls(deepcopy(trace) if shared_trace else trace, contribution)


@dataclass(frozen=True)
class RouteDiagnosticMetrics:
    route_depth: Tensor
    recurrent_steps: float
    escape_fraction: Tensor
    valid_fraction: Tensor
    halted_fraction: Tensor
    active_neuron_count: Tensor
    survival: Tensor


@dataclass(frozen=True)
class EntryRoutingMetrics:
    mean_entropy: Tensor
    marginal_entropy: Tensor
    coefficient_of_variation: Tensor


@dataclass(frozen=True)
class StructureMetrics:
    neuron_count: float
    capacity: float
    fill_fraction: float
    growth_pressure: Tensor | None
    pruning_pressure: Tensor | None
    total_growths: float | None
    budget_remaining: float | None
    cooldown_remaining: float | None


class NeuronDiagnostics:
    @classmethod
    def calculate_structure(cls, cluster: "NeuronCluster") -> StructureMetrics:
        neuron_count = float(len(cluster.cluster))
        capacity = float(
            cluster.x_axis_total_neurons
            * cluster.y_axis_total_neurons
            * cluster.z_axis_total_neurons
        )
        growth_count = getattr(cluster, "total_growth_count", None)
        total_growths = float(growth_count.item()) if growth_count is not None else None
        budget_remaining = None
        if total_growths is not None and cluster.max_total_growths is not None:
            budget_remaining = cluster.max_total_growths - total_growths
        cooldown_remaining = None
        elapsed = getattr(cluster, "forwards_since_last_growth", None)
        if elapsed is not None and cluster.growth_cooldown_steps is not None:
            cooldown_remaining = float(
                max(cluster.growth_cooldown_steps - int(elapsed), 0)
            )
        return StructureMetrics(
            neuron_count=neuron_count,
            capacity=capacity,
            fill_fraction=neuron_count / capacity if capacity > 0 else 0.0,
            growth_pressure=cls._counter_pressure(
                cluster, "batch_counter", cluster.growth_threshold
            ),
            pruning_pressure=cls._counter_pressure(
                cluster, "atrophy_counter", cluster.pruning_threshold
            ),
            total_growths=total_growths,
            budget_remaining=budget_remaining,
            cooldown_remaining=cooldown_remaining,
        )

    @staticmethod
    def _counter_pressure(
        cluster: "NeuronCluster", counter_name: str, threshold: int | None
    ) -> Tensor | None:
        if not threshold:
            return None
        counters = [
            counter.detach()
            for neuron in cluster.cluster.values()
            if isinstance(counter := getattr(neuron, counter_name, None), Tensor)
        ]
        return torch.stack(counters).float() / threshold if counters else None

    @classmethod
    def calculate_route(
        cls,
        trace: "NeuronClusterTrace",
    ) -> RouteDiagnosticMetrics | None:
        if trace.entry_active_mask.numel() == 0:
            return None
        route_depth = trace.entry_active_mask.detach().float()
        survival_stages = [route_depth.mean()]
        escape_masks = [trace.entry_escape_mask]
        valid_masks = [trace.entry_valid_mask]
        for route_step in trace.steps:
            active = route_step.active_mask.detach().float()
            route_depth = route_depth + active
            survival_stages.append(active.mean())
            escape_masks.append(route_step.escape_mask)
            valid_masks.append(route_step.valid_mask)
        final_halt_mask = (
            trace.steps[-1].halt_mask if trace.steps else trace.entry_halt_mask
        )
        return RouteDiagnosticMetrics(
            route_depth=route_depth,
            recurrent_steps=float(len(trace.steps)),
            escape_fraction=cls._average_mask_fraction(escape_masks),
            valid_fraction=cls._average_mask_fraction(valid_masks),
            halted_fraction=final_halt_mask.detach().float().mean(),
            active_neuron_count=cls._count_active_neurons(trace),
            survival=torch.stack(survival_stages),
        )

    @staticmethod
    def calculate_winner_act(trace: "NeuronClusterTrace") -> dict[str, Tensor]:
        scored = trace.entry_gate_scored_mask
        if scored is None or not scored.numel():
            return {}
        threshold = trace.entry_threshold_halt_mask
        forced = trace.entry_forced_halt_mask
        assert threshold is not None and forced is not None
        scores_per_image = scored.long()
        escaped = trace.entry_escape_mask.gather(
            1, trace.entry_chosen_branch_indices[:, None]
        ).squeeze(1)
        for step in trace.steps:
            assert step.gate_scored_mask is not None
            assert step.threshold_halt_mask is not None
            assert step.forced_halt_mask is not None
            scores_per_image = scores_per_image + step.gate_scored_mask
            threshold = threshold | step.threshold_halt_mask
            forced = forced | step.forced_halt_mask
            escaped = escaped | step.escape_mask.gather(
                1, step.chosen_branch_indices[:, None]
            ).squeeze(1)

        # A crossing takes the remainder. A later escape discards every
        # score on that image, even scores from a different winning site.
        contributing = (scores_per_image - threshold.long()).masked_fill(escaped, 0)
        return {
            "gate_scored_count": scores_per_image.sum().float(),
            "contributing_score_count": contributing.sum().float(),
            "threshold_halt_count": threshold.sum().float(),
            "forced_halt_count": forced.sum().float(),
            "winner_escape_count": escaped.sum().float(),
        }

    @classmethod
    def calculate_entry_routing(
        cls,
        trace: "NeuronClusterTrace",
    ) -> EntryRoutingMetrics | None:
        gates = trace.entry_probabilities.detach()
        # Signed centroid gates are valid routing weights but cannot define a
        # probability distribution. Omit only the probability metrics.
        if not gates.numel() or not (torch.isfinite(gates) & (gates >= 0)).all():
            return None
        if gates.size(-1) == 1:
            normalized = (gates > 0).float()
            mean_entropy = normalized.new_zeros(())
        else:
            if gates.dtype != torch.float64:
                gates = gates.float()
            # Bound the sum before normalizing and retain tiny positive masses.
            # Ordinary probabilities already fit in [0, 1].
            scaled = gates / gates.amax(dim=-1, keepdim=True).clamp_min(1)
            mass = scaled.sum(dim=-1, keepdim=True)
            normalized = (scaled / mass.masked_fill(mass == 0, 1)).float()
            mean_entropy = cls._distribution_entropy(normalized, dimension=-1).mean()
        marginal_entry_probabilities = cls._entry_destination_mass(trace, normalized)
        marginal_entry_probabilities = (
            marginal_entry_probabilities
            / marginal_entry_probabilities.sum().clamp_min(1e-9)
        )
        return EntryRoutingMetrics(
            mean_entropy=mean_entropy,
            marginal_entropy=cls._distribution_entropy(
                marginal_entry_probabilities,
                dimension=-1,
            ),
            coefficient_of_variation=(
                marginal_entry_probabilities.std(correction=0)
                / marginal_entry_probabilities.mean().clamp_min(1e-6)
            ),
        )

    @classmethod
    def _entry_destination_mass(
        cls, trace: "NeuronClusterTrace", normalized_probabilities: Tensor
    ) -> Tensor:
        entry_count = trace.entry_coordinates.shape[0]
        coordinates = torch.cat(
            (trace.entry_coordinates, trace.entry_selected_coordinates.reshape(-1, 3))
        )
        count, coordinate_indices = cls._coordinate_groups(coordinates)
        destination_mass = normalized_probabilities.new_zeros(count).scatter_add(
            0, coordinate_indices[entry_count:], normalized_probabilities.flatten()
        )
        return destination_mass[coordinate_indices[:entry_count]]

    @staticmethod
    def _coordinate_groups(coordinates: Tensor) -> tuple[int, Tensor]:
        # Sorting row tensors dominates larger CPU traces. Pack three offsets
        # into one signed int64 when each fits in 21 bits. Compute the span in
        # Python so even the full int64 range cannot overflow the guard.
        if (
            coordinates.device.type == "cpu"
            and coordinates.dtype == torch.int64
            and coordinates.size(0) >= 16
        ):
            minimum, maximum = torch.aminmax(coordinates)
            origin = int(minimum)
            radix = int(maximum) - origin + 1
            if radix <= 2**21:
                x, y, z = coordinates.unbind(1)
                keys = ((x - origin) * radix + (y - origin)) * radix + (z - origin)
                groups, indices = cast("_CoordinateRows", keys).unique(
                    dim=None, return_inverse=True
                )
                return groups.numel(), indices
        groups, indices = cast("_CoordinateRows", coordinates).unique(
            dim=0, return_inverse=True
        )
        return groups.size(0), indices

    @staticmethod
    def valid_coordinates(
        trace: "NeuronClusterTrace",
    ) -> Iterator[tuple[Tensor, Tensor]]:
        yield trace.entry_selected_coordinates, trace.entry_valid_mask
        for route_step in trace.steps:
            yield route_step.selected_coordinates, route_step.valid_mask

    @classmethod
    def _selected_coordinates(
        cls, trace: "NeuronClusterTrace"
    ) -> tuple[Tensor, Tensor]:
        stages = tuple(cls.valid_coordinates(trace))
        if len(stages) == 1:
            return stages[0]
        # Stages can have different widths. Flatten before joining to select
        # valid rows once, avoiding a device synchronization for every stage.
        coordinates = torch.cat([rows.reshape(-1, 3) for rows, _ in stages])
        valid = torch.cat([mask.flatten() for _, mask in stages])
        return coordinates, valid

    @classmethod
    def neuron_utilization(
        cls, trace: "NeuronClusterTrace", width: int, height: int
    ) -> Tensor:
        # Grid capacity can dwarf the occupied sites. Keep it on the host and
        # transfer only the projected destinations for this observation.
        grid = torch.zeros(width, height, device="cpu")
        coordinates, valid = cls._selected_coordinates(trace)
        cls.accumulate_coordinate_counts(grid, coordinates, valid)
        return grid / grid.max().clamp_min(1e-6)

    @staticmethod
    def accumulate_coordinate_counts(
        utilization_grid: Tensor,
        coordinates: Tensor,
        valid_mask: Tensor,
    ) -> None:
        if utilization_grid.numel() == 0:
            return
        width, height = utilization_grid.shape
        x, y, _ = coordinates.detach().long().unbind(-1)
        included = (
            valid_mask.detach().bool()
            & (x >= 1)
            & (x <= width)
            & (y >= 1)
            & (y <= height)
        )
        indices = ((x - 1) * height + y - 1).masked_fill_(~included, -1)
        flat = indices.flatten().to(utilization_grid.device)
        # Masked slots contribute zero at a safe index.
        hits = (flat >= 0).to(utilization_grid.dtype)
        utilization_grid.view(-1).index_add_(0, flat.clamp_min_(0), hits)

    @staticmethod
    def _average_mask_fraction(masks: list[Tensor]) -> Tensor:
        nonempty_mask_fractions = [
            mask.detach().float().mean() for mask in masks if mask.numel() > 0
        ]
        if len(nonempty_mask_fractions) == 1:
            return nonempty_mask_fractions[0]
        return (
            torch.stack(nonempty_mask_fractions).mean()
            if nonempty_mask_fractions
            else torch.zeros(())
        )

    @classmethod
    def _count_active_neurons(cls, trace: "NeuronClusterTrace") -> Tensor:
        coordinates, valid = cls._selected_coordinates(trace)
        coordinates = coordinates[valid.bool()]
        if not coordinates.numel():
            return torch.zeros(())
        count, _ = cls._coordinate_groups(coordinates)
        return torch.tensor(float(count))

    @staticmethod
    def _distribution_entropy(
        distribution: Tensor,
        dimension: int,
    ) -> Tensor:
        clamped_distribution = distribution.clamp_min(1e-9)
        return -(clamped_distribution.log() * distribution).sum(dim=dimension)
