from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

if TYPE_CHECKING:
    from typing import Literal, Protocol, overload

    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._trace import NeuronClusterTrace

    class _CoordinateRows(Protocol):
        @overload
        def unique(
            self, *, dim: int, return_inverse: Literal[True]
        ) -> tuple[Tensor, Tensor]: ...

        @overload
        def unique(
            self, *, dim: int, return_inverse: Literal[False] = False
        ) -> Tensor: ...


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
        for route_step in trace.steps:
            route_depth = route_depth + route_step.active_mask.detach().float()
        escape_masks = [trace.entry_escape_mask] + [
            route_step.escape_mask for route_step in trace.steps
        ]
        valid_masks = [trace.entry_valid_mask] + [
            route_step.valid_mask for route_step in trace.steps
        ]
        final_halt_mask = (
            trace.steps[-1].halt_mask if trace.steps else trace.entry_halt_mask
        )
        survival_stages = [trace.entry_active_mask.detach().float().mean()]
        survival_stages.extend(
            route_step.active_mask.detach().float().mean() for route_step in trace.steps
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
        entry_probabilities = trace.entry_probabilities.detach().float()
        if entry_probabilities.numel() == 0:
            return None
        normalized_entry_probabilities = entry_probabilities / entry_probabilities.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-9)
        per_sample_entry_entropy = cls._distribution_entropy(
            normalized_entry_probabilities,
            dimension=-1,
        )
        marginal_entry_probabilities = cls._entry_destination_mass(
            trace, normalized_entry_probabilities
        )
        marginal_entry_probabilities = (
            marginal_entry_probabilities
            / marginal_entry_probabilities.sum().clamp_min(1e-9)
        )
        return EntryRoutingMetrics(
            mean_entropy=per_sample_entry_entropy.mean(),
            marginal_entropy=cls._distribution_entropy(
                marginal_entry_probabilities,
                dimension=-1,
            ),
            coefficient_of_variation=(
                marginal_entry_probabilities.std(correction=0)
                / marginal_entry_probabilities.mean().clamp_min(1e-6)
            ),
        )

    @staticmethod
    def _entry_destination_mass(
        trace: "NeuronClusterTrace", normalized_probabilities: Tensor
    ) -> Tensor:
        entry_count = trace.entry_coordinates.shape[0]
        coordinates = torch.cat(
            (trace.entry_coordinates, trace.entry_selected_coordinates.reshape(-1, 3))
        )
        unique_coordinates, coordinate_indices = cast(
            "_CoordinateRows", coordinates
        ).unique(dim=0, return_inverse=True)
        destination_mass = normalized_probabilities.new_zeros(
            unique_coordinates.shape[0]
        ).scatter_add(
            0, coordinate_indices[entry_count:], normalized_probabilities.flatten()
        )
        return destination_mass[coordinate_indices[:entry_count]]

    @staticmethod
    def valid_coordinates(
        trace: "NeuronClusterTrace",
    ) -> Iterator[tuple[Tensor, Tensor]]:
        yield trace.entry_selected_coordinates, trace.entry_valid_mask
        for route_step in trace.steps:
            yield route_step.selected_coordinates, route_step.valid_mask

    @classmethod
    def neuron_utilization(
        cls, trace: "NeuronClusterTrace", width: int, height: int
    ) -> Tensor:
        grid = torch.zeros(width, height)
        for coordinates, valid_mask in cls.valid_coordinates(trace):
            cls.accumulate_coordinate_counts(grid, coordinates, valid_mask)
        return grid / grid.max().clamp_min(1e-6)

    @staticmethod
    def accumulate_coordinate_counts(
        utilization_grid: Tensor,
        coordinates: Tensor,
        valid_mask: Tensor,
    ) -> None:
        valid_coordinates = (
            coordinates.detach()[valid_mask.detach().bool()].reshape(-1, 3).cpu()
        )
        if valid_coordinates.numel() == 0:
            return
        x_indices = valid_coordinates[:, 0].long() - 1
        y_indices = valid_coordinates[:, 1].long() - 1
        coordinates_in_range_mask = (
            (x_indices >= 0)
            & (x_indices < utilization_grid.shape[0])
            & (y_indices >= 0)
            & (y_indices < utilization_grid.shape[1])
        )
        x_indices = x_indices[coordinates_in_range_mask]
        y_indices = y_indices[coordinates_in_range_mask]
        if x_indices.numel() == 0:
            return
        flattened_coordinate_indices = x_indices * utilization_grid.shape[1] + y_indices
        utilization_grid.view(-1).index_add_(
            0,
            flattened_coordinate_indices,
            torch.ones_like(
                flattened_coordinate_indices,
                dtype=utilization_grid.dtype,
            ),
        )

    @staticmethod
    def _average_mask_fraction(masks: list[Tensor]) -> Tensor:
        nonempty_mask_fractions = [
            mask.detach().float().mean() for mask in masks if mask.numel() > 0
        ]
        return (
            torch.stack(nonempty_mask_fractions).mean()
            if nonempty_mask_fractions
            else torch.zeros(())
        )

    @classmethod
    def _count_active_neurons(cls, trace: "NeuronClusterTrace") -> Tensor:
        active_coordinate_rows: list[Tensor] = []
        for selected_coordinates, valid_mask in cls.valid_coordinates(trace):
            valid_coordinates = selected_coordinates[valid_mask.bool()]
            if valid_coordinates.numel() > 0:
                active_coordinate_rows.append(valid_coordinates.reshape(-1, 3))
        if not active_coordinate_rows:
            return torch.zeros(())
        coordinates = cast("_CoordinateRows", torch.cat(active_coordinate_rows))
        unique_active_coordinates = coordinates.unique(dim=0)
        return torch.tensor(float(unique_active_coordinates.shape[0]))

    @staticmethod
    def _distribution_entropy(
        distribution: Tensor,
        dimension: int,
    ) -> Tensor:
        clamped_distribution = distribution.clamp_min(1e-9)
        return -(clamped_distribution.log() * distribution).sum(dim=dimension)
