from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.neuron._cluster.birth import NeuronBirth
from emperor.neuron._cluster.counters import GrowthCounters
from emperor.neuron._cluster.routing.state import IndexRows, NeuronClusterForwardContext

if TYPE_CHECKING:
    from collections.abc import Iterator

    from emperor.neuron._cluster.counters import GrowthCounterBaseline
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.neuron._neuron.core import Neuron


class ClusterPlasticityDelegate:
    """Apply growth and pruning while keeping counters on the owner."""

    def __init__(
        self,
        owner: NeuronCluster,
        topology: ClusterTopologyDelegate,
    ) -> None:
        self.__owner = owner
        self.__topology = topology
        self.counters = GrowthCounters(owner)
        self.birth = NeuronBirth(owner)

    def check_neuron_growth(
        self,
        growth_counter_baseline: GrowthCounterBaseline | None,
        forward_context: NeuronClusterForwardContext,
    ) -> None:
        if self.__owner.growth_threshold is None:
            return

        synchronized_batch_counters = self.counters.synchronize_batches(
            growth_counter_baseline
        )
        synchronized_escape_counts = self.counters.synchronize_escapes(
            growth_counter_baseline
        )
        if self.counters.is_distributed():
            self.__owner.growth_counters_are_global = True

        if self.__owner.growth_local_maturity_flag:
            self.counters.synchronize_maturity(growth_counter_baseline)
            self.__refresh_routed_warmup()

        if self.__has_exhausted_growth_budget():
            return
        if self.__is_within_growth_cooldown_after_counting_forward():
            return

        locally_mature_neurons = (
            self.__mature_neuron_names()
            if self.__owner.growth_local_maturity_flag
            else None
        )
        for (
            saturated_neuron_name,
            saturated_neuron,
        ) in self.__saturated_neurons_by_descending_counter(
            synchronized_batch_counters, locally_mature_neurons
        ):
            if locally_mature_neurons is not None and not self.__neighborhood_is_mature(
                saturated_neuron, locally_mature_neurons
            ):
                continue
            growth_position = self.__find_closest_empty_connection(
                saturated_neuron_name,
                synchronized_escape_counts,
            )
            if growth_position is None:
                continue

            self.__grow_neuron_at_position(
                growth_position,
                saturated_neuron_name,
                saturated_neuron,
                forward_context,
            )
            return

    def __refresh_routed_warmup(self) -> None:
        warmup_steps = self.__owner.growth_warmup_steps
        if warmup_steps is None:
            return
        for neuron in self.__owner.cluster.values():
            remaining = getattr(neuron, "warmup_remaining_steps", None)
            if remaining is not None:
                remaining.copy_(
                    (warmup_steps - neuron.routed_training_calls).clamp_min(0)
                )

    def __mature_neuron_names(self) -> set[str]:
        ready: set[str] = set()
        assert self.__owner.growth_threshold is not None
        for name, neuron in self.__owner.cluster.items():
            if int(neuron.routed_training_calls) < self.__owner.growth_threshold:
                continue
            schedule = neuron.nucleus.processing_iteration_schedule
            if schedule is None or schedule.complete:
                ready.add(name)
        return ready

    def __neighborhood_is_mature(self, parent: Neuron, ready: set[str]) -> bool:
        for position in self.__connection_positions(parent):
            neighbor = self.__topology.neuron_name(*position)
            if neighbor in self.__owner.cluster and neighbor not in ready:
                return False
        return True

    def __has_exhausted_growth_budget(self) -> bool:
        if self.__owner.total_growth_count is None:
            return False
        assert self.__owner.max_total_growths is not None
        return int(self.__owner.total_growth_count) >= self.__owner.max_total_growths

    def __is_within_growth_cooldown_after_counting_forward(self) -> bool:
        if self.__owner.forwards_since_last_growth is None:
            return False
        assert self.__owner.growth_cooldown_steps is not None
        self.__owner.forwards_since_last_growth += 1
        return (
            int(self.__owner.forwards_since_last_growth)
            < self.__owner.growth_cooldown_steps
        )

    def __saturated_neurons_by_descending_counter(
        self,
        synchronized_batch_counters: dict[str, int],
        mature_neurons: set[str] | None = None,
    ) -> list[tuple[str, Neuron]]:
        assert self.__owner.growth_threshold is not None
        saturated_names = [
            neuron_name
            for neuron_name in self.__owner.cluster.keys()
            if (
                synchronized_batch_counters[neuron_name]
                >= self.__owner.growth_threshold
                if mature_neurons is None
                else neuron_name in mature_neurons
            )
        ]
        saturated_names.sort(key=synchronized_batch_counters.__getitem__, reverse=True)
        return [(name, self.__owner.cluster[name]) for name in saturated_names]

    def __find_closest_empty_connection(
        self,
        neuron_name: str,
        synchronized_escape_counts: Tensor | None,
    ) -> tuple[int, int, int] | None:
        neuron = self.__owner.cluster[neuron_name]
        origin_x, origin_y, origin_z = self.__topology.parse_neuron_name(neuron_name)

        empty_connection_positions = [
            position
            for position in self.__connection_positions(neuron)
            if self.__topology.neuron_name(*position) not in self.__owner.cluster
        ]

        if not empty_connection_positions:
            return None

        highest_escape_position = self.__most_escaped_position(
            empty_connection_positions,
            synchronized_escape_counts,
        )
        if highest_escape_position is not None:
            return highest_escape_position

        # Keep the first candidate in Terminal order when distances tie.
        closest = None
        shortest_distance = None
        for position in empty_connection_positions:
            x, y, z = position
            distance = abs(x - origin_x) + abs(y - origin_y) + abs(z - origin_z)
            if shortest_distance is None or distance < shortest_distance:
                closest = position
                shortest_distance = distance
        return closest

    def __connection_positions(self, neuron: Neuron) -> Iterator[tuple[int, int, int]]:
        for row in cast(
            IndexRows[list[list[int]]],
            neuron.terminal.neuron_connections.detach().cpu(),
        ).tolist():
            position = self.__topology.coordinate_from_row(row)
            if self.__topology.is_within_grid_capacity(position):
                yield position

    def __most_escaped_position(
        self,
        candidate_positions: list[tuple[int, int, int]],
        synchronized_escape_counts: Tensor | None,
    ) -> tuple[int, int, int] | None:
        if synchronized_escape_counts is None:
            return None
        host_escape_counts = synchronized_escape_counts.detach().cpu()
        position_escape_counts = [
            int(host_escape_counts[x - 1, y - 1, z - 1])
            for x, y, z in candidate_positions
        ]
        maximum_escape_count = max(position_escape_counts)
        if maximum_escape_count == 0:
            return None
        return candidate_positions[position_escape_counts.index(maximum_escape_count)]

    def __grow_neuron_at_position(
        self,
        growth_position: tuple[int, int, int],
        parent_name: str,
        saturated_neuron: Neuron,
        forward_context: NeuronClusterForwardContext,
    ) -> None:
        x, y, z = growth_position
        grown_neuron_name = self.__topology.neuron_name(x, y, z)
        grown_neuron = self.birth.initialize(x, y, z, saturated_neuron)
        if self.__owner.growth_local_maturity_flag:
            grown_neuron.register_buffer(
                "growth_parent_coordinate",
                grown_neuron.routed_training_calls.new_tensor(
                    self.__topology.parse_neuron_name(parent_name)
                ),
            )
        self.__owner.add_neuron(self.__owner.cluster, grown_neuron_name, grown_neuron)
        self.__start_grown_neuron_warmup(grown_neuron)
        self.__reset_escape_count(growth_position)
        self.__record_successful_growth()
        forward_context.called_neuron_names.add(grown_neuron_name)
        saturated_neuron.batch_counter.zero_()

    def __start_grown_neuron_warmup(self, neuron: Neuron) -> None:
        if self.__owner.growth_warmup_steps is None:
            return
        neuron.register_buffer(
            "warmup_remaining_steps",
            torch.tensor(
                self.__owner.growth_warmup_steps,
                dtype=torch.int64,
                device=neuron.batch_counter.device,
            ),
            persistent=True,
        )

    def __reset_escape_count(self, growth_position: tuple[int, int, int]) -> None:
        if self.__owner.escape_counts is None:
            return
        x, y, z = growth_position
        self.__owner.escape_counts[x - 1, y - 1, z - 1] = 0

    def __record_successful_growth(self) -> None:
        if self.__owner.forwards_since_last_growth is not None:
            self.__owner.forwards_since_last_growth.zero_()
        if self.__owner.total_growth_count is not None:
            self.__owner.total_growth_count += 1

    def advance_grown_neuron_warmup(self) -> None:
        if (
            self.__owner.growth_warmup_steps is None
            or self.__owner.growth_local_maturity_flag
        ):
            return
        for neuron in self.__owner.cluster.values():
            warmup_remaining_steps = getattr(
                neuron,
                "warmup_remaining_steps",
                None,
            )
            if (
                warmup_remaining_steps is not None
                and int(warmup_remaining_steps.item()) > 0
            ):
                warmup_remaining_steps -= 1

    def record_escaped_missing_positions(
        self,
        escaped_positions: list[tuple[int, int, int]],
    ) -> None:
        if (
            self.__owner.escape_counts is None
            or not self.__owner.training
            or not escaped_positions
        ):
            return
        zero_based_coordinates = (
            torch.tensor(
                escaped_positions,
                dtype=torch.long,
                device=self.__owner.escape_counts.device,
            )
            - 1
        )
        flattened_coordinate_indices = (
            zero_based_coordinates[:, 0] * self.__owner.y_axis_total_neurons
            + zero_based_coordinates[:, 1]
        ) * self.__owner.z_axis_total_neurons + zero_based_coordinates[:, 2]
        self.__owner.escape_counts.view(-1).index_add_(
            0,
            flattened_coordinate_indices,
            torch.ones_like(flattened_coordinate_indices),
        )

    def check_neuron_atrophy(
        self,
        forward_context: NeuronClusterForwardContext,
    ) -> None:
        if self.__owner.pruning_threshold is None:
            return

        self.__update_atrophy_counters(forward_context)
        synchronized_atrophy_counters = self.counters.synchronize_atrophy()
        prunable_neuron_name = self.__most_atrophied_prunable_neuron(
            synchronized_atrophy_counters
        )
        if prunable_neuron_name is None:
            return
        del self.__owner.cluster[prunable_neuron_name]

    def __update_atrophy_counters(
        self,
        forward_context: NeuronClusterForwardContext,
    ) -> None:
        for neuron_name, neuron in self.__owner.cluster.items():
            if neuron_name in forward_context.called_neuron_names:
                neuron.atrophy_counter.zero_()
            else:
                neuron.atrophy_counter += 1

    def __most_atrophied_prunable_neuron(
        self,
        synchronized_atrophy_counters: dict[str, int],
    ) -> str | None:
        protected_neuron_names = self.__entry_plane_neuron_names()
        warmup_steps = self.__owner.growth_warmup_steps
        if self.__owner.growth_local_maturity_flag and warmup_steps is not None:
            for neuron in self.__owner.cluster.values():
                parent_coordinate = getattr(neuron, "growth_parent_coordinate", None)
                if (
                    parent_coordinate is not None
                    and int(neuron.routed_training_calls) + 1 < warmup_steps
                ):
                    position = self.__topology.coordinate_from_row(
                        parent_coordinate.tolist()
                    )
                    protected_neuron_names.add(self.__topology.neuron_name(*position))
        assert self.__owner.pruning_threshold is not None
        prunable_neuron_names = [
            neuron_name
            for neuron_name in self.__owner.cluster.keys()
            if neuron_name not in protected_neuron_names
            and synchronized_atrophy_counters[neuron_name]
            >= self.__owner.pruning_threshold
        ]
        if not prunable_neuron_names:
            return None
        return max(
            sorted(prunable_neuron_names),
            key=synchronized_atrophy_counters.__getitem__,
        )

    def __entry_plane_neuron_names(self) -> set[str]:
        return {
            self.__topology.neuron_name(int(x), int(y), int(z))
            for x, y, z in cast(
                IndexRows[list[list[int]]],
                self.__owner.entry_coordinates.detach().cpu(),
            ).tolist()
        }
