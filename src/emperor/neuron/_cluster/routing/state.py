from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, TypeVar, cast

import torch
from torch import Tensor

from emperor.neuron._cluster.routing.halting import NeuronHaltingLifecycle
from emperor.neuron._trace import NeuronClusterTrace

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from emperor.halting import HaltingStateBase, StoppingSession
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.balance import NeuronRoutingBalance
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.neuron._terminal.core import RouteObserver


_Rows = TypeVar("_Rows")


class IndexRows(Protocol[_Rows]):
    tolist: Callable[[], _Rows]


@dataclass
class NeuronClusterRouteState:
    hidden: Tensor
    positions: Tensor
    active_mask: Tensor
    escaped_mask: Tensor
    final_mask: Tensor
    halting_state: HaltingStateBase | None
    loss: Tensor
    trace: NeuronClusterTrace | None = None
    beam_path_probabilities: Tensor | None = None
    final_hop: bool = False


@dataclass(frozen=True)
class CollectedRoutes:
    probabilities: Tensor | None
    coordinates: Tensor | None
    called_mask: Tensor
    missing_mask: Tensor
    loss: Tensor


@dataclass(frozen=True)
class DestinationGroups:
    selections: dict[str, list[tuple[int, int]]]
    valid: Tensor
    escapes: Tensor

    @classmethod
    def collect(
        cls, topology: ClusterTopologyDelegate, coordinates: Tensor, active: Tensor
    ) -> tuple[DestinationGroups, list[tuple[int, int, int]]]:
        # Membership can change between calls. Resolve each distinct coordinate
        # once per call, preserving first encounter order and repeated slots.
        names: dict[tuple[int, int, int], str | None] = {}
        selections: dict[str, list[tuple[int, int]]] = {}
        missing: list[tuple[int, int, int]] = []
        batch, width = coordinates.shape[:2]
        occupied = [False] * (batch * width)
        destinations = cast(
            IndexRows[list[list[list[int]]]], coordinates.detach()
        ).tolist()
        active_rows = cast(IndexRows[list[bool]], active.detach()).tolist()
        for row, called in enumerate(active_rows):
            if not called:
                continue
            for slot, values in enumerate(destinations[row]):
                coordinate = topology.coordinate_from_row(values)
                if coordinate not in names:
                    names[coordinate] = (
                        topology.neuron_name(*coordinate)
                        if topology.is_valid_coordinate(coordinate)
                        else None
                    )
                name = names[coordinate]
                if name is None:
                    if topology.is_within_grid_capacity(coordinate):
                        missing.append(coordinate)
                    continue
                selections.setdefault(name, []).append((row, slot))
                occupied[row * width + slot] = True

        valid = torch.tensor(
            occupied, dtype=torch.bool, device=coordinates.device
        ).view(batch, width)
        escapes = active.to(valid)[:, None] & ~valid
        return cls(selections, valid, escapes), missing

    def indices(self, device: torch.device) -> Iterator[tuple[str, Tensor, Tensor]]:
        for name, selections in self.selections.items():
            pairs = torch.tensor(selections, dtype=torch.long, device=device)
            rows, slots = pairs.unbind(1)
            yield name, rows, slots


@dataclass
class NeuronClusterForwardContext:
    called_neuron_names: set[str] = field(default_factory=set[str])
    processing_loss: Tensor | None = None
    routing_balance: NeuronRoutingBalance | None = None
    stopping: StoppingSession | None = None

    @property
    def observe_routes(self) -> RouteObserver | None:
        return (
            self.routing_balance.observe if self.routing_balance is not None else None
        )

    def add_routing_loss(self, loss: Tensor) -> Tensor:
        if self.routing_balance is None:
            return loss
        return loss + self.routing_balance.get_weighted_loss(loss.new_zeros(()))


class RouteStateDelegate:
    def __init__(
        self,
        owner: NeuronCluster,
        topology: ClusterTopologyDelegate,
    ) -> None:
        self.__owner = owner
        self.__topology = topology

    def ensure_route_buffers(
        self,
        probabilities: Tensor | None,
        selected_coords: Tensor | None,
        route_probabilities: Tensor,
        hidden: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if probabilities is not None and selected_coords is not None:
            common_dtype = torch.promote_types(
                probabilities.dtype, route_probabilities.dtype
            )
            return probabilities.to(dtype=common_dtype), selected_coords

        batch_size = hidden.shape[0]
        top_k = route_probabilities.shape[1]
        return (
            route_probabilities.new_zeros((batch_size, top_k)),
            torch.zeros(
                batch_size,
                top_k,
                3,
                dtype=torch.long,
                device=hidden.device,
            ),
        )

    @staticmethod
    def promote_floating_values(
        destination: Tensor, values: Tensor
    ) -> tuple[Tensor, Tensor]:
        common_dtype = torch.promote_types(destination.dtype, values.dtype)
        return destination.to(dtype=common_dtype), values.to(dtype=common_dtype)

    def weighted_branch_candidate(
        self,
        branch_outputs: Tensor,
        probabilities: Tensor,
    ) -> Tensor:
        return (branch_outputs * probabilities.unsqueeze(-1)).sum(dim=1)

    def gather_branch_mask(
        self,
        branch_mask: Tensor,
        branch_indices: Tensor,
    ) -> Tensor:
        batch_indices = torch.arange(
            branch_mask.shape[0],
            device=branch_mask.device,
        )
        return branch_mask[batch_indices, branch_indices]

    def maybe_update_halting_state(
        self,
        previous_state: HaltingStateBase | None,
        current_hidden: Tensor,
        weighted_candidate: Tensor,
        update_mask: Tensor,
        *,
        final_step: bool = False,
    ) -> tuple[HaltingStateBase | None, Tensor]:
        return NeuronHaltingLifecycle.update(
            self.__owner.halting_model,
            previous_state,
            current_hidden,
            weighted_candidate,
            update_mask,
            final_step=final_step,
        )

    def maybe_finalize_cluster_halting(
        self,
        route_state: NeuronClusterRouteState,
    ) -> NeuronClusterRouteState:
        if self.__owner.halting_model is None or route_state.halting_state is None:
            return route_state

        finalized_hidden, ponder_loss = NeuronHaltingLifecycle.finalize(
            self.__owner.halting_model,
            route_state.halting_state,
            route_state.hidden,
            route_state.beam_path_probabilities,
        )
        finalized_hidden = torch.where(
            route_state.final_mask.unsqueeze(-1),
            route_state.hidden,
            finalized_hidden,
        )
        return NeuronClusterRouteState(
            hidden=finalized_hidden,
            positions=route_state.positions,
            active_mask=route_state.active_mask,
            escaped_mask=route_state.escaped_mask,
            final_mask=route_state.final_mask,
            halting_state=route_state.halting_state,
            loss=self.accumulate_auxiliary_loss(
                route_state.loss,
                ponder_loss,
            ),
            trace=route_state.trace,
            beam_path_probabilities=route_state.beam_path_probabilities,
        )

    def accumulate_auxiliary_loss(
        self,
        loss: Tensor,
        auxiliary_loss: Tensor,
    ) -> Tensor:
        return loss + auxiliary_loss

    def group_indices_by_position(
        self,
        positions: Tensor,
        row_mask: Tensor,
    ) -> dict[str, list[int]]:
        by_position: dict[tuple[int, int, int], list[int]] = {}
        position_rows = cast(IndexRows[list[list[int]]], positions.detach()).tolist()
        active_rows = cast(IndexRows[list[bool]], row_mask.detach()).tolist()
        for row, active in enumerate(active_rows):
            if active:
                position = self.__topology.coordinate_from_row(position_rows[row])
                by_position.setdefault(position, []).append(row)
        return {
            self.__topology.neuron_name(*position): rows
            for position, rows in by_position.items()
        }

    def get_halt_mask(
        self,
        halting_state: HaltingStateBase | None,
    ) -> Tensor | None:
        return NeuronHaltingLifecycle.halt_mask(halting_state)

    def halt_mask_tensor(
        self,
        halting_state: HaltingStateBase | None,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        return NeuronHaltingLifecycle.halt_mask_tensor(
            halting_state,
            batch_size,
            device,
        )

    def detach_trace_tensor(self, tensor: Tensor) -> Tensor:
        return tensor.detach().clone()

    def gather_halting_state_rows(
        self,
        halting_state: HaltingStateBase | None,
        row_indices: Tensor,
        usable_mask: Tensor | None = None,
    ) -> HaltingStateBase | None:
        return NeuronHaltingLifecycle.gather_state_rows(
            halting_state,
            row_indices,
            usable_mask,
        )
