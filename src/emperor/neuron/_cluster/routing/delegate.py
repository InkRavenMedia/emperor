from __future__ import annotations

from contextlib import nullcontext
from functools import cached_property, partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.halting import StoppingSession
from emperor.layers import LayerState, RecurrentRuntimeStateGuard
from emperor.neuron._cluster.routing.beam import BeamRoutingDelegate
from emperor.neuron._cluster.routing.halting import NeuronHaltingLifecycle
from emperor.neuron._cluster.routing.state import (
    CollectedRoutes,
    IndexRows,
    NeuronClusterForwardContext,
    NeuronClusterRouteState,
    RouteStateDelegate,
)
from emperor.neuron._terminal.core import RouteObserver, Terminal
from emperor.neuron._trace import NeuronClusterTrace, NeuronClusterTraceStep
from emperor.nn import ForwardSchedule

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from emperor.halting import HaltingStateBase
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.plasticity import ClusterPlasticityDelegate
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.neuron._neuron.core import Neuron


class ClusterRoutingDelegate:
    """Route signals through the owner's live neurons and entry sampler."""

    def __init__(
        self,
        owner: NeuronCluster,
        topology: ClusterTopologyDelegate,
        plasticity: ClusterPlasticityDelegate,
    ) -> None:
        self.__owner = owner
        self.__topology = topology
        self.__plasticity = plasticity
        self.__state = RouteStateDelegate(owner, topology)

    @cached_property
    def __beam_routes(self) -> BeamRoutingDelegate:
        return BeamRoutingDelegate(self.__owner, self.__state, self)

    @cached_property
    def __reference_state(self) -> RecurrentRuntimeStateGuard:
        return RecurrentRuntimeStateGuard()

    def propagate(
        self,
        input: Tensor,
        input_shape: tuple[int, ...],
        return_trace: bool,
        forward_context: NeuronClusterForwardContext,
    ) -> tuple[Tensor, Tensor, NeuronClusterTrace | None]:
        if self.__owner.beam_width > 1:
            return self.__beam_routes.propagate(input, forward_context)

        forward_context.stopping = StoppingSession.create(
            self.__owner.cfg.stopping_config, self.__owner.training
        )
        route_state = self.__run_entry_routes(
            input,
            input_shape,
            return_trace,
            forward_context,
        )

        for hop in range(1, self.__owner.max_steps + 1):
            route_mask = self.current_route_mask(route_state)
            if not bool(route_mask.any().item()):
                break
            route_state.final_hop = hop == self.__owner.max_steps
            route_state = self.__run_recurrent_route_step(
                route_state,
                route_mask,
                forward_context,
            )

        route_state = self.__state.maybe_finalize_cluster_halting(route_state)
        return route_state.hidden, route_state.loss, route_state.trace

    def __run_entry_routes(
        self,
        input: Tensor,
        input_shape: tuple[int, ...],
        return_trace: bool,
        forward_context: NeuronClusterForwardContext,
    ) -> NeuronClusterRouteState:
        probabilities, selected_coords, entry_loss = self.route_entry_input(
            input, observe_routes=forward_context.observe_routes
        )
        entry_called_mask = torch.ones(
            input.shape[0],
            dtype=torch.bool,
            device=input.device,
        )
        branch_outputs, valid_branch_mask, entry_escape_mask = (
            self.run_process_branches(
                input,
                selected_coords,
                entry_called_mask,
                forward_context,
            )
        )
        weighted_candidate = self.__state.weighted_branch_candidate(
            branch_outputs,
            probabilities,
        )
        halting_state, continuation_hidden = self.__state.maybe_update_halting_state(
            None,
            input,
            weighted_candidate,
            valid_branch_mask.any(dim=1),
        )

        chosen_branch_indices, chosen_positions, active_mask = (
            self.__select_entry_routes(
                input, probabilities, selected_coords, valid_branch_mask
            )
        )
        escaped_mask = ~active_mask
        final_mask = escaped_mask.clone()
        continuation_hidden = torch.where(
            active_mask.unsqueeze(-1), continuation_hidden, weighted_candidate
        )
        active_mask, final_mask, stopped = NeuronHaltingLifecycle.stop_tensor_routes(
            forward_context.stopping, continuation_hidden, active_mask, final_mask
        )
        route_trace = self.__create_entry_trace(
            input,
            input_shape,
            return_trace,
            probabilities,
            selected_coords,
            valid_branch_mask,
            entry_escape_mask,
            chosen_branch_indices,
            halting_state,
            active_mask,
            stopped,
        )

        return NeuronClusterRouteState(
            hidden=continuation_hidden,
            positions=chosen_positions,
            active_mask=active_mask,
            escaped_mask=escaped_mask,
            final_mask=final_mask,
            halting_state=halting_state,
            loss=input.new_zeros(()) + entry_loss,
            trace=route_trace,
        )

    def route_entry_input(
        self, input: Tensor, *, observe_routes: RouteObserver | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        return Terminal.sample_coordinate_routes(
            self.__owner.entry_sampler,
            input,
            self.__owner.entry_coordinates,
            observe_routes,
        )

    def run_process_branches(
        self,
        source_hidden: Tensor,
        selected_coords: Tensor,
        call_mask: Tensor,
        forward_context: NeuronClusterForwardContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        branch_outputs = (
            source_hidden.unsqueeze(1).expand(-1, selected_coords.shape[1], -1).clone()
        )
        process_calls_by_neuron, valid_target_mask, escape_mask = (
            self.group_valid_process_calls(selected_coords, call_mask)
        )

        for neuron_name, branch_indices in process_calls_by_neuron.items():
            batch_indices = [batch_index for batch_index, _ in branch_indices]
            topk_indices = [topk_index for _, topk_index in branch_indices]
            batch_index_tensor = self.__state.index_tensor(
                batch_indices,
                source_hidden.device,
            )
            topk_index_tensor = self.__state.index_tensor(
                topk_indices,
                source_hidden.device,
            )
            neuron = self.__owner.cluster[neuron_name]
            processed_branch_output = self.process_neuron(
                neuron,
                source_hidden.index_select(0, batch_index_tensor),
                forward_context,
            )
            branch_outputs, processed_branch_output = (
                self.__state.promote_floating_values(
                    branch_outputs, processed_branch_output
                )
            )
            branch_outputs[batch_index_tensor, topk_index_tensor] = (
                processed_branch_output
            )
            self.record_routed_training_call(neuron)
            if self.__owner.training:
                forward_context.called_neuron_names.add(neuron_name)

        return branch_outputs, valid_target_mask, escape_mask

    def group_valid_process_calls(
        self,
        selected_coords: Tensor,
        call_mask: Tensor,
    ) -> tuple[dict[str, list[tuple[int, int]]], Tensor, Tensor]:
        process_calls_by_neuron: dict[str, list[tuple[int, int]]] = {}
        valid_target_mask = torch.zeros(
            selected_coords.shape[:2],
            dtype=torch.bool,
            device=selected_coords.device,
        )
        escape_mask = torch.zeros_like(valid_target_mask)
        escaped_missing_positions: list[tuple[int, int, int]] = []
        selected_coordinate_rows = cast(
            IndexRows[list[list[list[int]]]], selected_coords.detach().cpu()
        ).tolist()
        for batch_index in self.__state.mask_indices(call_mask):
            for topk_index in range(selected_coords.shape[1]):
                target_coordinate = self.__topology.coordinate_from_row(
                    selected_coordinate_rows[batch_index][topk_index]
                )
                if not self.__topology.is_valid_coordinate(target_coordinate):
                    escape_mask[batch_index, topk_index] = True
                    if self.__topology.is_within_grid_capacity(target_coordinate):
                        escaped_missing_positions.append(target_coordinate)
                    continue
                neuron_name = self.__topology.neuron_name(*target_coordinate)
                process_calls_by_neuron.setdefault(neuron_name, []).append(
                    (batch_index, topk_index)
                )
                valid_target_mask[batch_index, topk_index] = True
        self.__plasticity.record_escaped_missing_positions(escaped_missing_positions)
        return process_calls_by_neuron, valid_target_mask, escape_mask

    def process_neuron(
        self,
        neuron: Neuron,
        hidden: Tensor,
        forward_context: NeuronClusterForwardContext | None = None,
    ) -> Tensor:
        with self.routed_processing_context():
            processed_output = self.__process_tensor(neuron, hidden, forward_context)
        if self.local_maturity_enabled:
            return self.blend_birth_parent_output(
                neuron,
                processed_output,
                partial(self.__process_tensor, hidden=hidden),
            )
        return self.blend_warming_up_neuron_output(neuron, hidden, processed_output)

    @staticmethod
    def __process_tensor(
        neuron: Neuron,
        hidden: Tensor,
        forward_context: NeuronClusterForwardContext | None = None,
    ) -> Tensor:
        state = cast(object, neuron.process_signal_state(hidden))
        if not isinstance(state, LayerState):
            raise TypeError("process_signal_state must return LayerState")
        if forward_context is not None and state.loss is not None:
            forward_context.processing_loss = LayerState.sum_losses(
                forward_context.processing_loss, state.loss
            )
        return state.hidden

    @property
    def local_maturity_enabled(self) -> bool:
        return self.__owner.growth_local_maturity_flag

    def routed_processing_context(self) -> AbstractContextManager[None]:
        if self.local_maturity_enabled and not self.__owner.training:
            return ForwardSchedule.freeze()
        return nullcontext()

    def record_routed_training_call(self, neuron: Neuron) -> None:
        if self.local_maturity_enabled and self.__owner.training:
            neuron.routed_training_calls.add_(1)

    def blend_birth_parent_output(
        self,
        neuron: Neuron,
        output: Tensor,
        process_parent: Callable[[Neuron], Tensor],
    ) -> Tensor:
        warmup_steps = self.__owner.growth_warmup_steps
        parent_coordinate = getattr(neuron, "growth_parent_coordinate", None)
        if warmup_steps is None or parent_coordinate is None:
            return output
        child_weight = (int(neuron.routed_training_calls.item()) + 1) / warmup_steps
        if child_weight >= 1.0:
            return output

        coordinate = self.__topology.coordinate_from_row(parent_coordinate.tolist())
        parent = self.__owner.cluster[self.__topology.neuron_name(*coordinate)]
        with (
            torch.no_grad(),
            ForwardSchedule.freeze(),
            self.__reference_state.isolate_reference_forward(parent),
        ):
            parent_output = process_parent(parent).detach()
        if parent_output.shape != output.shape:
            raise ValueError(
                "Birth parent and warming child must return matching shapes."
            )
        return (1.0 - child_weight) * parent_output + child_weight * output

    def blend_warming_up_neuron_output(
        self,
        neuron: Neuron,
        input: Tensor,
        output: Tensor,
    ) -> Tensor:
        if self.__owner.growth_warmup_steps is None:
            return output
        warmup_remaining = getattr(neuron, "warmup_remaining_steps", None)
        if warmup_remaining is None:
            return output
        remaining_warmup_steps = int(warmup_remaining.item())
        if remaining_warmup_steps <= 0:
            return output
        warmup_step_count = self.__owner.growth_warmup_steps
        processed_output_weight = (
            warmup_step_count - remaining_warmup_steps + 1
        ) / warmup_step_count
        return (
            processed_output_weight * output + (1.0 - processed_output_weight) * input
        )

    def __select_entry_routes(
        self,
        input: Tensor,
        probabilities: Tensor,
        selected_coords: Tensor,
        valid_branch_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        chosen_branch_indices = probabilities.argmax(dim=1)
        chosen_valid_mask = self.__state.gather_branch_mask(
            valid_branch_mask,
            chosen_branch_indices,
        )
        batch_indices = torch.arange(input.shape[0], device=input.device)
        chosen_coordinates = selected_coords[batch_indices, chosen_branch_indices]
        chosen_positions = torch.where(
            chosen_valid_mask.unsqueeze(-1),
            chosen_coordinates,
            torch.zeros_like(chosen_coordinates),
        )
        return chosen_branch_indices, chosen_positions, chosen_valid_mask.clone()

    def __create_entry_trace(
        self,
        input: Tensor,
        input_shape: tuple[int, ...],
        return_trace: bool,
        probabilities: Tensor,
        selected_coords: Tensor,
        valid_branch_mask: Tensor,
        entry_escape_mask: Tensor,
        chosen_branch_indices: Tensor,
        halting_state: HaltingStateBase | None,
        active_mask: Tensor,
        stopped: Tensor | None,
    ) -> NeuronClusterTrace | None:
        if not return_trace:
            return None
        return NeuronClusterTrace(
            input_shape=input_shape,
            entry_coordinates=self.__state.detach_trace_tensor(
                self.__owner.entry_coordinates.to(device=input.device)
            ),
            entry_probabilities=self.__state.detach_trace_tensor(probabilities),
            entry_selected_coordinates=self.__state.detach_trace_tensor(
                selected_coords
            ),
            entry_valid_mask=self.__state.detach_trace_tensor(valid_branch_mask),
            entry_escape_mask=self.__state.detach_trace_tensor(entry_escape_mask),
            entry_chosen_branch_indices=self.__state.detach_trace_tensor(
                chosen_branch_indices
            ),
            entry_halt_mask=self.__state.detach_trace_tensor(
                stopped
                if stopped is not None
                else self.__state.halt_mask_tensor(
                    halting_state, input.shape[0], input.device
                )
            ),
            entry_active_mask=self.__state.detach_trace_tensor(active_mask),
        )

    def current_route_mask(self, route_state: NeuronClusterRouteState) -> Tensor:
        halt_mask = self.__state.get_halt_mask(route_state.halting_state)
        active_mask = route_state.active_mask & ~route_state.final_mask
        if halt_mask is None:
            return active_mask
        return active_mask & ~halt_mask

    def __run_recurrent_route_step(
        self,
        route_state: NeuronClusterRouteState,
        route_mask: Tensor,
        forward_context: NeuronClusterForwardContext,
    ) -> NeuronClusterRouteState:
        next_state = self.__initialize_recurrent_route_state(route_state)
        collection = self.collect_routes(
            route_state, route_mask, observe_routes=forward_context.observe_routes
        )
        next_state.loss = collection.loss
        next_state.active_mask[collection.missing_mask] = False
        next_state.final_mask[collection.missing_mask] = True
        if collection.probabilities is None or collection.coordinates is None:
            next_state.halting_state = route_state.halting_state
            next_state.trace = route_state.trace
            return next_state

        self.__advance_selected_routes(
            route_state,
            next_state,
            collection.probabilities,
            collection.coordinates,
            collection.called_mask,
            forward_context,
        )
        return next_state

    def __initialize_recurrent_route_state(
        self,
        route_state: NeuronClusterRouteState,
    ) -> NeuronClusterRouteState:
        return NeuronClusterRouteState(
            hidden=route_state.hidden.clone(),
            positions=route_state.positions.clone(),
            active_mask=route_state.active_mask.clone(),
            escaped_mask=route_state.escaped_mask.clone(),
            final_mask=route_state.final_mask.clone(),
            halting_state=None,
            loss=route_state.loss,
        )

    def collect_routes(
        self,
        route_state: NeuronClusterRouteState,
        route_mask: Tensor,
        *,
        observe_routes: RouteObserver | None = None,
        prepare_gates: Callable[[list[int], Tensor, Tensor], Tensor] | None = None,
    ) -> CollectedRoutes:
        called_neuron_mask = torch.zeros_like(route_mask)
        probabilities = None
        selected_coords = None
        # Include the prior loss to retain the original floating addition order.
        accumulated_loss = route_state.loss
        for neuron_name, batch_indices in self.__state.group_indices_by_position(
            route_state.positions,
            route_mask,
        ).items():
            if neuron_name not in self.__owner.cluster:
                continue
            batch_index_tensor = self.__state.index_tensor(
                batch_indices, route_state.hidden.device
            )
            route_probabilities, route_coords, neuron_loss = self.route_neuron(
                self.__owner.cluster[neuron_name],
                route_state.hidden.index_select(0, batch_index_tensor),
                observe_routes=observe_routes,
            )
            probabilities, selected_coords = self.__state.ensure_route_buffers(
                probabilities,
                selected_coords,
                route_probabilities,
                route_state.hidden,
            )
            if prepare_gates is not None:
                route_probabilities = prepare_gates(
                    batch_indices, batch_index_tensor, route_probabilities
                )
            probabilities[batch_index_tensor] = route_probabilities.to(
                probabilities.dtype
            )
            selected_coords[batch_index_tensor] = route_coords.to(
                device=route_state.hidden.device,
                dtype=torch.long,
            )
            called_neuron_mask[batch_index_tensor] = True
            accumulated_loss = self.__state.accumulate_auxiliary_loss(
                accumulated_loss, neuron_loss
            )

        missing_route_mask = route_mask & ~called_neuron_mask
        return CollectedRoutes(
            probabilities,
            selected_coords,
            called_neuron_mask,
            missing_route_mask,
            accumulated_loss,
        )

    # Process on arrival and route on departure; a full Neuron forward
    # here would duplicate work and change routing RNG and lifecycle counters.
    def route_neuron(
        self,
        neuron: Neuron,
        hidden: Tensor,
        *,
        observe_routes: RouteObserver | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if observe_routes is None:
            return neuron.route_signal(hidden)
        return neuron.route_signal(hidden, observe_routes=observe_routes)

    def __advance_selected_routes(
        self,
        route_state: NeuronClusterRouteState,
        next_state: NeuronClusterRouteState,
        probabilities: Tensor,
        selected_coords: Tensor,
        called_neuron_mask: Tensor,
        forward_context: NeuronClusterForwardContext,
    ) -> None:
        branch_outputs, valid_target_mask, escape_mask = self.run_process_branches(
            route_state.hidden,
            selected_coords,
            called_neuron_mask,
            forward_context,
        )
        weighted_candidate = self.__state.weighted_branch_candidate(
            branch_outputs, probabilities
        )
        chosen_branch_indices = self.__select_recurrent_branches(
            route_state.hidden, probabilities, called_neuron_mask
        )
        self.__update_selected_route_state(
            next_state,
            selected_coords,
            called_neuron_mask,
            weighted_candidate,
            valid_target_mask,
            chosen_branch_indices,
        )
        next_state.halting_state, continuation_hidden = (
            self.__state.maybe_update_halting_state(
                route_state.halting_state,
                route_state.hidden,
                weighted_candidate,
                valid_target_mask.any(dim=1),
                **({"final_step": True} if route_state.final_hop else {}),
            )
        )
        next_state.hidden = torch.where(
            (called_neuron_mask & next_state.active_mask).unsqueeze(-1),
            continuation_hidden,
            next_state.hidden,
        )
        next_state.active_mask, next_state.final_mask, stopped = (
            NeuronHaltingLifecycle.stop_tensor_routes(
                forward_context.stopping,
                next_state.hidden,
                next_state.active_mask,
                next_state.final_mask,
                final_step=route_state.final_hop,
            )
        )
        self.__append_route_trace(
            route_state,
            next_state,
            probabilities,
            selected_coords,
            valid_target_mask,
            escape_mask,
            chosen_branch_indices,
            stopped,
        )
        next_state.trace = route_state.trace

    def __select_recurrent_branches(
        self,
        hidden: Tensor,
        probabilities: Tensor,
        called_neuron_mask: Tensor,
    ) -> Tensor:
        chosen_branch_indices = torch.zeros(
            hidden.shape[0],
            dtype=torch.long,
            device=hidden.device,
        )
        chosen_branch_indices[called_neuron_mask] = probabilities[
            called_neuron_mask
        ].argmax(dim=1)
        return chosen_branch_indices

    def __update_selected_route_state(
        self,
        next_state: NeuronClusterRouteState,
        selected_coords: Tensor,
        called_neuron_mask: Tensor,
        weighted_candidate: Tensor,
        valid_target_mask: Tensor,
        chosen_branch_indices: Tensor,
    ) -> None:
        next_state.hidden, weighted_candidate = self.__state.promote_floating_values(
            next_state.hidden, weighted_candidate
        )
        chosen_valid_mask = self.__state.gather_branch_mask(
            valid_target_mask, chosen_branch_indices
        )
        continuing_route_mask = called_neuron_mask & chosen_valid_mask
        escaped_final_mask = called_neuron_mask & ~chosen_valid_mask
        batch_indices = torch.arange(
            next_state.hidden.shape[0],
            device=next_state.hidden.device,
        )
        if bool(continuing_route_mask.any().item()):
            continuing_batch_indices = batch_indices[continuing_route_mask]
            continuing_branch_indices = chosen_branch_indices[continuing_route_mask]
            next_state.hidden[continuing_batch_indices] = weighted_candidate[
                continuing_batch_indices
            ]
            next_state.positions[continuing_batch_indices] = selected_coords[
                continuing_batch_indices,
                continuing_branch_indices,
            ]

        if bool(escaped_final_mask.any().item()):
            next_state.hidden[escaped_final_mask] = weighted_candidate[
                escaped_final_mask
            ]
            next_state.escaped_mask[escaped_final_mask] = True
            next_state.final_mask[escaped_final_mask] = True
        next_state.active_mask[called_neuron_mask] = continuing_route_mask[
            called_neuron_mask
        ]

    def __append_route_trace(
        self,
        route_state: NeuronClusterRouteState,
        next_state: NeuronClusterRouteState,
        probabilities: Tensor,
        selected_coords: Tensor,
        valid_target_mask: Tensor,
        escape_mask: Tensor,
        chosen_branch_indices: Tensor,
        stopped: Tensor | None,
    ) -> None:
        if route_state.trace is None:
            return
        route_state.trace.steps.append(
            NeuronClusterTraceStep(
                probabilities=self.__state.detach_trace_tensor(probabilities),
                selected_coordinates=self.__state.detach_trace_tensor(selected_coords),
                valid_mask=self.__state.detach_trace_tensor(valid_target_mask),
                escape_mask=self.__state.detach_trace_tensor(escape_mask),
                chosen_branch_indices=self.__state.detach_trace_tensor(
                    chosen_branch_indices
                ),
                halt_mask=self.__state.detach_trace_tensor(
                    stopped
                    if stopped is not None
                    else self.__state.halt_mask_tensor(
                        next_state.halting_state,
                        route_state.hidden.shape[0],
                        route_state.hidden.device,
                    )
                ),
                active_mask=self.__state.detach_trace_tensor(next_state.active_mask),
            )
        )
