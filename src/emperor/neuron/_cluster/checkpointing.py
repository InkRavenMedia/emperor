from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor, nn

from emperor.neuron._cluster.birth import isolated_initialization
from emperor.neuron._cluster.checkpoint_plan import CheckpointPlanner

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.neuron._neuron.core import Neuron

    class _LoadResult(Protocol):
        missing_keys: list[str]
        unexpected_keys: list[str]

    class _LoadHooks(Protocol):
        def register_load_state_dict_pre_hook(
            self, hook: Callable[..., None]
        ) -> object: ...
        def register_load_state_dict_post_hook(
            self, hook: Callable[..., None]
        ) -> object: ...


class ClusterCheckpointDelegate:
    """Apply validated membership in checkpoint order, retaining existing neurons."""

    def __init__(self, owner: NeuronCluster, topology: ClusterTopologyDelegate) -> None:
        self.__owner = owner
        self.__topology = topology
        self.__planner = CheckpointPlanner(owner, topology)
        self.__load_errors: list[str] = []
        self.__prior_diagnostics = (0, 0, 0)

    def install_hooks(self) -> None:
        hooks = cast("_LoadHooks", self.__owner)
        hooks.register_load_state_dict_pre_hook(self.reconcile_cluster_with_state_dict)
        hooks.register_load_state_dict_post_hook(self.mark_loaded_counters_global)

    def mark_loaded_counters_global(
        self, module: nn.Module, result: _LoadResult
    ) -> None:
        current = (
            len(result.missing_keys),
            len(result.unexpected_keys),
            len(self.__load_errors),
        )
        self.__load_errors = []
        if current == self.__prior_diagnostics:
            self.__owner.growth_counters_are_global = True

    def reconcile_cluster_with_state_dict(
        self,
        module: nn.Module,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: Mapping[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # PyTorch shares these lists among siblings. Count only this subtree's errors.
        self.__prior_diagnostics = (
            len(missing_keys),
            len(unexpected_keys),
            len(error_msgs),
        )
        self.__load_errors = error_msgs
        plan = self.__planner.prepare(state_dict, prefix)
        if plan is None:
            return
        self.__reconcile_neurons(plan.names)
        for name, neuron in self.__owner.cluster.items():
            parent = name in plan.parents
            self.__align_buffer(neuron, "growth_parent_coordinate", parent, (3,))
            countdown = plan.countdowns.get(name)
            self.__align_buffer(
                neuron, "warmup_remaining_steps", countdown is not None, ()
            )
            if countdown is not None:
                state_dict[f"{prefix}cluster.{name}.warmup_remaining_steps"] = countdown

    @staticmethod
    def __align_buffer(
        neuron: Neuron, key: str, present: bool, shape: tuple[int, ...]
    ) -> None:
        if present and not hasattr(neuron, key):
            neuron.register_buffer(key, neuron.batch_counter.new_zeros(shape))
        elif not present and hasattr(neuron, key):
            delattr(neuron, key)

    def __reconcile_neurons(self, incoming_neuron_names: tuple[str, ...]) -> None:
        incoming_neuron_name_set = set(incoming_neuron_names)
        removed_ids = set(
            id(parameter)
            for neuron_name, neuron in self.__owner.cluster.items()
            if neuron_name not in incoming_neuron_name_set
            for parameter in neuron.parameters()
        )
        missing_neuron_names = tuple(
            neuron_name
            for neuron_name in incoming_neuron_names
            if neuron_name not in self.__owner.cluster
        )
        reconstructed_neurons: dict[str, Neuron] = {}
        if missing_neuron_names:
            with isolated_initialization():
                reconstructed_neurons = {
                    neuron_name: self.__owner.initialize_neuron(
                        *self.__topology.parse_neuron_name(neuron_name)
                    )
                    for neuron_name in missing_neuron_names
                }
        checkpoint_ordered_neurons = [
            (
                neuron_name,
                self.__owner.cluster[neuron_name]
                if neuron_name in self.__owner.cluster
                else reconstructed_neurons[neuron_name],
            )
            for neuron_name in incoming_neuron_names
        ]
        self.__owner.checkpoint_removed_parameter_ids.update(removed_ids)
        self.__owner.cluster.clear()
        for neuron_name, neuron in checkpoint_ordered_neurons:
            self.__owner.cluster[neuron_name] = neuron
