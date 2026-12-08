from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate


class ClusterCheckpointDelegate:
    """Reconcile the owner's live grid with an incoming checkpoint."""

    def __init__(
        self,
        owner: NeuronCluster,
        topology: ClusterTopologyDelegate,
    ) -> None:
        self.__owner = owner
        self.__topology = topology

    def reconcile_cluster_with_state_dict(
        self,
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        cluster_prefix = f"{prefix}cluster."
        incoming_neuron_names = self.__incoming_neuron_names(
            state_dict,
            cluster_prefix,
        )
        if not incoming_neuron_names:
            return
        if not self.__validate_incoming_topology(
            incoming_neuron_names,
            error_msgs,
        ):
            return
        if (
            self.__owner.growth_local_maturity_flag
            and not self.__prepare_local_maturity_state(
                state_dict, cluster_prefix, incoming_neuron_names, error_msgs
            )
        ):
            return
        self.__reconcile_neurons(incoming_neuron_names)
        self.__seed_missing_atrophy_counters(state_dict, cluster_prefix)
        self.__seed_missing_growth_budget_buffers(state_dict, prefix)
        if self.__owner.growth_local_maturity_flag:
            self.__reconcile_local_growth_buffers(state_dict, cluster_prefix)
        self.__register_warmup_buffers_for_incoming_keys(state_dict, cluster_prefix)
        self.__seed_missing_warmup_buffers(state_dict, cluster_prefix)

    def __incoming_neuron_names(
        self,
        state_dict,
        cluster_prefix: str,
    ) -> tuple[str, ...]:
        incoming_neuron_names: dict[str, None] = {}
        for state_key in state_dict:
            if not state_key.startswith(cluster_prefix):
                continue
            neuron_name = state_key[len(cluster_prefix) :].split(".", 1)[0]
            if self.__topology.is_neuron_name(neuron_name):
                incoming_neuron_names.setdefault(neuron_name, None)
        return tuple(incoming_neuron_names)

    def __validate_incoming_topology(
        self,
        incoming_neuron_names: tuple[str, ...],
        error_msgs: list[str],
    ) -> bool:
        noncanonical_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if neuron_name
            != self.__topology.neuron_name(
                *self.__topology.parse_neuron_name(neuron_name)
            )
        )
        if noncanonical_names:
            error_msgs.append(
                "NeuronCluster checkpoint topology contains non-canonical neuron "
                f"names: {noncanonical_names}."
            )
            return False

        invalid_names = sorted(
            neuron_name
            for neuron_name in incoming_neuron_names
            if not self.__topology.is_within_grid_capacity(
                self.__topology.parse_neuron_name(neuron_name)
            )
        )
        if invalid_names:
            error_msgs.append(
                "NeuronCluster checkpoint topology contains neurons outside the "
                f"configured cluster capacity: {invalid_names}."
            )
            return False

        entry_neuron_names = {
            self.__topology.neuron_name(
                *self.__topology.coordinate_from_row(coordinate_row)
            )
            for coordinate_row in self.__owner.entry_coordinates.detach().cpu().tolist()
        }
        missing_entry_neuron_names = sorted(
            entry_neuron_names - set(incoming_neuron_names)
        )
        if missing_entry_neuron_names:
            error_msgs.append(
                "NeuronCluster checkpoint topology is missing configured "
                f"entry-plane neurons: {missing_entry_neuron_names}."
            )
            return False
        return True

    def __prepare_local_maturity_state(
        self,
        state_dict,
        cluster_prefix: str,
        incoming_neuron_names: tuple[str, ...],
        error_msgs: list[str],
    ) -> bool:
        state_prefixes = {
            name: f"{cluster_prefix}{name}." for name in incoming_neuron_names
        }
        counter_keys = [
            f"{prefix}routed_training_calls" for prefix in state_prefixes.values()
        ]
        has_local_history = any(key in state_dict for key in counter_keys)
        initial_names = {
            name for name in incoming_neuron_names if self.__is_in_initial_grid(name)
        }
        if not has_local_history:
            if initial_names != state_prefixes.keys() or any(
                f"{prefix}{field}" in state_dict
                for prefix in state_prefixes.values()
                for field in ("growth_parent_coordinate", "warmup_remaining_steps")
            ):
                error_msgs.append(
                    "NeuronCluster cannot resume a legacy grown checkpoint with "
                    "local maturity enabled. Load it with "
                    "growth_local_maturity_flag disabled to continue its growth state."
                )
                return False
            # The legacy pressure counter is reset by birth and cannot supply history.
            for key in counter_keys:
                state_dict[key] = torch.zeros((), dtype=torch.int64)
            return True

        warmup_steps = self.__owner.growth_warmup_steps or 0
        warmup_updates = {}
        for name, prefix in state_prefixes.items():
            routed_calls = state_dict.get(f"{prefix}routed_training_calls")
            if not isinstance(routed_calls, torch.Tensor) or (
                routed_calls.ndim != 0
                or routed_calls.dtype != torch.int64
                or int(routed_calls) < 0
            ):
                error_msgs.append(
                    f"NeuronCluster checkpoint has an invalid routed training age for {name}."
                )
                return False
            parent_key = f"{prefix}growth_parent_coordinate"
            warmup_key = f"{prefix}warmup_remaining_steps"
            if (
                name in initial_names
                and parent_key not in state_dict
                and warmup_key not in state_dict
            ):
                continue
            parent = state_dict.get(parent_key)
            if not isinstance(parent, torch.Tensor) or (
                parent.shape != (3,) or parent.dtype != torch.int64
            ):
                error_msgs.append(
                    f"NeuronCluster checkpoint has an invalid growth parent for {name}."
                )
                return False
            coordinate = self.__topology.coordinate_from_row(parent.tolist())
            parent_name = self.__topology.neuron_name(*coordinate)
            remaining = max(warmup_steps - int(routed_calls), 0)
            if (
                parent_name == name
                or not self.__topology.is_within_grid_capacity(coordinate)
                or (remaining > 1 and parent_name not in state_prefixes)
            ):
                error_msgs.append(
                    f"NeuronCluster checkpoint has an invalid growth parent for {name}."
                )
                return False
            if warmup_steps or warmup_key in state_dict:
                warmup_updates[warmup_key] = routed_calls.new_full((), remaining)
        state_dict.update(warmup_updates)
        return True

    def __is_in_initial_grid(self, neuron_name: str) -> bool:
        x, y, z = self.__topology.parse_neuron_name(neuron_name)
        owner = self.__owner
        return (
            owner.initial_x_axis_start
            <= x
            < owner.initial_x_axis_start + owner.initial_x_axis_total_neurons
            and owner.initial_y_axis_start
            <= y
            < owner.initial_y_axis_start + owner.initial_y_axis_total_neurons
            and owner.initial_z_axis_start
            <= z
            < owner.initial_z_axis_start + owner.initial_z_axis_total_neurons
        )

    def __reconcile_neurons(self, incoming_neuron_names: tuple[str, ...]) -> None:
        incoming_neuron_name_set = set(incoming_neuron_names)
        self.__owner._checkpoint_removed_parameter_ids.update(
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
        reconstructed_neurons = {}
        if missing_neuron_names:
            rng_fork_devices = (
                list(range(torch.cuda.device_count()))
                if torch.cuda.is_available()
                else []
            )
            # Missing modules are initialized only to establish their shape and
            # registration before every persistent value is overwritten by the
            # checkpoint.  Do not let those throwaway initializers perturb
            # continuation RNG streams.
            with torch.random.fork_rng(devices=rng_fork_devices):
                reconstructed_neurons = {
                    neuron_name: self.__owner._initialize_neuron(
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
        self.__owner.cluster.clear()
        for neuron_name, neuron in checkpoint_ordered_neurons:
            self.__owner._add_neuron(self.__owner.cluster, neuron_name, neuron)

    def __seed_missing_atrophy_counters(
        self,
        state_dict,
        cluster_prefix: str,
    ) -> None:
        """Zero-fill missing atrophy counters from legacy checkpoints."""
        for neuron_name in self.__owner.cluster.keys():
            counter_key = f"{cluster_prefix}{neuron_name}.atrophy_counter"
            if counter_key not in state_dict:
                state_dict[counter_key] = torch.zeros((), dtype=torch.int64)

    def __seed_missing_growth_budget_buffers(
        self,
        state_dict,
        prefix: str,
    ) -> None:
        for buffer_name in ("forwards_since_last_growth", "total_growth_count"):
            if getattr(self.__owner, buffer_name) is None:
                continue
            buffer_key = f"{prefix}{buffer_name}"
            if buffer_key not in state_dict:
                state_dict[buffer_key] = torch.zeros((), dtype=torch.int64)

    def __register_warmup_buffers_for_incoming_keys(
        self,
        state_dict,
        cluster_prefix: str,
    ) -> None:
        buffer_suffix = ".warmup_remaining_steps"
        for state_key in list(state_dict.keys()):
            if not state_key.startswith(cluster_prefix) or not state_key.endswith(
                buffer_suffix
            ):
                continue
            neuron_name = state_key[len(cluster_prefix) :].split(".", 1)[0]
            if neuron_name not in self.__owner.cluster:
                continue
            neuron = self.__owner.cluster[neuron_name]
            if getattr(neuron, "warmup_remaining_steps", None) is None:
                neuron.register_buffer(
                    "warmup_remaining_steps",
                    torch.zeros(
                        (),
                        dtype=torch.int64,
                        device=neuron.batch_counter.device,
                    ),
                    persistent=True,
                )

    def __seed_missing_warmup_buffers(
        self,
        state_dict,
        cluster_prefix: str,
    ) -> None:
        for neuron_name, neuron in self.__owner.cluster.items():
            if getattr(neuron, "warmup_remaining_steps", None) is None:
                continue
            buffer_key = f"{cluster_prefix}{neuron_name}.warmup_remaining_steps"
            if buffer_key not in state_dict:
                state_dict[buffer_key] = torch.zeros((), dtype=torch.int64)

    def __reconcile_local_growth_buffers(self, state_dict, cluster_prefix: str) -> None:
        for name, neuron in self.__owner.cluster.items():
            key = f"{cluster_prefix}{name}.growth_parent_coordinate"
            has_parent_buffer = hasattr(neuron, "growth_parent_coordinate")
            if key in state_dict and not has_parent_buffer:
                neuron.register_buffer(
                    "growth_parent_coordinate",
                    neuron.batch_counter.new_zeros(3),
                    persistent=True,
                )
            elif key not in state_dict and has_parent_buffer:
                del neuron.growth_parent_coordinate
            warmup_key = f"{cluster_prefix}{name}.warmup_remaining_steps"
            if warmup_key not in state_dict and hasattr(
                neuron, "warmup_remaining_steps"
            ):
                del neuron.warmup_remaining_steps
