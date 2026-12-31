from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor, nn

from emperor.neuron._cluster.birth import NeuronBirth
from emperor.neuron._cluster.checkpoint_plan import CheckpointPlan, CheckpointPlanner
from emperor.neuron._evolution.boundary import NucleusRegistration
from emperor.neuron._validation.checkpoint import ClusterCheckpointValidator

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


class _ProcessorRegistrations:
    """Undo an interrupted registration without repeating failing PyTorch hooks."""

    def __init__(self, owner: NeuronCluster) -> None:
        self.owner = owner
        self.removed = owner.checkpoint_removed_parameter_ids.copy()
        self.replaced = owner.boundary.replaced
        self.grid = vars(owner.cluster)["_modules"]
        self.members = self.grid.copy()
        self.sites = [NucleusRegistration(site) for site in owner.cluster.values()]

    def restore(self) -> None:
        owner = self.owner
        owner.checkpoint_removed_parameter_ids.clear()
        owner.checkpoint_removed_parameter_ids.update(self.removed)
        owner.boundary.replaced = self.replaced
        self.grid.clear()
        self.grid.update(self.members)
        for site in self.sites:
            site.restore()


class ClusterCheckpointDelegate:
    VALIDATOR = ClusterCheckpointValidator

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

    @contextmanager
    def preview_topology(
        self, state: Mapping[str, Tensor], prefix: str
    ) -> Generator[None, None, None]:
        """Expose the proposed module tree for metadata inspection without loading."""
        with self.__processor_registration(self.__owner, preview=True):
            plan = self.__planner.prepare(state, prefix)
            if plan is not None:
                changed = tuple(self.__owner.cluster) != plan.names
                self.__install_plan(plan, state, prefix, changed, processors=True)
            yield

    @classmethod
    @contextmanager
    def __processor_registration(
        cls, owner: NeuronCluster, *, preview: bool
    ) -> Generator[None, None, None]:
        cls.VALIDATOR.validate_processor_boundary(owner)
        registrations = _ProcessorRegistrations(owner)
        committed = False
        try:
            yield
            committed = not preview
        finally:
            if not committed:
                registrations.restore()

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
        self.__load_errors = []
        plan = self.__planner.prepare(state_dict, prefix)
        if plan is not None:
            self.__reconcile_topology(plan, state_dict, prefix)
            for name, countdown in plan.countdowns.items():
                state_dict[f"{prefix}cluster.{name}.warmup_remaining_steps"] = countdown
        self.__prior_diagnostics = (
            len(missing_keys),
            len(unexpected_keys),
            len(error_msgs),
        )
        self.__load_errors = error_msgs

    def __reconcile_topology(
        self, plan: CheckpointPlan, state_dict: Mapping[str, Tensor], prefix: str
    ) -> None:
        grid = self.__owner.cluster
        changed = tuple(grid) != plan.names
        tracks_usage = getattr(self.__owner, "tracks_usage", False)
        processors = (
            plan.replacements
            or bool(plan.students)
            or any(
                hasattr(site, "active_identity")
                or getattr(site, "student", None) is not None
                for site in grid.values()
            )
        )
        if (
            not changed
            and not tracks_usage
            and not processors
            and not any(
                (name in plan.parents) != hasattr(neuron, "growth_parent_coordinate")
                or (name in plan.countdowns)
                != hasattr(neuron, "warmup_remaining_steps")
                for name, neuron in grid.items()
            )
        ):
            return

        with (
            self.__processor_registration(self.__owner, preview=False)
            if processors
            else nullcontext()
        ):
            self.__install_plan(plan, state_dict, prefix, changed, processors)
            if processors:
                self.__planner.preflight_processors(state_dict, prefix)
                self.__planner.restore_introductions(state_dict, prefix)

    def __install_plan(
        self,
        plan: CheckpointPlan,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        changed: bool,
        processors: bool,
    ) -> None:
        grid = self.__owner.cluster
        staged = self.__stage_neurons(plan.names) if changed else dict(grid.items())
        if processors or getattr(self.__owner, "tracks_usage", False):
            self.__planner.stage_processors(state_dict, prefix, staged, plan.students)
        if not processors:
            self.__planner.validate_shapes(state_dict, prefix, staged)
        for name, site in staged.items():
            if name in grid and site is not grid[name]:
                previous = grid[name]
                self.__install_processors(previous, site)
                staged[name] = previous
        if changed:
            self.__owner.checkpoint_removed_parameter_ids.update(
                id(parameter)
                for name, neuron in grid.items()
                if name not in staged
                for parameter in neuron.parameters()
            )
            grid.clear()
            for name, neuron in staged.items():
                grid[name] = neuron

        for name, neuron in grid.items():
            if hasattr(neuron, "active_identity"):
                neuron.boundary.replaced = True
            parent = name in plan.parents
            self.__align_buffer(neuron, "growth_parent_coordinate", parent, (3,))
            self.__align_buffer(
                neuron, "warmup_remaining_steps", name in plan.countdowns, ()
            )

    def __install_processors(self, site: Neuron, staged: Neuron) -> None:
        # Keep terminal, axon and hook owners even across a change of architecture.
        # Remember retiring IDs for an optimizer constructed before the load.
        removed = self.__owner.checkpoint_removed_parameter_ids
        retired = {
            key: role
            for key, role in (site.retired_processor_roles or {}).items()
            if key in removed
        }
        retired.update(
            (id(p), role)
            for role, p in site.named_parameters()
            if role.startswith(("nucleus.", "sequence_compressor."))
        )
        site.retired_processor_roles = retired
        removed.update(retired)
        site.boundary.replaced = True
        site.nucleus = staged.nucleus
        site.student = staged.student
        site.sequence_compressor = staged.sequence_compressor
        for role in ("nucleus", "student", "sequence_compressor"):
            site.VALIDATOR.PROMOTION_VALIDATOR.validate_registration(
                getattr(site, role), getattr(staged, role), role
            )
        site.cfg = staged.cfg
        site.introduction_length = staged.introduction_length
        site.advance_experts = staged.advance_experts
        for key in ("active_identity", "evolution_stage"):
            if hasattr(staged, key):
                site.register_buffer(key, getattr(staged, key))
            elif hasattr(site, key):
                delattr(site, key)

    @staticmethod
    def __align_buffer(
        neuron: Neuron, key: str, present: bool, shape: tuple[int, ...]
    ) -> None:
        if present and not hasattr(neuron, key):
            neuron.register_buffer(key, neuron.batch_counter.new_zeros(shape))
        elif not present and hasattr(neuron, key):
            delattr(neuron, key)

    def __stage_neurons(
        self, incoming_neuron_names: tuple[str, ...]
    ) -> dict[str, Neuron]:
        missing_neuron_names = tuple(
            neuron_name
            for neuron_name in incoming_neuron_names
            if neuron_name not in self.__owner.cluster
        )
        reconstructed_neurons: dict[str, Neuron] = {}
        if missing_neuron_names:
            with NeuronBirth.isolated_initialization():
                reconstructed_neurons = {
                    neuron_name: self.__owner.initialize_neuron(
                        *self.__topology.parse_neuron_name(neuron_name)
                    )
                    for neuron_name in missing_neuron_names
                }
        return {
            neuron_name: (
                self.__owner.cluster[neuron_name]
                if neuron_name in self.__owner.cluster
                else reconstructed_neurons[neuron_name]
            )
            for neuron_name in incoming_neuron_names
        }
