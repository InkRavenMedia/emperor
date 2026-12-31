from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.neuron._cluster.birth import NeuronBirth
from emperor.neuron._cluster.routing.state import IndexRows
from emperor.neuron._evolution.policy import EvolutionPolicy
from emperor.neuron._validation.checkpoint import ClusterCheckpointValidator

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.topology import ClusterTopologyDelegate
    from emperor.neuron._config import NeuronEvolutionStage
    from emperor.neuron._neuron.core import Neuron
    from emperor.neuron._nucleus import Nucleus


@dataclass(frozen=True)
class CheckpointPlan:
    names: tuple[str, ...]
    parents: frozenset[str]
    countdowns: dict[str, Tensor]
    students: frozenset[str]
    replacements: bool


class CheckpointPlanner:
    VALIDATOR = ClusterCheckpointValidator

    def __init__(self, owner: NeuronCluster, topology: ClusterTopologyDelegate) -> None:
        self.__owner = owner
        self.__topology = topology

    def prepare(
        self, state: Mapping[str, Tensor], prefix: str
    ) -> CheckpointPlan | None:
        self.VALIDATOR.validate_region_identity(
            state.get(prefix + "region_identity"),
            getattr(self.__owner, "region_identity", None),
        )
        incoming = state.get(prefix + "learning_identity")
        expected_policy = getattr(self.__owner, "learning_identity", None)
        self.VALIDATOR.validate_learning_identity(incoming, expected_policy)
        cluster = f"{prefix}cluster."
        names, students, replacements = self.__incoming_sites(state, cluster)
        if not names:
            return None
        self.VALIDATOR.validate_topology(self.__owner, self.__topology, names)
        self.VALIDATOR.validate_growth_counters(self.__owner, state, prefix)

        parents: set[str] = set()
        countdowns: dict[str, Tensor] = {}
        for name in names:
            path = f"{cluster}{name}."
            self.VALIDATOR.validate_neuron_counters(state, path)
            warmup_key = path + "warmup_remaining_steps"
            if self.__owner.growth_local_maturity_flag:
                self.__plan_maturity(state, path, name, names, parents, countdowns)
                continue
            self.VALIDATOR.validate_inactive_maturity(state, path, name)
            if warmup_key in state:
                countdown = state.get(warmup_key)
                self.VALIDATOR.validate_countdown(
                    countdown, warmup_key, self.__owner.growth_warmup_steps, name
                )
                countdowns[name] = cast(Tensor, countdown)
            elif self.__owner.growth_warmup_steps is not None:
                self.VALIDATOR.validate_initial_neuron(
                    name, self.__is_in_initial_grid(name)
                )
        return CheckpointPlan(
            names, frozenset(parents), countdowns, students, replacements
        )

    def validate_shapes(
        self,
        state: Mapping[str, object],
        prefix: str,
        neurons: Mapping[str, nn.Module],
    ) -> None:
        self.VALIDATOR.validate_shapes(self.__owner, state, prefix, neurons)

    def stage_processors(
        self,
        state: Mapping[str, Tensor],
        prefix: str,
        neurons: dict[str, Neuron],
        prepared: frozenset[str],
    ) -> None:
        """Resolve targets only from the caller's trusted configuration templates."""
        cluster = f"{prefix}cluster."
        pending: dict[str, Nucleus] = {}
        for name, site in neurons.items():
            path = f"{cluster}{name}."
            region = self.__owner.usage_region(site)
            if region is not None:
                self.VALIDATOR.validate_usage_progress(
                    state, path, region.freeze_after_batches is not None
                )
            stages = EvolutionPolicy.stages(region)
            explicit = bool(region and region.evolution_stages)
            self.VALIDATOR.validate_evolution_progress(
                state, path, stages, region, name in prepared
            )
            index = (
                int(state[path + "evolution_stage"])
                if path + "evolution_stage" in state
                else 0
            )
            site = self.__active_site(state, path, name, site, stages, index, explicit)
            neurons[name] = site
            if stages and index < len(stages):
                stage = stages[index]
                self.VALIDATOR.validate_student_progress(
                    state,
                    path,
                    stage.after_batches,
                    name in prepared,
                    site.student is not None,
                )
                if name in prepared:
                    student = site.student
                    if student is None:
                        with NeuronBirth.isolated_initialization():
                            student = site.build_student(stage.nucleus_config)
                        self.__owner.reserve_processor_capacity(student)
                        pending[name] = student
        for name, student in pending.items():
            site = neurons[name]
            site.student = student
            site.VALIDATOR.PROMOTION_VALIDATOR.validate_registration(
                site.student, student, "student"
            )

    def preflight_processors(self, state: Mapping[str, Tensor], prefix: str) -> None:
        """Check the final registration tree before PyTorch copies any tensor."""
        incoming = self.__processor_state(state, prefix)
        neurons = dict(self.__owner.cluster.items())
        for name, site in neurons.items():
            path = f"{prefix}cluster.{name}."
            if hasattr(site, "active_identity"):
                self.VALIDATOR.validate_active_weights(incoming, path, site.nucleus)
            if site.student is not None:
                self.VALIDATOR.validate_student_weights(incoming, path, site.student)
        self.VALIDATOR.validate_shapes(
            self.__owner, incoming, prefix, neurons, complete=True
        )

    def __processor_state(
        self, state: Mapping[str, Tensor], prefix: str
    ) -> Mapping[str, object]:
        # Reuse the child's declared migration on a shallow key copy. The real
        # load still executes each registered hook exactly once in normal order.
        by_site: dict[str, dict[str, object]] = {}
        cluster = f"{prefix}cluster."
        modules = cast(
            Iterator[tuple[str, nn.Module]],
            self.__owner.named_modules(remove_duplicate=False),
        )
        for name, module in modules:
            if (
                getattr(module, "checkpoint_key_migration_id", None) is None
                and getattr(module, "checkpoint_preparation_id", None) is None
            ):
                continue
            prepare: Callable[[dict[str, object], str], None] | None = getattr(
                module, "prepare_checkpoint_state", None
            )
            if prepare is None:
                continue
            # A recurrent site must not scan every other site's keys.
            if not by_site:
                for key, value in state.items():
                    site = key.removeprefix(cluster).partition(".")[0]
                    by_site.setdefault(site, {})[key] = value
            path = f"{prefix}{name}."
            site = path.removeprefix(cluster).partition(".")[0]
            prepare(by_site.setdefault(site, {}), path)
        if not by_site:
            return state
        return {
            key: value for group in by_site.values() for key, value in group.items()
        }

    def restore_introductions(self, state: Mapping[str, Tensor], prefix: str) -> None:
        for name, site in self.__owner.cluster.items():
            region = self.__owner.usage_region(site)
            if region is None or not region.evolution_stages:
                continue
            path = f"{prefix}cluster.{name}."
            index = int(state[path + "evolution_stage"])
            self.__restore_introduction(
                site, region.evolution_stages, index, state, path, site.student
            )

    def __active_site(
        self,
        state: Mapping[str, Tensor],
        path: str,
        name: str,
        site: Neuron,
        stages: tuple[NeuronEvolutionStage, ...],
        index: int,
        explicit: bool,
    ) -> Neuron:
        identity = state.get(path + "active_identity")
        if identity is not None:
            digest = bytes(cast(IndexRows[list[int]], identity.cpu()).tolist())
            target = (
                stages[index - 1].nucleus_config
                if index
                else self.__owner.replacement_configs.get(digest)
            )
            if (
                target is None
                and hasattr(site, "active_identity")
                and digest == self.__owner.cfg.architecture_identity(site.nucleus.cfg)
            ):
                target = site.nucleus.cfg
            self.VALIDATOR.validate_active_target(target, digest, path)
            assert target is not None
            if not hasattr(
                site, "active_identity"
            ) or digest != self.__owner.cfg.architecture_identity(site.nucleus.cfg):
                with NeuronBirth.isolated_initialization():
                    site = self.__owner.initialize_neuron(
                        *self.__topology.parse_neuron_name(name)
                    )
                    candidate = site.build_processor(target)
                    site.nucleus = candidate
                    site.VALIDATOR.PROMOTION_VALIDATOR.validate_registration(
                        site.nucleus, candidate, "nucleus"
                    )
                    self.__owner.reserve_processor_capacity(site.nucleus)
                site.sequence_compressor = None
                site.cfg = replace(
                    site.cfg,
                    nucleus_config=deepcopy(site.nucleus.cfg),
                    sequence_compression_config=None,
                )
                site.register_buffer(
                    "active_identity",
                    identity.to(site.batch_counter.device).clone(),
                )
                if index and not explicit:
                    site.register_buffer(
                        "evolution_stage", site.batch_counter.new_zeros(())
                    )
        elif hasattr(site, "active_identity"):
            with NeuronBirth.isolated_initialization():
                site = self.__owner.initialize_neuron(
                    *self.__topology.parse_neuron_name(name)
                )
        return site

    @staticmethod
    def __restore_introduction(
        site: Neuron,
        stages: tuple[NeuronEvolutionStage, ...],
        index: int,
        state: Mapping[str, Tensor],
        path: str,
        student: nn.Module | None,
    ) -> None:
        from emperor.experts import SoftExpertExpansion

        if index:
            length = stages[index - 1].introduction_batches
            if length:
                progress = int(state[path + "introduction_progress"]) + 1
                old = int(state[path + "introduced_experts"])
                SoftExpertExpansion.set_contribution(
                    site.nucleus, old, min(1.0, progress / length)
                )
                site.introduction_length = length if progress < length else 0
                site.advance_experts = None
        if student is not None and index < len(stages):
            length = stages[index].introduction_batches
            if length:
                SoftExpertExpansion.set_contribution(
                    student, int(state[path + "student_experts"]), 1.0 / length
                )

    def __plan_maturity(
        self,
        state: Mapping[str, Tensor],
        path: str,
        name: str,
        names: tuple[str, ...],
        parents: set[str],
        countdowns: dict[str, Tensor],
    ) -> None:
        age_key = path + "routed_training_calls"
        age = state.get(age_key)
        self.VALIDATOR.validate_counter(age, age_key)
        age = cast(Tensor, age)
        parent = state.get(path + "growth_parent_coordinate")
        warmup = path + "warmup_remaining_steps"
        if parent is None and warmup not in state and self.__is_in_initial_grid(name):
            return
        self.VALIDATOR.validate_parent_coordinate(parent, name)
        coordinate = self.__topology.coordinate_from_row(
            cast(IndexRows[list[int]], parent).tolist()
        )
        parent_name = self.__topology.neuron_name(*coordinate)
        duration = self.__owner.growth_warmup_steps
        remaining = max((duration or 0) - int(age), 0)
        self.VALIDATOR.validate_growth_parent(
            self.__topology, coordinate, parent_name, name, names, remaining
        )
        parents.add(name)
        if duration is not None:
            self.VALIDATOR.validate_counter(state.get(warmup), warmup)
            countdowns[name] = age.new_full((), remaining)
        else:
            self.VALIDATOR.validate_absent_countdown(state, warmup, name)

    def __incoming_sites(
        self,
        state_dict: Mapping[str, Tensor],
        cluster_prefix: str,
    ) -> tuple[tuple[str, ...], frozenset[str], bool]:
        incoming_neuron_names: dict[str, None] = {}
        route_predictors: set[str] = set()
        students: set[str] = set()
        replacements = False
        for state_key in state_dict:
            if not state_key.startswith(cluster_prefix):
                continue
            neuron_name, _, field = state_key[len(cluster_prefix) :].partition(".")
            if field.startswith("route_halting_model."):
                route_predictors.add(neuron_name)
            elif field.startswith("student."):
                students.add(neuron_name)
            elif field == "active_identity":
                replacements = True
            if neuron_name.startswith("neuron") or field in (
                "batch_counter",
                "atrophy_counter",
            ):
                incoming_neuron_names.setdefault(neuron_name, None)
        # Reject incompatible ownership before rebuilding the live grid.
        self.VALIDATOR.validate_halting_owner(
            self.__owner, incoming_neuron_names, route_predictors
        )
        return tuple(incoming_neuron_names), frozenset(students), replacements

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
