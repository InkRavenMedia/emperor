from __future__ import annotations

from collections import Counter
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

from torch import Tensor, device, nn

from emperor.neuron._cluster.validation import NeuronClusterValidator

if TYPE_CHECKING:
    from emperor.neuron._cluster.model import NeuronCluster
    from emperor.neuron._cluster.routing.state import NeuronClusterForwardContext
    from emperor.neuron._config import NeuronRegionConfig
    from emperor.neuron._neuron.core import Neuron


class NeuronUsage:
    """Apply one eligibility decision per site for the entire routed batch."""

    VALIDATOR = NeuronClusterValidator

    @staticmethod
    def frozen(neuron: Neuron, region: NeuronRegionConfig) -> bool:
        threshold = region.freeze_after_batches
        if threshold is None or bool(neuron.updates_resumed):
            return False
        elapsed = int(neuron.processed_batches) - threshold
        if elapsed < 0:
            return False
        interval = region.update_interval_batches
        return interval is None or (elapsed + 1) % interval != 0

    @staticmethod
    def storage(parameter: nn.Parameter) -> tuple[device, int]:
        # Distinct Parameter objects can be views of the same weight.
        pointer = (
            parameter.untyped_storage().data_ptr()
            if parameter.numel()
            else id(parameter)
        )
        return parameter.device, pointer

    @classmethod
    def attention_memory_ids(
        cls,
        neuron: Neuron,
        active_roles: Counter[tuple[device, int]],
        cluster_roles: Counter[tuple[device, int]],
    ) -> set[tuple[device, int]]:
        from emperor.attention import AttentionSourceMemoryConfig

        # A generator can itself be an expert or adaptive model. Select the
        # actual memory subtree, including its context scorer, by module type.
        memory_type = AttentionSourceMemoryConfig().registry_owner()
        modules = cast(
            "Iterator[tuple[str, nn.Module]]",
            neuron.nucleus.named_modules(remove_duplicate=False),
        )
        memory_roles = Counter(
            cls.storage(parameter)
            for path, module in modules
            if isinstance(module, memory_type)
            and path.rpartition(".")[2] == "source_memory"
            and "student" not in path.split(".")
            for _, parameter in module.named_parameters(remove_duplicate=False)
        )
        cls.VALIDATOR.validate_attention_memory_ownership(
            memory_roles, active_roles, cluster_roles
        )
        return set(memory_roles)

    def __init__(self, owner: NeuronCluster) -> None:
        self.owner = owner
        self.baseline: dict[Neuron, Tensor] = {}
        self.restore: list[nn.Parameter] = []
        self.stale_gradients: list[nn.Parameter] = []
        self.detached: list[Neuron] = []
        self.cluster_roles: Counter[tuple[device, int]] | None = None

    def begin(self, neuron: Neuron) -> None:
        """Decide once, on actual dispatch, before either processor or terminal runs."""
        if neuron in self.baseline or not neuron.training:
            return
        region = self.owner.usage_region(neuron)
        if region is None:
            return
        # The existing visit counter filters secondary supervision views.
        self.baseline[neuron] = neuron.batch_counter.clone()
        if not self.frozen(neuron, region):
            return
        self.__protect_parameters(neuron, bool(region.train_attention_source_memory))
        if region.detach_frozen_output:
            self.detached.append(neuron)
            neuron.detach_output = True

    def __protect_parameters(self, neuron: Neuron, train_memory: bool) -> None:
        if self.cluster_roles is None:
            # Registration and storage aliases can change between batches.
            # Inspect the cluster only once, on the first protected dispatch.
            self.cluster_roles = Counter(
                self.storage(p)
                for _, p in self.owner.named_parameters(remove_duplicate=False)
            )
        # Count every registered path to detect other owners, but change the
        # flags on each distinct Parameter only once, including tied weights.
        active_roles: Counter[tuple[device, int]] = Counter()
        active: dict[nn.Parameter, tuple[device, int]] = {}
        for role, parameter in neuron.named_parameters(remove_duplicate=False):
            if role.startswith("student."):
                continue
            key = self.storage(parameter)
            active_roles[key] += 1
            active[parameter] = key
        memory_ids: set[tuple[device, int]] = set()
        if train_memory:
            memory_ids = self.attention_memory_ids(
                neuron, active_roles, self.cluster_roles
            )
            self.VALIDATOR.validate_memory_trainability(active, memory_ids)
        else:
            self.VALIDATOR.validate_frozen_ownership(active_roles, self.cluster_roles)
        for parameter, key in active.items():
            if parameter.grad is not None:
                self.stale_gradients.append(parameter)
            if parameter.requires_grad and key not in memory_ids:
                self.restore.append(parameter)
                parameter.requires_grad_(False)

    @classmethod
    @contextmanager
    def route(
        cls, owner: NeuronCluster, context: NeuronClusterForwardContext
    ) -> Generator[None, None, None]:
        usage = cls(owner)
        context.usage = usage
        try:
            yield
        finally:
            context.usage = None
            # Restore before growth, so children inherit only permanent flags.
            for parameter in usage.restore:
                parameter.requires_grad_(True)
            for neuron in usage.detached:
                neuron.detach_output = False

        # Commit only after routing succeeds. A zero gradient tensor would
        # still permit optimizer momentum and weight decay.
        for parameter in usage.stale_gradients:
            parameter.grad = None
        for neuron, before in usage.baseline.items():
            processed = neuron.batch_counter > before
            neuron.processed_batches.add_(processed)
            if neuron.introduction_length and bool(processed):
                from emperor.neuron._evolution.policy import EvolutionPolicy

                EvolutionPolicy.advance_introduction(neuron)
