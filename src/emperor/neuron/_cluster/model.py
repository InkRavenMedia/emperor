from __future__ import annotations

import copy
from collections.abc import Generator, ItemsView, Mapping, ValuesView
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor
from torch.nn import ModuleDict
from torch.optim import Optimizer

from emperor._validation import ConfigurationVisit, DistributedForward
from emperor.compression import Compression
from emperor.neuron._cluster.checkpointing import ClusterCheckpointDelegate
from emperor.neuron._cluster.entry import EntrySampler
from emperor.neuron._cluster.plasticity import ClusterPlasticityDelegate
from emperor.neuron._cluster.routing import ClusterRoutingDelegate
from emperor.neuron._cluster.routing.balance import NeuronRoutingBalance
from emperor.neuron._cluster.routing.sequences import SequenceRouting
from emperor.neuron._cluster.routing.state import NeuronClusterForwardContext
from emperor.neuron._cluster.runtime_policy import NeuronRuntimePolicy
from emperor.neuron._cluster.topology import ClusterTopologyDelegate
from emperor.neuron._cluster.usage import NeuronUsage
from emperor.neuron._cluster.validation import NeuronClusterValidator
from emperor.neuron._config import NeuronClusterConfig, TerminalConfig
from emperor.neuron._evolution.boundary import NucleusBoundary
from emperor.neuron._evolution.policy import EvolutionPolicy
from emperor.neuron._learning.batch import LocalLearningBatch
from emperor.neuron._neuron.core import Neuron
from emperor.neuron._options import (
    NeuronHaltingGranularityOptions,
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
)
from emperor.neuron._trace import NeuronClusterTrace
from emperor.nn import Module
from emperor.sampler import RoutingBatch, SamplerModel

if TYPE_CHECKING:
    from emperor.halting import HaltingBase, HaltingStateBase
    from emperor.neuron._cluster.counters import GrowthCounterBaseline
    from emperor.neuron._config import NeuronRegionConfig, NucleusConfig
    from emperor.neuron._learning.batch import VisitBatchToken
    from emperor.neuron._neuron.core import SequenceState
    from emperor.neuron._nucleus import Nucleus
    from emperor.transformer import (
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )
    from emperor.transformer.sequence_expansion import SequenceExpansion

    class _ModuleState(Protocol):
        def __setstate__(self, state: dict[str, object]) -> None: ...


class NeuronGrid(ModuleDict):
    def __getitem__(self, key: str) -> Neuron:
        return cast(Neuron, super().__getitem__(key))

    def items(self) -> ItemsView[str, Neuron]:
        return cast(ItemsView[str, Neuron], super().items())

    def values(self) -> ValuesView[Neuron]:
        return cast(ValuesView[Neuron], super().values())


class NeuronCluster(Module):
    supervision_cluster = True
    VALIDATOR = NeuronClusterValidator
    __last_visit_batch: VisitBatchToken | None = None
    nucleus_regions: tuple[NeuronRegionConfig, ...] = ()
    tracks_usage = False
    freezes_neurons = False
    evolves_neurons = False
    __in_forward = False

    entry_coordinates: Tensor
    escape_counts: Tensor | None
    forwards_since_last_growth: Tensor | None
    total_growth_count: Tensor | None

    def __init__(
        self,
        cfg: NeuronClusterConfig,
        overrides: NeuronClusterConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_types(cfg, overrides, NeuronClusterConfig)
        self.cfg: NeuronClusterConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)

        assert self.cfg.neuron_config is not None and self.cfg.max_steps is not None
        self.replacement_configs: dict[bytes, NucleusConfig] = {}
        self.neuron_config = copy.deepcopy(self.cfg.neuron_config)
        self.nucleus_regions = copy.deepcopy(tuple(self.cfg.nucleus_regions or ()))
        self.tracks_usage = any(r.tracks_usage for r in self.nucleus_regions)
        self.freezes_neurons = any(
            r.freeze_after_batches is not None for r in self.nucleus_regions
        )
        self.evolves_neurons = any(
            region.evolution_stages for region in self.nucleus_regions
        )
        self.learning_config = copy.deepcopy(self.cfg.learning_config)
        self.sequence_routing_mode = self.cfg.sequence_routing_mode
        self.halting_granularity = (
            self.cfg.halting_granularity or NeuronHaltingGranularityOptions.SEQUENCE
        )
        self.sequence_preserve_positions = (
            self.halting_granularity is NeuronHaltingGranularityOptions.TOKEN
            or bool(self.cfg.sequence_preserve_positions)
        )
        self.routing_balance_loss_weight = self.cfg.routing_balance_loss_weight
        self.growth_local_maturity_flag = bool(self.cfg.growth_local_maturity_flag)
        self.entry_sampler_config = EntrySampler.resolve(self.cfg)
        self.__initialize_grid_dimensions()
        self.max_steps: int = self.cfg.max_steps
        self.beam_width: int = 1 if self.cfg.beam_width is None else self.cfg.beam_width
        self.__inherited_batch_multiplier = 1
        self.growth_threshold: int | None = self.cfg.growth_threshold
        self.growth_cooldown_steps: int | None = self.cfg.growth_cooldown_steps
        self.max_total_growths: int | None = self.cfg.max_total_growths
        self.growth_warmup_steps: int | None = self.cfg.growth_warmup_steps
        self.pruning_threshold: int | None = self.cfg.pruning_threshold
        self.escape_driven_growth_flag: bool = bool(self.cfg.escape_driven_growth_flag)
        self.mitosis_initialization_flag: bool = bool(
            self.cfg.mitosis_initialization_flag
        )
        self.halting_owner = self.cfg.halting_owner or NeuronHaltingOwnerOptions.CLUSTER
        self.halting_config = self.cfg.halting_config
        if self.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON:
            self.halting_config = copy.deepcopy(self.halting_config)
        terminal = self.neuron_config.terminal_config
        assert terminal is not None and terminal.input_dim is not None
        self.input_dim = terminal.input_dim
        self.sequence_expansion = self.__claim_expansion()

        self.__initialize_buffers()
        self.__initialize_delegates()
        self.cluster = self.__initialize_cluster()
        self.entry_sampler = self.__build_entry_sampler()
        self.halting_model = self.__build_halting_model()
        self.__initialize_checkpoint_state()
        DistributedForward.register(self)

    def __claim_expansion(self) -> SequenceExpansion | None:
        from emperor.transformer.sequence_expansion import SequenceExpansionConfig

        declarations = ConfigurationVisit.expansions(self.neuron_config.nucleus_config)
        if not declarations or declarations[0].policy is None:
            return None
        declaration = declarations[0]
        ConfigurationVisit.expansions(self.neuron_config.nucleus_config, claim=True)
        for region in self.nucleus_regions:
            ConfigurationVisit.expansions(region.nucleus_config, claim=True)
            for stage in EvolutionPolicy.stages(region):
                ConfigurationVisit.expansions(stage.nucleus_config, claim=True)
        if declaration.policy is None or not declaration.policy.enabled:
            return None
        self.sequence_preserve_positions = True
        return cast(
            "SequenceExpansion",
            declaration.build(SequenceExpansionConfig(embedding_dim=self.input_dim)),
        )

    def __initialize_grid_dimensions(self) -> None:
        assert self.cfg.x_axis_total_neurons is not None
        assert self.cfg.y_axis_total_neurons is not None
        assert self.cfg.z_axis_total_neurons is not None
        self.x_axis_total_neurons: int = self.cfg.x_axis_total_neurons
        self.y_axis_total_neurons: int = self.cfg.y_axis_total_neurons
        self.z_axis_total_neurons: int = self.cfg.z_axis_total_neurons
        self.initial_x_axis_total_neurons: int = self.__resolve_initial_dimension(
            self.cfg.initial_x_axis_total_neurons,
            self.x_axis_total_neurons,
        )
        self.initial_y_axis_total_neurons: int = self.__resolve_initial_dimension(
            self.cfg.initial_y_axis_total_neurons,
            self.y_axis_total_neurons,
        )
        self.initial_z_axis_total_neurons: int = self.__resolve_initial_dimension(
            self.cfg.initial_z_axis_total_neurons,
            self.z_axis_total_neurons,
        )
        self.initial_x_axis_start: int = self.__resolve_initial_axis_start(
            self.initial_x_axis_total_neurons,
            self.x_axis_total_neurons,
        )
        self.initial_y_axis_start: int = self.__resolve_initial_axis_start(
            self.initial_y_axis_total_neurons,
            self.y_axis_total_neurons,
        )
        self.initial_z_axis_start: int = self.__resolve_initial_axis_start(
            self.initial_z_axis_total_neurons,
            self.z_axis_total_neurons,
        )

    def __resolve_initial_dimension(
        self,
        configured_value: int | None,
        maximum_value: int,
    ) -> int:
        return maximum_value if configured_value is None else configured_value

    def __resolve_initial_axis_start(
        self,
        initial_value: int,
        maximum_value: int,
    ) -> int:
        return ((maximum_value - initial_value) // 2) + 1

    def __initialize_buffers(self) -> None:
        if self.nucleus_regions:
            self.register_buffer(
                "region_identity",
                torch.tensor(list(self.cfg.region_identity()), dtype=torch.uint8),
            )
        identity = self.__configured_learning_identity()
        if identity is not None:
            self.register_buffer("learning_identity", identity)
        self.register_buffer(
            "entry_coordinates",
            self.__initialize_entry_coordinates(),
            persistent=False,
        )
        self.__initialize_escape_counts()
        self.__initialize_growth_budget_counters()

    def __configured_learning_identity(self) -> Tensor | None:
        if self.cfg.learning_config is None:
            return None
        identity = bytes.fromhex(self.cfg.learning_identity())
        return torch.tensor(list(identity), dtype=torch.uint8)

    def __initialize_entry_coordinates(self) -> Tensor:
        x_indices = torch.arange(
            self.initial_x_axis_start,
            self.initial_x_axis_start + self.initial_x_axis_total_neurons,
            dtype=torch.long,
        )
        y_indices = torch.arange(
            self.initial_y_axis_start,
            self.initial_y_axis_start + self.initial_y_axis_total_neurons,
            dtype=torch.long,
        )
        z_indices = torch.tensor([self.initial_z_axis_start], dtype=torch.long)
        return torch.cartesian_prod(x_indices, y_indices, z_indices)

    def __initialize_escape_counts(self) -> None:
        if self.escape_driven_growth_flag:
            self.register_buffer(
                "escape_counts",
                torch.zeros(
                    self.x_axis_total_neurons,
                    self.y_axis_total_neurons,
                    self.z_axis_total_neurons,
                    dtype=torch.long,
                ),
                persistent=True,
            )
        else:
            self.escape_counts = None

    def __initialize_growth_budget_counters(self) -> None:
        if self.growth_cooldown_steps is not None:
            self.register_buffer(
                "forwards_since_last_growth",
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )
        else:
            self.forwards_since_last_growth = None
        if self.max_total_growths is not None:
            self.register_buffer(
                "total_growth_count",
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )
        else:
            self.total_growth_count = None

    def __initialize_delegates(self) -> None:
        self.__topology = ClusterTopologyDelegate(self)
        self.__plasticity = ClusterPlasticityDelegate(self, self.__topology)
        self.__routing = ClusterRoutingDelegate(
            self,
            self.__topology,
            self.__plasticity,
        )

    def __initialize_cluster(self) -> NeuronGrid:
        grid = NeuronGrid()
        for position in product(
            range(
                self.initial_x_axis_start,
                self.initial_x_axis_start + self.initial_x_axis_total_neurons,
            ),
            range(
                self.initial_y_axis_start,
                self.initial_y_axis_start + self.initial_y_axis_total_neurons,
            ),
            range(
                self.initial_z_axis_start,
                self.initial_z_axis_start + self.initial_z_axis_total_neurons,
            ),
        ):
            name = self.__topology.neuron_name(*position)
            grid[name] = self.initialize_neuron(*position)
        return grid

    def add_neuron(self, cluster: ModuleDict, name: str, instance: Neuron) -> None:
        cluster[name] = instance

    def initialize_neuron(
        self,
        x: int,
        y: int,
        z: int,
        runtime_template: Module | None = None,
    ) -> Neuron:
        template = self.neuron_config
        # The fallback is the final implicit region, after all explicit boxes.
        region_index = len(self.nucleus_regions)
        for index, region in enumerate(self.nucleus_regions):
            if region.contains((x, y, z)):
                template = replace(template, nucleus_config=region.nucleus_config)
                region_index = index
                break
        neuron_config = copy.deepcopy(template)
        terminal_config = neuron_config.terminal_config
        assert terminal_config is not None
        terminal_overrides = TerminalConfig(
            x_axis_position=x,
            y_axis_position=y,
            z_axis_position=z,
        )
        neuron_config.terminal_config = self._override_config(
            terminal_config,
            terminal_overrides,
        )
        initialized_neuron = cast(Neuron, neuron_config.build())
        initialized_neuron.boundary = self.boundary
        if self.nucleus_regions:
            initialized_neuron.nucleus_region_index = region_index
            region = self.usage_region(initialized_neuron)
            if region is not None:
                EvolutionPolicy.initialize(initialized_neuron, region)
        if self.sequence_expansion is not None:
            Compression.bind_expanding_sequence(initialized_neuron)
        self.reserve_processor_capacity(initialized_neuron.nucleus)
        if self.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON:
            assert self.halting_config is not None
            initialized_neuron.initialize_route_halting(
                self.halting_config, self.input_dim
            )
        if self.learning_config is not None:
            initialized_neuron.initialize_learning(self.learning_config, self.input_dim)
        if self.growth_local_maturity_flag:
            initialized_neuron.register_buffer(
                "routed_training_calls", initialized_neuron.batch_counter.new_zeros(())
            )
        existing_cluster = getattr(self, "cluster", None)
        if runtime_template is None and existing_cluster:
            runtime_template = next(iter(existing_cluster.values()))
        if runtime_template is not None:
            cluster_device, cluster_dtype = self.__current_device_and_dtype()
            NeuronRuntimePolicy(
                template=runtime_template,
                cluster_device=cluster_device,
                cluster_dtype=cluster_dtype,
            ).apply(initialized_neuron)
            return initialized_neuron
        self.__move_to_current_context(initialized_neuron)
        return initialized_neuron

    def usage_region(self, neuron: Neuron) -> NeuronRegionConfig | None:
        index = neuron.nucleus_region_index
        if index is None or index == len(self.nucleus_regions):
            return None
        region = self.nucleus_regions[index]
        return region if region.tracks_usage else None

    def resume_updates(self, x: int, y: int, z: int) -> None:
        """Permanently release this site's freeze schedule without resetting usage."""
        neuron = self.cluster[self.__topology.neuron_name(x, y, z)]
        if hasattr(neuron, "updates_resumed"):
            self.VALIDATOR.validate_usage_boundary(self.__in_forward)
            neuron.updates_resumed.fill_(True)

    def prepare_student(self, x: int, y: int, z: int) -> Nucleus | None:
        """Between batches, attach the configured student once if this site is ready.

        Returns only the newly prepared nucleus. Use its own optimizer and
        explicit Neuron.imitation_loss calls. Normal routing never selects it.
        """
        site = self.cluster[self.__topology.neuron_name(x, y, z)]
        return EvolutionPolicy(self, site).prepare()

    def register_replacement(self, config: NucleusConfig) -> None:
        """Trust an externally built processor template for strict reconstruction."""
        self.VALIDATOR.validate_replacement_template(self.cfg, config)
        self.replacement_configs[self.cfg.architecture_identity(config)] = (
            copy.deepcopy(config)
        )

    def replace_nucleus(
        self,
        x: int,
        y: int,
        z: int,
        replacement: Nucleus,
        *,
        probe: Tensor | SequenceState,
        optimizers: tuple[Optimizer, ...] = (),
        schedulers: tuple[object, ...] = (),
    ) -> Nucleus:
        site = self.cluster[self.__topology.neuron_name(x, y, z)]
        return EvolutionPolicy(self, site).replace(
            replacement, probe=probe, optimizers=optimizers, schedulers=schedulers
        )

    def promote_student(
        self,
        x: int,
        y: int,
        z: int,
        *,
        probe: Tensor | SequenceState,
        optimizers: tuple[Optimizer, ...] = (),
        schedulers: tuple[object, ...] = (),
        student_optimizer: Optimizer | None = None,
    ) -> Nucleus:
        site = self.cluster[self.__topology.neuron_name(x, y, z)]
        site.VALIDATOR.validate_student_attached(site.student)
        assert site.student is not None
        return EvolutionPolicy(self, site).replace(
            site.student,
            probe=probe,
            optimizers=optimizers,
            schedulers=schedulers,
            promoting=True,
            student_optimizer=student_optimizer,
        )

    def discard_student(
        self, x: int, y: int, z: int, *, student_optimizer: Optimizer | None = None
    ) -> None:
        site = self.cluster[self.__topology.neuron_name(x, y, z)]
        EvolutionPolicy(self, site).discard(student_optimizer)

    @property
    def processor_batch_multiplier(self) -> int:
        multiplier = self.__inherited_batch_multiplier
        if self.sequence_routing_mode is NeuronSequenceRoutingOptions.LEARNED:
            multiplier *= self.beam_width
        return multiplier

    def reserve_processor_capacity(self, processor: Nucleus) -> None:
        """Reserve room once per new processor for packed beam visits."""
        multiplier = self.processor_batch_multiplier
        if multiplier == 1:
            return
        for child in processor.modules():
            if isinstance(child, NeuronCluster):
                child.__inherited_batch_multiplier *= multiplier
            expand = getattr(type(child), "expand_attention_batch_capacity", None)
            if callable(expand):
                expand(child, multiplier)

    def __current_device_and_dtype(
        self,
    ) -> tuple[torch.device, torch.dtype | None]:
        cluster_device = None
        for parameter in self.parameters():
            cluster_device = parameter.device
            if parameter.is_floating_point() or parameter.is_complex():
                return parameter.device, parameter.dtype

        for buffer in self.buffers():
            if cluster_device is None:
                cluster_device = buffer.device
            if buffer.is_floating_point() or buffer.is_complex():
                return buffer.device, buffer.dtype

        return cluster_device or torch.device("cpu"), None

    def __move_to_current_context(self, module: Module) -> Module:
        device, dtype = self.__current_device_and_dtype()
        if dtype is None:
            return module.to(device=device)
        return module.to(device=device, dtype=dtype)

    def __build_entry_sampler(self) -> SamplerModel:
        if self.entry_sampler_config.router_config is None:
            return cast(SamplerModel, self.entry_sampler_config.build())
        return self.entry_sampler_config.build_with_router_input_dim(self.input_dim)

    def __build_halting_model(self) -> HaltingBase[HaltingStateBase] | None:
        if (
            self.halting_config is None
            or self.halting_owner is NeuronHaltingOwnerOptions.WINNING_NEURON
        ):
            return None
        dimensions = type(self.halting_config)(input_dim=self.input_dim)
        return cast(
            "HaltingBase[HaltingStateBase]",
            self.halting_config.build(overrides=dimensions),
        )

    def __initialize_checkpoint_state(self) -> None:
        self.growth_counters_are_global = False
        self.checkpoint_removed_parameter_ids: set[int] = set()
        self.__checkpointing = ClusterCheckpointDelegate(self, self.__topology)
        self.__checkpointing.install_hooks()

    def preview_checkpoint_topology(
        self, state: Mapping[str, Tensor], prefix: str = ""
    ) -> AbstractContextManager[None]:
        """Temporarily register checkpoint processors for read-only identity checks."""
        return self.__checkpointing.preview_topology(state, prefix)

    @cached_property
    def boundary(self) -> NucleusBoundary:
        """All sites and the outer routing pass share one lifetime guard."""
        boundary = NucleusBoundary(clustered=True)
        boundary.bind(self)
        return boundary

    def __setstate__(self, state: dict[str, object]) -> None:
        self.VALIDATOR.validate_serialized_state(state)
        cast("_ModuleState", super()).__setstate__(state)
        if "halting_granularity" not in state:
            self.halting_granularity = NeuronHaltingGranularityOptions.SEQUENCE
        self.boundary.bind(self)
        if "boundary" not in state:
            self.replacement_configs = {}
            for site in self.cluster.values():
                site.boundary = self.boundary
        if "_NeuronCluster__inherited_batch_multiplier" not in state:
            self.__inherited_batch_multiplier = 1
            for neuron in self.cluster.values():
                self.reserve_processor_capacity(neuron.nucleus)
        if "learning_config" not in state:
            saved: Tensor | None = getattr(self, "learning_identity", None)
            configured = self.__configured_learning_identity()
            self.VALIDATOR.validate_serialized_learning_identity(saved, configured)
            self.learning_config = copy.deepcopy(self.cfg.learning_config)
        DistributedForward.register(self)

    @contextmanager
    def __forward_scope(
        self,
        input: Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState,
    ) -> Generator[bool, None, None]:
        with DistributedForward.bind(self) as check_children:
            if check_children:
                self.VALIDATOR.validate_distributed_route(self)
            self.__prepare_inference(input)
            with self.__training_scope() as training, RoutingBatch.collect(training):
                if (self.tracks_usage or self.boundary.replaced) and training:
                    self.VALIDATOR.validate_usage_tracking(
                        self.freezes_neurons
                        or self.evolves_neurons
                        or self.boundary.replaced
                    )
                previous = self.__in_forward
                self.__in_forward = True
                try:
                    with self.boundary.processing():
                        yield training
                finally:
                    self.__in_forward = previous

    def forward(
        self,
        input: Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState,
        return_trace: bool = False,
    ) -> (
        tuple[Tensor, Tensor]
        | tuple[Tensor, Tensor, NeuronClusterTrace]
        | TransformerEncoderLayerState
        | TransformerDecoderLayerState
        | tuple[
            TransformerEncoderLayerState | TransformerDecoderLayerState,
            NeuronClusterTrace,
        ]
    ):
        self.VALIDATOR.validate_input(self, input, return_trace)
        with self.__forward_scope(input) as training:
            context = self.__forward_context()
            usage = (
                NeuronUsage.route(self, context)
                if self.tracks_usage
                and training
                and not RoutingBatch.in_backward()
                and not torch.is_inference_mode_enabled()
                and (input if isinstance(input, Tensor) else input.hidden).numel()
                else nullcontext()
            )
            baseline = (
                self.__plasticity.counters.capture_growth_counter_baseline()
                if training
                else None
            )
            if isinstance(input, Tensor):
                with usage:
                    output, loss, tensor_trace = self.__route_tensor(
                        input, return_trace, context
                    )
                if training and (self.learning_config is None or input.numel()):
                    self.__finish_training_forward(baseline, context)
                self.boundary.track(output, loss)
                if return_trace:
                    assert tensor_trace is not None
                    return output, loss, tensor_trace
                return output, loss

            routing = SequenceRouting(self, self.__routing, self.__topology)
            with usage:
                result, steps = routing.run(input, return_trace, context)
            if training and (self.learning_config is None or input.hidden.size(0)):
                self.__finish_training_forward(baseline, context)
            self.boundary.track(result.hidden, result.loss)
            if return_trace:
                return result, routing.trace(input.hidden.shape, steps)
            return result

    def __prepare_inference(
        self,
        input: Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState,
    ) -> None:
        from emperor.halting import ReferenceRun

        reference = ReferenceRun.current.get()
        if reference is not None:
            self.VALIDATOR.validate_reference_inference(self)
            features = self.__reference_features(input)
            reference.enter(self, features.detach(), self.max_steps + 1)
        if reference is not None or (
            self.cfg.stopping_config is not None and not self.training
        ):
            from emperor.halting import TaskReadout

            TaskReadout.require()

    @classmethod
    def __reference_features(
        cls,
        input: Tensor | TransformerEncoderLayerState | TransformerDecoderLayerState,
    ) -> Tensor:
        if isinstance(input, Tensor):
            cls.VALIDATOR.validate_reference_tensor_rank(input)
            return input

        from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens

        cls.VALIDATOR.validate_reference_encoder(input)
        input = cast("TransformerEncoderLayerState", input)
        tokens = SequenceTokens.from_state(input, preserve_positions=True)
        cls.VALIDATOR.validate_reference_padding(tokens.padding)
        return tokens.hidden

    @contextmanager
    def __training_scope(self) -> Generator[bool, None, None]:
        learning = self.learning_config
        if learning is None or learning.update_option is NeuronUpdateOptions.BATCH:
            yield self.training
            return
        if self.training and torch.is_grad_enabled() and LocalLearningBatch.is_active():
            yield True
            self.__last_visit_batch = LocalLearningBatch.finish_forward(
                self.__last_visit_batch
            )
            return

        from emperor.layers import RecurrentRuntimeStateGuard
        from emperor.nn import ForwardSchedule

        with ForwardSchedule.freeze():
            if self.training:
                with RecurrentRuntimeStateGuard().isolate_reference_forward(self):
                    yield False
            else:
                yield False

    def __route_tensor(
        self,
        input: Tensor,
        return_trace: bool,
        forward_context: NeuronClusterForwardContext,
    ) -> tuple[Tensor, Tensor, NeuronClusterTrace | None]:
        flattened_input = input.reshape(-1, input.shape[-1])
        if self.learning_config is None:
            routed_output, auxiliary_loss, trace = self.__routing.propagate(
                flattened_input,
                tuple(input.shape),
                return_trace,
                forward_context,
            )
        else:
            routing = SequenceRouting(self, self.__routing, self.__topology)
            routed_output, auxiliary_loss, trace = routing.local_tensor(
                flattened_input, tuple(input.shape), return_trace, forward_context
            )
        if forward_context.processing_loss is not None:
            auxiliary_loss = auxiliary_loss + forward_context.processing_loss
        auxiliary_loss = forward_context.add_routing_loss(auxiliary_loss)
        routed_output = routed_output.reshape(
            *input.shape[:-1],
            routed_output.shape[-1],
        )

        return routed_output, auxiliary_loss, trace

    def __forward_context(self) -> NeuronClusterForwardContext:
        weight = self.routing_balance_loss_weight
        if weight:
            balance = NeuronRoutingBalance(self, self.__topology, weight)
            return NeuronClusterForwardContext(routing_balance=balance)
        return NeuronClusterForwardContext()

    def __finish_training_forward(
        self,
        growth_baseline: GrowthCounterBaseline | None,
        context: NeuronClusterForwardContext,
    ) -> None:
        self.__plasticity.advance_grown_neuron_warmup()
        self.__plasticity.check_neuron_growth(growth_baseline, context)
        self.__plasticity.check_neuron_atrophy(context)
