import hashlib
import re
from dataclasses import dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, cast

from emperor.compression import CompressionConfig
from emperor.config import ConfigBase, optional_field
from emperor.halting import ContinuousStabilityConfig, HaltingConfig, PredictionConfig
from emperor.layers import AttentionResidualConfig
from emperor.neuron._exit import ExitConfig, WeightedReadinessVoteConfig
from emperor.neuron._feedback.config import NeuronFeedbackConfig
from emperor.neuron._options import (
    NeuronHaltingGranularityOptions,
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
    TerminalConnectionShapeOptions,
    TerminalRangeOptions,
    TerminalRoutingTreeDepthOptions,
)
from emperor.neuron._update.config import VisitOptimizerConfig
from emperor.neuron._validation.configuration import (
    LocalSequenceLearningValidator,
    NeuronClusterConfigValidator,
)
from emperor.sampler import SamplerConfig
from emperor.supervision import SupervisionConfig

if TYPE_CHECKING:
    from emperor.memory import DynamicMemoryConfig


@dataclass
class NucleusConfig(ConfigBase):
    model_config: ConfigBase | None = optional_field(
        "Config for the model applied inside the nucleus."
    )

    def _registry_owner(self) -> type:
        from emperor.neuron._nucleus import Nucleus

        return Nucleus


@dataclass
class NeuronEvolutionStage(ConfigBase):
    """One explicitly promoted capacity target at a cumulative usage threshold."""

    after_batches: int = field(
        metadata={
            "help": "Distinct routed training batches at this site before preparation."
        }
    )
    nucleus_config: NucleusConfig = field(
        metadata={"help": "Complete compatible target processor."}
    )
    initialization: str = field(
        default="fresh",
        metadata={
            "help": "Fresh weights, mean of existing experts, or copy of expert zero."
        },
    )
    introduction_batches: int = field(
        default=0,
        metadata={
            "help": "Positive ramp length for mean/copy expansion. Zero gives full contributions immediately."
        },
    )
    imitation_batches: int | None = optional_field(
        "Minimum explicit student optimizer steps before promotion."
    )
    tolerance: float | None = optional_field(
        "Maximum held-out mean squared error permitted at promotion."
    )


@dataclass
class NeuronRegionConfig(ConfigBase):
    """Replace only the nucleus in a one-based, inclusive (x, y, z) box."""

    minimum: tuple[int, int, int]
    maximum: tuple[int, int, int]
    nucleus_config: NucleusConfig
    student_after_batches: int | None = optional_field(
        "Training batches routed to this neuron before explicit preparation is "
        "allowed. Set together with student_config to opt in."
    )
    student_config: NucleusConfig | None = optional_field(
        "The one permitted student for prepare_student. Promotion is explicit."
    )
    freeze_after_batches: int | None = optional_field(
        "Allow the first N routed training batches to update this neuron's "
        "own parameters. Further visits preserve input gradients by default."
    )
    update_interval_batches: int | None = optional_field(
        "After the freeze threshold, allow every kth received batch to update."
    )
    detach_frozen_output: bool | None = optional_field(
        "Also detach the outgoing hidden signal on frozen batches."
    )
    train_attention_source_memory: bool | None = optional_field(
        "On frozen batches keep training the active nucleus's attention source "
        "memory generator and learned context. Requires a connected output."
    )

    evolution_stages: tuple[NeuronEvolutionStage, ...] | None = optional_field(
        "Ordered capacity targets with strictly increasing cumulative usage thresholds. "
        "Use instead of the single student_config option."
    )

    @property
    def tracks_usage(self) -> bool:
        return (
            bool(self.evolution_stages)
            or self.student_config is not None
            or self.freeze_after_batches is not None
        )

    def contains(self, position: tuple[int, int, int]) -> bool:
        return all(
            low <= coordinate <= high
            for low, coordinate, high in zip(
                self.minimum, position, self.maximum, strict=True
            )
        )


@dataclass
class AxonsConfig(ConfigBase):
    memory_config: "DynamicMemoryConfig | None" = optional_field(
        "Optional memory model applied after the nucleus. Set to None for identity."
    )

    def _registry_owner(self) -> type:
        from emperor.neuron._axons import Axons

        return Axons


@dataclass
class TerminalRoutingTreeConfig(ConfigBase):
    depth: TerminalRoutingTreeDepthOptions | None = optional_field(
        "Total routing depth. TWO adds one direction decision before the "
        "connection sampler; THREE adds two direction decisions."
    )
    direction_branch_counts: tuple[int, ...] | None = optional_field(
        "Maximum number of spatial regions at each direction level. The tuple "
        "must contain depth - 1 entries."
    )
    direction_top_k: tuple[int, ...] | None = optional_field(
        "Number of spatial regions selected at each direction level. The tuple "
        "must contain depth - 1 entries."
    )
    direction_sampler_config: SamplerConfig | None = optional_field(
        "Optional sampler template for direction routers. When omitted, the "
        "terminal connection sampler is used as the template."
    )


@dataclass
class TerminalConfig(ConfigBase):
    input_dim: int | None = optional_field(
        "Feature dimension of the tensor routed by the terminal."
    )
    x_axis_position: int | None = optional_field("Current neuron x-axis coordinate.")
    y_axis_position: int | None = optional_field("Current neuron y-axis coordinate.")
    z_axis_position: int | None = optional_field("Current neuron z-axis coordinate.")
    xy_axis_range: TerminalRangeOptions | None = optional_field(
        "Neighbor range on each side of the x and y axes."
    )
    z_axis_range: TerminalRangeOptions | None = optional_field(
        "Neighbor range on each side of the z axis."
    )
    sampler_config: SamplerConfig | None = optional_field(
        "Sampler configuration used to choose terminal connections."
    )
    connection_shape: TerminalConnectionShapeOptions | None = optional_field(
        "Required geometry of the terminal's connection neighborhood. BOX "
        "is the full cartesian box of the configured ranges; CROSS keeps "
        "only the three axis lines through the neuron; SPHERE keeps box "
        "offsets inside the ellipsoid inscribed in the box; DIAGONAL keeps "
        "one x-shaped pair of lines in each of the xy and yz planes; "
        "CROSS_DIAGONAL combines the CROSS and DIAGONAL neighborhoods. For a flat "
        "Terminal, sampler num_experts must match the connection count. "
        "A tree derives sampler dimensions from its spatial partitions."
    )
    routing_tree_config: TerminalRoutingTreeConfig | None = optional_field(
        "Optional hierarchical spatial router. When omitted, Terminal retains "
        "the single flat sampler path and checkpoint key layout."
    )

    def _registry_owner(self) -> type:
        from emperor.neuron._terminal import Terminal

        return Terminal


@dataclass
class NeuronConfig(ConfigBase):
    supervision_configs: (
        tuple[SupervisionConfig, ...] | list[SupervisionConfig] | None
    ) = field(
        default=None,
        kw_only=True,
        repr=False,
        metadata={
            "help": "Training objectives at this boundary, evaluated by the enclosing supervised task."
        },
    )
    nucleus_config: NucleusConfig | None = optional_field(
        "Nucleus stage configuration."
    )
    axons_config: AxonsConfig | None = optional_field("Axons stage configuration.")
    terminal_config: TerminalConfig | None = optional_field(
        "Terminal routing stage configuration."
    )
    coordinate_embedding_flag: bool | None = optional_field(
        "When True, a fixed sinusoidal encoding of the neuron's (x, y, z) "
        "coordinate is added to the nucleus and terminal inputs so "
        "processing and routing are position-aware. Requires "
        "terminal_config.input_dim of at least 3. Defaults to False."
    )
    sequence_residual_config: AttentionResidualConfig | None = optional_field(
        "Per-neuron attention residual over completed whole-sequence routing rounds."
    )
    sequence_compression_config: CompressionConfig | None = optional_field(
        "Compress each incoming sequence before the Nucleus and restore its token "
        "positions before the Axons. Independent of compression inside the Nucleus."
    )

    def _registry_owner(self) -> type:
        from emperor.neuron._neuron import Neuron

        return Neuron


@dataclass(frozen=True)
class LocalSequenceLearningConfig:
    VALIDATOR = LocalSequenceLearningValidator

    feedback: NeuronFeedbackConfig
    exit: ExitConfig
    update_option: NeuronUpdateOptions = field(
        default=NeuronUpdateOptions.BATCH, repr=False
    )
    optimizer_config: VisitOptimizerConfig | None = field(default=None, repr=False)

    def validate(self, width: int, max_steps: int) -> None:
        self.VALIDATOR.validate(self, width, max_steps)


@dataclass
class NeuronClusterConfig(ConfigBase):
    VALIDATOR = NeuronClusterConfigValidator

    x_axis_total_neurons: int | None = optional_field(
        "Maximum cluster capacity along the x axis."
    )
    y_axis_total_neurons: int | None = optional_field(
        "Maximum cluster capacity along the y axis."
    )
    z_axis_total_neurons: int | None = optional_field(
        "Maximum cluster capacity along the z axis."
    )
    initial_x_axis_total_neurons: int | None = optional_field(
        "Initially instantiated cluster size along the x axis, centered within "
        "x_axis_total_neurons. Defaults to x_axis_total_neurons."
    )
    initial_y_axis_total_neurons: int | None = optional_field(
        "Initially instantiated cluster size along the y axis, centered within "
        "y_axis_total_neurons. Defaults to y_axis_total_neurons."
    )
    initial_z_axis_total_neurons: int | None = optional_field(
        "Initially instantiated cluster size along the z axis, centered within "
        "z_axis_total_neurons. Defaults to z_axis_total_neurons."
    )
    entry_sampler_config: SamplerConfig | None = optional_field(
        "Optional sampler used to route inputs into initialized entry-plane neurons."
    )
    max_steps: int | None = optional_field(
        "Positive bound on learned route steps after entry. Sequential "
        "routing visits the fixed grid in coordinate order."
    )
    beam_width: int | None = optional_field(
        "Number of routes kept alive per sample during traversal. With a "
        "width of 2 or more, every step expands each live route's top-k "
        "branches, multiplies each branch probability by its parent's path "
        "probability, and prunes back to this many routes. Pruning and "
        "probability underflow may discard mass; the final output directly "
        "sums surviving route values weighted by their path probabilities "
        "without normalization. A width of 1 keeps the single-route weighted "
        "continuation. Defaults to 1."
    )
    growth_threshold: int | None = optional_field(
        "Neuron process_signal call count that triggers growth. Counted in "
        "training mode only and includes speculative top-k branch "
        "evaluations. With growth_local_maturity_flag, this is a lifetime "
        "minimum for every occupied coordinate in the parent's terminal reach "
        "and for the parent itself. Training with dynamic growth or pruning must "
        "install NeuronClusterOptimizerSyncCallback (as the Neuron Model "
        "Packages do) or provide equivalent optimizer and distributed "
        "synchronization. Set to None to disable."
    )
    growth_cooldown_steps: int | None = optional_field(
        "Minimum training forwards between two growth events. The cooldown "
        "counter starts at zero, so the first growth also waits this many "
        "forwards. Requires growth_threshold. Set to None to disable."
    )
    max_total_growths: int | None = optional_field(
        "Lifetime budget of grown neurons; once reached, growth stops "
        "permanently. The growth count persists in checkpoints. Requires "
        "growth_threshold. Set to None for unlimited growth."
    )
    growth_warmup_steps: int | None = optional_field(
        "Length of the linear ramp from 1/growth_warmup_steps to 1 for a "
        "grown neuron's output weight. With growth_local_maturity_flag, "
        "warmup blends the birth parent's output with the grown neuron's "
        "output and advances only on its routed training calls. Otherwise, "
        "warmup blends the input with its output and advances on every "
        "training cluster forward. Progress persists in checkpoints. "
        "Requires growth_threshold. Set to None to disable."
    )
    pruning_threshold: int | None = optional_field(
        "Synchronized atrophy count that triggers pruning of an idle neuron. "
        "A neuron's atrophy counter resets to zero on any training forward "
        "in which it receives a process_signal call (on any rank) and "
        "increments otherwise; a neuron grown this forward counts as used, "
        "so fresh neurons get a full grace period. When the cross-rank "
        "minimum reaches this threshold the most atrophied neuron outside "
        "the entry plane is removed, at most one per forward. Freed "
        "coordinates become growth candidates again. Set to None to disable."
    )
    escape_driven_growth_flag: bool | None = optional_field(
        "When True, growth placement targets the empty connection coordinate "
        "with the highest accumulated escape count (routes that selected a "
        "missing in-capacity neuron), falling back to the Manhattan-closest "
        "empty connection when no escapes were recorded. Requires "
        "growth_threshold. Defaults to False."
    )
    mitosis_initialization_flag: bool | None = optional_field(
        "When True, a grown neuron copies the grown-from neuron's parameters "
        "perturbed by 1% relative gaussian noise instead of using a fresh "
        "initialization. Across regions the nucleus starts fresh. Attached "
        "students are never inherited. Requires growth_threshold. Defaults to False."
    )
    halting_config: HaltingConfig | None = optional_field(
        "Optional route halting template. Learned sequences support stick "
        "breaking, soft halting and adaptive computation time (ACT). "
        "Sequential routing requires this field to be omitted."
    )
    neuron_config: NeuronConfig | None = optional_field(
        "Base neuron configuration used for each cluster coordinate."
    )
    sequence_routing_mode: NeuronSequenceRoutingOptions | None = optional_field(
        "Route whole encoder sequences in coordinate order or by learned terminals. "
        "Decoders require sequential visits. Omit for tensor routing."
    )
    sequence_preserve_positions: bool | None = optional_field(
        "Keep padding slots at their original positions during sequence routing."
    )
    routing_balance_loss_weight: float | None = optional_field(
        "Weight of the auxiliary loss that balances learned routing across neurons. "
        "Omitted or zero disables the loss."
    )
    growth_local_maturity_flag: bool | None = optional_field(
        "Require the growth parent and occupied neurons it can reach directly "
        "to reach the growth threshold in lifetime routed training calls and "
        "settle at full Nucleus processing depth. Requires growth_threshold. "
        "Defaults to False."
    )
    stopping_config: PredictionConfig | ContinuousStabilityConfig | None = field(
        default=None,
        kw_only=True,
        metadata={
            "help": "Inference stopping on the task readout of each routed sample."
        },
    )
    learning_config: LocalSequenceLearningConfig | None = optional_field(
        "Local feedback and single-producer exit for learned encoder routes."
    )
    halting_owner: NeuronHaltingOwnerOptions | None = optional_field(
        "CLUSTER (default) shares one route gate. WINNING_NEURON gives each "
        "Neuron a separate ACT gate for learned encoder sequences with RAW "
        "continuation and beam width one."
    )
    nucleus_regions: (
        tuple[NeuronRegionConfig, ...] | list[NeuronRegionConfig] | None
    ) = optional_field(
        "Ordered, inclusive boxes in one-based (x, y, z) grid coordinates. "
        "The first matching region selects the nucleus at creation. Unmatched "
        "positions use neuron_config.nucleus_config. Omit for a uniform cluster."
    )
    halting_granularity: NeuronHaltingGranularityOptions | None = optional_field(
        "SEQUENCE (default) shares one stopping decision across the sequence. "
        "TOKEN uses the winning Neuron's ACT gate independently at each original "
        "position while keeping one spatial route per sequence."
    )

    def region_identity(self) -> bytes:
        """Include non-tensor settings such as loop limits and expert selection."""
        assert self.neuron_config is not None
        contract = (
            "nucleus-regions-v1",
            self.neuron_config.nucleus_config,
            tuple(self.nucleus_regions or ()),
        )
        return self.architecture_identity(contract)

    @classmethod
    def architecture_identity(cls, contract: object) -> bytes:
        stable = re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(cls.__region_value(contract)))
        return hashlib.sha256(stable.encode()).digest()

    @classmethod
    def __region_value(cls, value: object) -> object:
        # Some architecture settings (including compression) have repr=False.
        if is_dataclass(value) and not isinstance(value, type):
            return (
                type(value).__module__,
                type(value).__qualname__,
                tuple(
                    (item.name, cls.__region_value(getattr(value, item.name)))
                    for item in fields(value)
                    if item.init
                    # Preserve legacy identities when a nucleus is itself a cluster.
                    and (
                        item.name != "halting_granularity"
                        or not isinstance(value, NeuronClusterConfig)
                        or value.halting_granularity
                        is NeuronHaltingGranularityOptions.TOKEN
                    )
                    and (
                        item.name
                        not in ("train_attention_source_memory", "evolution_stages")
                        or getattr(value, item.name)
                    )
                ),
            )
        if isinstance(value, (tuple, list)):
            items = cast(tuple[object, ...] | list[object], value)
            return tuple(cls.__region_value(item) for item in items)
        if isinstance(value, dict):
            mapping = cast(dict[str, object], value)
            return {key: cls.__region_value(mapping[key]) for key in sorted(mapping)}
        return value

    def learning_identity(self) -> str:
        self.VALIDATOR.validate_learning_identity_config(self.learning_config)
        learning = cast(LocalSequenceLearningConfig, self.learning_config)
        assert self.neuron_config is not None
        contract: tuple[object, ...] = (
            "restored-local-v1",
            learning,
            self.neuron_config.terminal_config,
            self.entry_sampler_config,
            self.max_steps,
            self.sequence_routing_mode,
            self.sequence_preserve_positions,
        )
        policy = learning.exit
        if (
            isinstance(policy, WeightedReadinessVoteConfig)
            and policy.model_config is not None
        ):
            contract += ("readiness", policy.model_config)
        if learning.update_option is NeuronUpdateOptions.PER_VISIT:
            contract += (
                learning.update_option,
                learning.optimizer_config or VisitOptimizerConfig(),
            )
        terminal = self.neuron_config.terminal_config
        for role, sampler in (
            ("terminal", terminal.sampler_config if terminal else None),
            ("entry", self.entry_sampler_config),
        ):
            if sampler is not None and sampler.has_routing_policy:
                contract += (role, sampler.balancing_config, sampler.selection_config)
        stable = re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(contract))
        return hashlib.sha256(stable.encode()).hexdigest()

    def sequential_backbone_config(self) -> ConfigBase:
        self.VALIDATOR.validate_sequential_routing(self.sequence_routing_mode)
        neuron = self.neuron_config
        nucleus = neuron.nucleus_config if neuron is not None else None
        self.VALIDATOR.validate_backbone_model(nucleus)
        return cast(ConfigBase, cast(NucleusConfig, nucleus).model_config)

    @classmethod
    def validate_routing_balance_loss_weight(
        cls,
        weight: object,
        mode: NeuronSequenceRoutingOptions | None,
        *,
        has_routing_tree: bool = False,
    ) -> None:
        cls.VALIDATOR.validate_routing_balance_loss_weight(
            weight, mode, has_routing_tree=has_routing_tree
        )

    def _registry_owner(self) -> type:
        from emperor.neuron._cluster.model import NeuronCluster

        return NeuronCluster
