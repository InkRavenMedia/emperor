import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from emperor.compression import CompressionConfig
from emperor.config import ConfigBase, optional_field
from emperor.halting import ContinuousStabilityConfig, HaltingConfig, PredictionConfig
from emperor.layers import AttentionResidualConfig
from emperor.neuron._exit import ExitConfig, WeightedReadinessVoteConfig
from emperor.neuron._feedback.config import NeuronFeedbackConfig
from emperor.neuron._options import (
    NeuronHaltingOwnerOptions,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
    TerminalConnectionShapeOptions,
    TerminalRangeOptions,
    TerminalRoutingTreeDepthOptions,
)
from emperor.neuron._update.config import VisitOptimizerConfig
from emperor.sampler import SamplerConfig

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
    feedback: NeuronFeedbackConfig
    exit: ExitConfig
    update_option: NeuronUpdateOptions = field(
        default=NeuronUpdateOptions.BATCH, repr=False
    )
    optimizer_config: VisitOptimizerConfig | None = field(default=None, repr=False)

    def validate(self, width: int, max_steps: int) -> None:
        self.__validate_components(
            self.feedback, self.exit, self.update_option, self.optimizer_config
        )
        self.exit.validate(max_steps, width=width)
        self.feedback.validate(width)
        if (
            isinstance(self.exit, WeightedReadinessVoteConfig)
            and self.feedback.reconstruction is None
        ):
            raise ValueError("Local readiness voting requires reconstruction feedback.")

    @staticmethod
    def __validate_components(
        feedback: object, policy: object, update: object, optimizer: object
    ) -> None:
        if not isinstance(feedback, NeuronFeedbackConfig):
            raise TypeError("feedback must be a NeuronFeedbackConfig.")
        if not isinstance(policy, ExitConfig):
            raise TypeError("exit must be a concrete ExitConfig.")
        if not isinstance(update, NeuronUpdateOptions):
            raise TypeError("update_option requires a NeuronUpdateOptions value.")
        if optimizer is not None:
            if update is not NeuronUpdateOptions.PER_VISIT:
                raise ValueError("optimizer_config requires PER_VISIT.")
            if not isinstance(optimizer, VisitOptimizerConfig):
                raise TypeError("optimizer_config requires a VisitOptimizerConfig.")
            optimizer.validate()


@dataclass
class NeuronClusterConfig(ConfigBase):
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
        "initialization. Requires growth_threshold. Defaults to False."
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
        "continuation and beam width one. The image retains its route state."
    )

    def learning_identity(self) -> str:
        if self.learning_config is None:
            raise ValueError("A local learning identity requires learning_config.")
        assert self.neuron_config is not None
        contract: tuple[object, ...] = (
            "restored-local-v1",
            self.learning_config,
            self.neuron_config.terminal_config,
            self.entry_sampler_config,
            self.max_steps,
            self.sequence_routing_mode,
            self.sequence_preserve_positions,
        )
        policy = self.learning_config.exit
        if (
            isinstance(policy, WeightedReadinessVoteConfig)
            and policy.model_config is not None
        ):
            contract += ("readiness", policy.model_config)
        if self.learning_config.update_option is NeuronUpdateOptions.PER_VISIT:
            contract += (
                self.learning_config.update_option,
                self.learning_config.optimizer_config or VisitOptimizerConfig(),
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
        if self.sequence_routing_mode is not NeuronSequenceRoutingOptions.SEQUENTIAL:
            raise ValueError(
                "A hierarchical decoder cluster requires sequential routing"
            )
        neuron = self.neuron_config
        nucleus = neuron.nucleus_config if neuron is not None else None
        if nucleus is None or nucleus.model_config is None:
            raise ValueError("A sequential backbone requires a nucleus model_config")
        return nucleus.model_config

    @staticmethod
    def validate_routing_balance_loss_weight(
        weight: object,
        mode: NeuronSequenceRoutingOptions | None,
        *,
        has_routing_tree: bool = False,
    ) -> None:
        if weight is None:
            return
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("routing_balance_loss_weight must be a number.")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "routing_balance_loss_weight must be finite and non-negative."
            )
        if weight > 0 and mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            raise ValueError(
                "Positive routing_balance_loss_weight requires learned routing."
            )
        if weight > 0 and has_routing_tree:
            raise ValueError(
                "Positive routing_balance_loss_weight requires a flat terminal router. "
                "Set routing_tree_config to None or routing_balance_loss_weight to zero."
            )

    def _registry_owner(self) -> type:
        from emperor.neuron._cluster.model import NeuronCluster

        return NeuronCluster
