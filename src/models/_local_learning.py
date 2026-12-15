from __future__ import annotations

from dataclasses import dataclass, fields, replace
from operator import getitem
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, cast, get_type_hints

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    InputReconstructionConfig,
    LocalSequenceLearningConfig,
    NeuronClusterConfig,
    NeuronFeedbackConfig,
    NeuronSequenceRoutingOptions,
    PreviousVisitSumConfig,
    SharedFeedbackConfig,
    WeightedReadinessVoteConfig,
)
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import adaptive_config_types
from models._projection_model import projection_stack_config

if TYPE_CHECKING:
    from models._cluster_config import ClusterOptions


@dataclass(frozen=True, slots=True)
class LocalLearningOptions:
    shared_flag: bool = True
    trunk_config: LinearLayerConfig | None = None
    reconstruction_config: LinearLayerConfig | None = None
    reconstruction_weight: float = 1.0
    memory_flag: bool = False
    memory_config: LinearLayerConfig | None = None
    memory_weight: float = 1.0
    synthetic_flag: bool = False
    synthetic_config: LinearLayerConfig | None = None
    synthetic_injection_weight: float = 0.01
    synthetic_return_weight: float = 1.0
    readiness_flag: bool = False
    fixed_rounds: int = 2
    readiness_min_rounds: int = 1
    readiness_threshold: float = 0.75
    readiness_target_threshold: float = 0.25
    readiness_loss_weight: float = 0.1
    readiness_shared_summary_flag: bool = False

    @classmethod
    def declare(
        cls, namespace: dict[str, Any], section: Section, *, tensor: bool
    ) -> None:
        annotations = namespace["__annotations__"]
        namespace["LOCAL_LEARNING_FLAG"] = False
        annotations["LOCAL_LEARNING_FLAG"] = Annotated[bool, section]
        constructors = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
        applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
        applicability["LOCAL_LEARNING_FLAG"] = {"CLUSTER_FLAG": (True,)}
        if not tensor:
            applicability["LOCAL_LEARNING_FLAG"]["CLUSTER_ROUTING_MODE"] = (
                NeuronSequenceRoutingOptions.LEARNED,
            )
        for name, kind in get_type_hints(cls).items():
            key = "LOCAL_LEARNING_" + name.upper()
            namespace[key] = None
            annotations[key] = getitem(cast(Any, Annotated), (kind | None, section))
            applicability[key] = cls._applicability(name)
            if name.endswith("_config"):
                constructors[key] = adaptive_config_types()

    @staticmethod
    def _applicability(name: str) -> dict[str, tuple[bool | None, ...]]:
        rules: dict[str, tuple[bool | None, ...]] = {"LOCAL_LEARNING_FLAG": (True,)}
        role, _, setting = name.partition("_")
        if name == "trunk_config":
            rules["LOCAL_LEARNING_SHARED_FLAG"] = (None, True)
        elif name == "fixed_rounds":
            rules["LOCAL_LEARNING_READINESS_FLAG"] = (None, False)
        elif role in {"memory", "synthetic", "readiness"} and setting != "flag":
            rules[f"LOCAL_LEARNING_{role.upper()}_FLAG"] = (True,)
        return rules

    @classmethod
    def consume(
        cls,
        values: dict[str, Any],
        source: ModuleType,
        cluster_enabled: bool,
    ) -> LocalLearningOptions | None:
        enabled = values.pop("local_learning_flag", source.LOCAL_LEARNING_FLAG)
        supplied: dict[str, Any] = {}
        for field in fields(cls):
            key = "local_learning_" + field.name
            value = values.pop(key, getattr(source, key.upper()))
            if value is not None:
                supplied[field.name] = value
        if not enabled:
            if supplied:
                raise ValueError("Local feedback options require local_learning_flag.")
            return None
        if not cluster_enabled:
            raise ValueError("Local learning requires cluster_flag.")
        if values.get(
            "sequence_expansion_flag", getattr(source, "SEQUENCE_EXPANSION_FLAG", False)
        ):
            raise ValueError(
                "Local learning requires fixed positions without sequence expansion."
            )
        options = cls(**supplied)
        options._validate_selection(set(supplied))
        return options

    @staticmethod
    def validate_cluster(cluster: ClusterOptions) -> None:
        if cluster.routing_mode not in (None, NeuronSequenceRoutingOptions.LEARNED):
            raise ValueError(
                "Local learning requires cluster_routing_mode LEARNED for sequences."
            )
        if cluster.halting_flag or cluster.routing_balance_loss_weight:
            raise ValueError(
                "Local learning requires cluster_halting_flag=False and zero cluster_routing_balance_loss_weight."
            )
        if any(
            value
            for name, value in cluster.advanced.items()
            if name.startswith("CLUSTER_TERMINAL_SAMPLER_")
            and name.endswith("_LOSS_WEIGHT")
        ):
            raise ValueError("Local learning requires zero Terminal sampler penalties.")
        if (
            cluster.advanced.get("CLUSTER_BEAM_WIDTH", 1) != 1
            or cluster.advanced.get("CLUSTER_TERMINAL_ROUTING_TREE_DEPTH") is not None
        ):
            raise ValueError(
                "Local learning requires beam width one and a flat Terminal."
            )

    def _validate_selection(self, supplied: set[str]) -> None:
        if not self.shared_flag and self.trunk_config is not None:
            raise ValueError("local_learning_trunk_config requires shared feedback.")
        if self.readiness_flag and "fixed_rounds" in supplied:
            raise ValueError("Choose either local readiness or fixed rounds.")
        for role, enabled in (
            ("memory", self.memory_flag),
            ("synthetic", self.synthetic_flag),
            ("readiness", self.readiness_flag),
        ):
            flag = role + "_flag"
            if not enabled and any(
                name.startswith(role + "_") and name != flag for name in supplied
            ):
                raise ValueError(f"Local {role} options require local_learning_{flag}.")

    @staticmethod
    def _adaptive_projection(width: int) -> AdaptiveLinearLayerConfig:
        scorer = projection_stack_config(
            LinearLayerConfig(bias_flag=True), num_layers=1, hidden_dim=width
        )
        return AdaptiveLinearLayerConfig(
            input_dim=width,
            output_dim=width,
            bias_flag=True,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                weight_config=MatrixWeightsMixtureConfig(
                    num_experts=width, model_config=scorer
                )
            ),
        )

    def _projections(
        self, width: int
    ) -> SharedFeedbackConfig | IndependentFeedbackConfig:
        if self.shared_flag:
            readout = LinearLayerConfig(
                input_dim=width, output_dim=width, bias_flag=True
            )
            return SharedFeedbackConfig(
                trunk=self.trunk_config or self._adaptive_projection(width),
                reconstruction_readout=self.reconstruction_config or readout,
                memory_readout=(self.memory_config or readout)
                if self.memory_flag
                else None,
                synthetic_readout=(self.synthetic_config or readout)
                if self.synthetic_flag
                else None,
            )
        return IndependentFeedbackConfig(
            reconstruction=self.reconstruction_config
            or self._adaptive_projection(width),
            memory=(self.memory_config or self._adaptive_projection(width))
            if self.memory_flag
            else None,
            synthetic=(self.synthetic_config or self._adaptive_projection(width))
            if self.synthetic_flag
            else None,
        )

    def _feedback(self, width: int) -> NeuronFeedbackConfig:
        memory = (
            PreviousVisitSumConfig(weight=self.memory_weight)
            if self.memory_flag
            else None
        )
        synthetic = (
            DirectInputGradientConfig(
                injection_weight=self.synthetic_injection_weight,
                return_weight=self.synthetic_return_weight,
            )
            if self.synthetic_flag
            else None
        )
        return NeuronFeedbackConfig(
            projections=self._projections(width),
            reconstruction=InputReconstructionConfig(weight=self.reconstruction_weight),
            memory=memory,
            synthetic=synthetic,
        )

    @staticmethod
    def _validate_grouping(
        feedback: NeuronFeedbackConfig, sequence_length: int
    ) -> None:
        projections = feedback.projections
        readouts = projections.readouts()
        for role, layer in (
            ("trunk", projections.trunk),
            ("reconstruction", readouts.reconstruction),
            ("memory", readouts.memory),
            ("synthetic", readouts.synthetic),
        ):
            if not isinstance(layer, AdaptiveLinearLayerConfig):
                continue
            augmentation = layer.adaptive_augmentation_config
            if augmentation is None or augmentation.grouping_config is None:
                continue
            if augmentation.grouping_config.sequence_length != sequence_length:
                raise ValueError(
                    f"Feedback {role} grouping sequence_length must match the "
                    f"routed sequence length {sequence_length}."
                )

    def configure(
        self,
        cluster: NeuronClusterConfig,
        *,
        width: int,
        terminal_top_k: int,
        sequence_length: int | None,
    ) -> NeuronClusterConfig:
        if sequence_length is None:
            raise ValueError("Local feedback requires a resolved sequence length.")
        assert cluster.neuron_config is not None and cluster.max_steps is not None
        terminal = cluster.neuron_config.terminal_config
        assert terminal is not None and terminal.sampler_config is not None
        if terminal.sampler_config.top_k != terminal_top_k:
            raise ValueError(
                "cluster_terminal_top_k exceeds the available Terminal connections."
            )
        exit_policy = (
            WeightedReadinessVoteConfig(
                min_rounds=self.readiness_min_rounds,
                threshold=self.readiness_threshold,
                target_threshold=self.readiness_target_threshold,
                loss_weight=self.readiness_loss_weight,
                shared_summary_flag=self.readiness_shared_summary_flag,
            )
            if self.readiness_flag
            else FixedRoundsExitConfig(rounds=self.fixed_rounds)
        )
        learning = LocalSequenceLearningConfig(
            feedback=self._feedback(width), exit=exit_policy
        )
        learning.validate(width, cluster.max_steps)
        self._validate_grouping(learning.feedback, sequence_length)
        return replace(
            cluster,
            learning_config=learning,
            sequence_preserve_positions=True
            if cluster.sequence_routing_mode is not None
            else None,
        )
