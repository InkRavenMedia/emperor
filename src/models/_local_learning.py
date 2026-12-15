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
from emperor.layers import LayerStackConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    InputReconstructionConfig,
    LocalSequenceLearningConfig,
    NeuronClusterConfig,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    NeuronSequenceRoutingOptions,
    NeuronUpdateOptions,
    PreviousVisitSumConfig,
    SharedFeedbackConfig,
    VisitOptimizerConfig,
    WeightedReadinessVoteConfig,
)
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import adaptive_config_types
from models._projection_model import projection_stack_config

if TYPE_CHECKING:
    from models._cluster_config import ClusterOptions


@dataclass(frozen=True, slots=True)
class LocalLearningOptions:
    feedback_option: NeuronFeedbackOptions
    shared_flag: bool = True
    trunk_config: LinearLayerConfig | None = None
    reconstruction_config: LinearLayerConfig | None = None
    reconstruction_weight: float = 1.0
    memory_config: LinearLayerConfig | None = None
    memory_weight: float = 1.0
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
    readiness_model_config: LayerStackConfig | None = None
    update_option: NeuronUpdateOptions = NeuronUpdateOptions.BATCH
    optimizer_config: VisitOptimizerConfig | None = None

    @classmethod
    def declare(
        cls, namespace: dict[str, Any], section: Section, *, tensor: bool
    ) -> None:
        annotations = namespace["__annotations__"]
        namespace["FEEDBACK_OPTION"] = NeuronFeedbackOptions.DISABLED
        annotations["FEEDBACK_OPTION"] = Annotated[NeuronFeedbackOptions, section]
        axes = namespace.setdefault("_EXPLICIT_SEARCH_AXES", {})
        axes["FEEDBACK_OPTION"] = tuple(NeuronFeedbackOptions)
        namespace["UPDATE_OPTION"] = None
        annotations["UPDATE_OPTION"] = Annotated[NeuronUpdateOptions | None, section]
        axes["UPDATE_OPTION"] = tuple(NeuronUpdateOptions)
        constructors = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
        applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
        applicability["FEEDBACK_OPTION"] = {"CLUSTER_FLAG": (True,)}
        if not tensor:
            applicability["FEEDBACK_OPTION"]["CLUSTER_ROUTING_MODE"] = (
                NeuronSequenceRoutingOptions.LEARNED,
            )
        applicability["UPDATE_OPTION"] = cls._applicability("update_option")
        optimizer_types = get_type_hints(VisitOptimizerConfig)
        for field in fields(VisitOptimizerConfig):
            key = "LOCAL_LEARNING_" + field.name.upper()
            namespace[key] = None
            kind = optimizer_types[field.name]
            annotations[key] = getitem(cast(Any, Annotated), (kind | None, section))
            applicability[key] = {"UPDATE_OPTION": (NeuronUpdateOptions.PER_VISIT,)}
        for name, kind in get_type_hints(cls).items():
            if name in {"feedback_option", "update_option", "optimizer_config"}:
                continue
            key = "LOCAL_LEARNING_" + name.upper()
            namespace[key] = None
            annotations[key] = getitem(cast(Any, Annotated), (kind | None, section))
            applicability[key] = cls._applicability(name)
            if name.endswith("_config"):
                constructors[key] = adaptive_config_types()

    @staticmethod
    def _uses_field(option: NeuronFeedbackOptions, name: str) -> bool:
        if name.startswith(("reconstruction_", "readiness_")):
            return option.uses_reconstruction
        if name.startswith("memory_"):
            return option.uses_memory
        if name.startswith("synthetic_"):
            return option.uses_synthetic
        return option is not NeuronFeedbackOptions.DISABLED

    @classmethod
    def _applicability(cls, name: str) -> dict[str, tuple[object, ...]]:
        rules: dict[str, tuple[object, ...]] = {
            "FEEDBACK_OPTION": tuple(
                option
                for option in NeuronFeedbackOptions
                if cls._uses_field(option, name)
            )
        }
        if name == "trunk_config":
            rules["LOCAL_LEARNING_SHARED_FLAG"] = (None, True)
        elif name == "fixed_rounds":
            rules["LOCAL_LEARNING_READINESS_FLAG"] = (None, False)
        elif name.startswith("readiness_") and name != "readiness_flag":
            rules["LOCAL_LEARNING_READINESS_FLAG"] = (True,)
        return rules

    @classmethod
    def consume(
        cls,
        values: dict[str, Any],
        source: ModuleType,
        cluster_enabled: bool,
    ) -> LocalLearningOptions | None:
        option = values.pop("feedback_option", source.FEEDBACK_OPTION)
        if not isinstance(option, NeuronFeedbackOptions):
            raise TypeError("feedback_option requires a NeuronFeedbackOptions value.")
        update = values.pop("update_option", source.UPDATE_OPTION)
        if update is None:
            update = NeuronUpdateOptions.BATCH
        elif not isinstance(update, NeuronUpdateOptions):
            raise TypeError("update_option requires a NeuronUpdateOptions value.")
        elif option is NeuronFeedbackOptions.DISABLED:
            raise ValueError(
                "update_option is unavailable with feedback_option=DISABLED."
            )
        optimizer: dict[str, Any] = {}
        for field in fields(VisitOptimizerConfig):
            key = "local_learning_" + field.name
            value = values.pop(key, getattr(source, key.upper()))
            if value is not None:
                if update is not NeuronUpdateOptions.PER_VISIT:
                    raise ValueError(f"{key} requires update_option=PER_VISIT.")
                optimizer[field.name] = value
        supplied: dict[str, Any] = {}
        for field in fields(cls):
            if field.name in {"feedback_option", "update_option", "optimizer_config"}:
                continue
            key = "local_learning_" + field.name
            value = values.pop(key, getattr(source, key.upper()))
            if value is not None:
                if not cls._uses_field(option, field.name):
                    raise ValueError(
                        f"{key} is unavailable with feedback_option={option.name}."
                    )
                supplied[field.name] = value
        if option is NeuronFeedbackOptions.DISABLED:
            return None
        if not cluster_enabled:
            raise ValueError("Local learning requires cluster_flag.")
        if values.get(
            "sequence_expansion_flag", getattr(source, "SEQUENCE_EXPANSION_FLAG", False)
        ):
            raise ValueError(
                "Local learning requires fixed positions without sequence expansion."
            )
        options = cls(
            feedback_option=option,
            update_option=update,
            optimizer_config=VisitOptimizerConfig(**optimizer)
            if update is NeuronUpdateOptions.PER_VISIT
            else None,
            **supplied,
        )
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
        if self.optimizer_config is not None:
            self.optimizer_config.validate()
        if not self.shared_flag and self.trunk_config is not None:
            raise ValueError("local_learning_trunk_config requires shared feedback.")
        if self.readiness_flag and "fixed_rounds" in supplied:
            raise ValueError("Choose either local readiness or fixed rounds.")
        if not self.readiness_flag and any(
            name.startswith("readiness_") and name != "readiness_flag"
            for name in supplied
        ):
            raise ValueError(
                "Local readiness options require local_learning_readiness_flag."
            )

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

    def _projection(
        self, width: int, config: LinearLayerConfig | None, enabled: bool
    ) -> LinearLayerConfig | None:
        if not enabled:
            return None
        if config is not None:
            return config
        if self.shared_flag:
            return LinearLayerConfig(input_dim=width, output_dim=width, bias_flag=True)
        return self._adaptive_projection(width)

    def _projections(
        self, width: int
    ) -> SharedFeedbackConfig | IndependentFeedbackConfig:
        option = self.feedback_option
        reconstruction = self._projection(
            width, self.reconstruction_config, option.uses_reconstruction
        )
        memory = self._projection(width, self.memory_config, option.uses_memory)
        synthetic = self._projection(
            width, self.synthetic_config, option.uses_synthetic
        )
        if self.shared_flag:
            return SharedFeedbackConfig(
                trunk=self.trunk_config or self._adaptive_projection(width),
                reconstruction_readout=reconstruction,
                memory_readout=memory,
                synthetic_readout=synthetic,
            )
        return IndependentFeedbackConfig(
            reconstruction=reconstruction, memory=memory, synthetic=synthetic
        )

    def _feedback(self, width: int) -> NeuronFeedbackConfig:
        option = self.feedback_option
        reconstruction = (
            InputReconstructionConfig(weight=self.reconstruction_weight)
            if option.uses_reconstruction
            else None
        )
        memory = (
            PreviousVisitSumConfig(weight=self.memory_weight)
            if option.uses_memory
            else None
        )
        synthetic = (
            DirectInputGradientConfig(
                injection_weight=self.synthetic_injection_weight,
                return_weight=self.synthetic_return_weight,
            )
            if option.uses_synthetic
            else None
        )
        return NeuronFeedbackConfig(
            feedback_option=option,
            projections=self._projections(width),
            reconstruction=reconstruction,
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
                model_config=self.readiness_model_config,
            )
            if self.readiness_flag
            else FixedRoundsExitConfig(rounds=self.fixed_rounds)
        )
        learning = LocalSequenceLearningConfig(
            feedback=self._feedback(width),
            exit=exit_policy,
            update_option=self.update_option,
            optimizer_config=self.optimizer_config,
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
