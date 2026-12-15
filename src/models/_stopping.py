from dataclasses import MISSING, fields
from enum import Enum
from operator import getitem
from types import ModuleType
from typing import Annotated, Any, cast, get_type_hints

from emperor.experiments import ExperimentTask
from emperor.halting import (
    AnswerConvergenceConfig,
    CATEConfig,
    ConfidenceStabilityConfig,
    ContinuousStabilityConfig,
    DynamicConfidenceConfig,
    PredictionConfig,
    RavenConfig,
)
from emperor.neuron import NeuronSequenceRoutingOptions
from model_runtime.packages.configuration_metadata import Section


class ClusterStoppingOptions(Enum):
    CONFIDENCE_STABILITY = ConfidenceStabilityConfig
    RAVEN = RavenConfig
    CATE = CATEConfig
    DYNAMIC_CONFIDENCE = DynamicConfidenceConfig
    ANSWER_CONVERGENCE = AnswerConvergenceConfig
    CONTINUOUS_STABILITY = ContinuousStabilityConfig

    @property
    def required_task(self) -> ExperimentTask:
        if self is ClusterStoppingOptions.CONTINUOUS_STABILITY:
            return ExperimentTask.MASKED_IMAGE_PRETRAINING
        return ExperimentTask.IMAGE_CLASSIFICATION

    @classmethod
    def declare(
        cls, namespace: dict[str, Any], section: Section, *, tensor: bool
    ) -> None:
        selector = "CLUSTER_STOPPING_OPTION"
        annotations = namespace["__annotations__"]
        rules = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
        namespace[selector] = None
        annotations[selector] = Annotated[ClusterStoppingOptions | None, section]
        namespace.setdefault("_EXPLICIT_SEARCH_AXES", {})[selector] = tuple(cls)
        rules[selector] = {
            "CLUSTER_FLAG": (True,),
            "CLUSTER_HALTING_FLAG": (False,),
            "CLUSTER_BEAM_WIDTH": (None, 1),
            "LOCAL_LEARNING_READINESS_FLAG": (None, False),
        }
        if not tensor:
            rules[selector]["CLUSTER_ROUTING_MODE"] = (
                NeuronSequenceRoutingOptions.LEARNED,
            )
        for choice in cls:
            for name, kind in get_type_hints(choice.value).items():
                key = "CLUSTER_STOPPING_" + name.upper()
                namespace[key] = None
                annotations[key] = getitem(cast(Any, Annotated), (kind | None, section))
                applicable = rules.setdefault(key, {selector: ()})
                applicable[selector] += (choice,)

    @classmethod
    def consume(
        cls, kwargs: dict[str, Any], module: ModuleType, enabled: bool
    ) -> PredictionConfig | ContinuousStabilityConfig | None:
        choice = kwargs.pop("cluster_stopping_option", module.CLUSTER_STOPPING_OPTION)
        settings: dict[str, Any] = {}
        names = {field.name for variant in cls for field in fields(variant.value)}
        for name in names:
            key = "cluster_stopping_" + name
            value = kwargs.pop(key, getattr(module, key.upper()))
            if value is not None:
                settings[name] = value
        allowed: set[str] = {f.name for f in fields(choice.value)} if choice else set()
        stale = settings.keys() - allowed
        if stale:
            raise ValueError(f"Inactive cluster stopping settings: {sorted(stale)}.")
        if choice is None:
            return None
        if not enabled:
            raise ValueError("Cluster stopping requires cluster_flag.")
        required = {
            f.name
            for f in fields(choice.value)
            if f.default is MISSING and f.default_factory is MISSING
        }
        if missing := required - settings.keys():
            raise ValueError(
                f"{choice.name} requires explicit values for {sorted(missing)}."
            )
        return choice.value(**settings)
