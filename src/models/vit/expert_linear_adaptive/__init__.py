from __future__ import annotations

from emperor.attention import SelfAttentionConfig
from emperor.experiments import ExperimentTask
from model_runtime.packages import (
    InspectionConstructionLimits,
    ModelIdentity,
    ModelPackage,
)
from models._cluster_inspection import cluster_field_product_limits
from models.vit._image_objective_adapter import VitImageObjectivePackageAdapter

_IDENTITY = ModelIdentity("vit", "expert_linear_adaptive")


class _ModelPackageAdapter(VitImageObjectivePackageAdapter):
    package_name = __name__
    identity = _IDENTITY


_INSPECTION_LIMITS = InspectionConstructionLimits(
    matrix_bank_estimate_when=("ATTENTION_OPTION", SelfAttentionConfig),
    field_product_limits=cluster_field_product_limits(enabled_when="CLUSTER_FLAG"),
)

MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    inspection_construction_limits=_INSPECTION_LIMITS,
    historical_experiment_tasks=frozenset({ExperimentTask.MIXED_IMAGE_CLASSIFICATION}),
)

__all__ = ["MODEL_PACKAGE"]
