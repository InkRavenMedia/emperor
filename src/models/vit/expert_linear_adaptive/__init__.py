from __future__ import annotations

from model_runtime.packages import (
    InspectionConstructionLimits,
    ModelIdentity,
    ModelPackage,
)
from models._cluster_inspection import cluster_field_product_limits
from models._package_adapter import ModelPackageAdapter

_IDENTITY = ModelIdentity("vit", "expert_linear_adaptive")


class _ModelPackageAdapter(ModelPackageAdapter):
    package_name = __name__
    identity = _IDENTITY


_INSPECTION_LIMITS = InspectionConstructionLimits(
    matrix_bank_estimate_when_false="ATTENTION_HEAD_EXPERTS_FLAG",
    field_product_limits=cluster_field_product_limits(enabled_when="CLUSTER_FLAG"),
)

MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    inspection_construction_limits=_INSPECTION_LIMITS,
)

__all__ = ["MODEL_PACKAGE"]
