from __future__ import annotations

from model_runtime.packages import (
    InspectionConstructionLimits,
    ModelIdentity,
    ModelPackage,
)
from models._cluster_inspection import cluster_field_product_limits
from models._package_adapter import ModelPackageAdapter

_IDENTITY = ModelIdentity("vit", "expert_linear")


class _ModelPackageAdapter(ModelPackageAdapter):
    package_name = __name__
    identity = _IDENTITY


MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    inspection_construction_limits=InspectionConstructionLimits(
        field_product_limits=cluster_field_product_limits(enabled_when="CLUSTER_FLAG"),
    ),
)

__all__ = ["MODEL_PACKAGE"]
