from __future__ import annotations

from model_runtime.packages import ModelIdentity, ModelPackage
from model_runtime.packages.settings_validation import BuildSettingsValidation
from models._cluster_inspection import CLUSTER_INSPECTION_LIMITS
from models._tensor_cluster_adapter import TensorClusterPackageAdapter

SETTINGS_VALIDATION = BuildSettingsValidation(
    "models.parametric.parametric_generator",
    allow_integer_floats=False,
    allow_full_dropout=True,
)

_IDENTITY = ModelIdentity("parametric", "parametric_generator")


class _ModelPackageAdapter(TensorClusterPackageAdapter):
    package_name = __name__
    identity = _IDENTITY
    cluster_parametric = True


MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    inspection_construction_limits=CLUSTER_INSPECTION_LIMITS,
)

__all__ = ["MODEL_PACKAGE"]
