from __future__ import annotations

from model_runtime.packages import ModelIdentity, ModelPackage
from model_runtime.packages.settings_validation import BuildSettingsValidation
from models._cluster_inspection import CLUSTER_INSPECTION_LIMITS
from models._package_adapter import ModelPackageAdapter

SETTINGS_VALIDATION = BuildSettingsValidation(
    "models.mlp_mixer.linear_adaptive",
    allow_integer_floats=False,
    allow_full_dropout=True,
)

_IDENTITY = ModelIdentity("mlp_mixer", "linear_adaptive")


class _ModelPackageAdapter(ModelPackageAdapter):
    package_name = __name__
    identity = _IDENTITY
    cluster_stage = "encoder_config"


MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    inspection_construction_limits=CLUSTER_INSPECTION_LIMITS,
)

__all__ = ["MODEL_PACKAGE"]
