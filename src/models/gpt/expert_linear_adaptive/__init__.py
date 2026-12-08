from __future__ import annotations

from model_runtime.packages import ModelIdentity, ModelPackage
from models.gpt._cluster import GptClusterAdapter

_IDENTITY = ModelIdentity("gpt", "expert_linear_adaptive")


class _ModelPackageAdapter(GptClusterAdapter):
    package_name = __name__
    identity = _IDENTITY


def _checkpoint_config_interpreter(tensor_shapes):
    from .checkpoint_metadata import checkpoint_config_overrides

    return checkpoint_config_overrides(tensor_shapes)


MODEL_PACKAGE = ModelPackage(
    _IDENTITY,
    _ModelPackageAdapter(),
    _checkpoint_config_interpreter=_checkpoint_config_interpreter,
)

__all__ = ["MODEL_PACKAGE"]
