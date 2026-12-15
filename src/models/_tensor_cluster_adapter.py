from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from models._package_adapter import ModelPackageAdapter

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from models._cluster_config import ClusterOptions


class TensorClusterPackageAdapter(ModelPackageAdapter):
    cluster_stage = "model_config"
    cluster_kind = "tensor"
    cluster_parametric: ClassVar[bool] = False

    def build_cluster_stage(
        self,
        stage: ConfigBase,
        width: int,
        options: ClusterOptions,
        *,
        sequence_length: int | None = None,
    ) -> ConfigBase:
        from models._cluster_tensor import build_tensor_cluster_stage

        return build_tensor_cluster_stage(
            stage, width, options, parametric=self.cluster_parametric
        )
