from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.attention import SelfAttentionConfig
from emperor.experiments import ExperimentTask
from model_runtime.packages import (
    InspectionConstructionLimits,
    ModelIdentity,
    ModelPackage,
)
from models._cluster_inspection import cluster_field_product_limits
from models._package_adapter import ModelPackageAdapter

if TYPE_CHECKING:
    from torch.nn import Module

    from emperor.config import ModelConfig

_IDENTITY = ModelIdentity("vit", "expert_linear_adaptive")


class _ModelPackageAdapter(ModelPackageAdapter):
    package_name = __name__
    identity = _IDENTITY

    def build_model(self, configuration: ModelConfig) -> Module:
        from .experiment_config import ImageClassificationReconstructionModelConfig

        if isinstance(configuration, ImageClassificationReconstructionModelConfig):
            from emperor.experiments.classifier import (
                ImageClassificationReconstructionExperiment,
            )

            from .model import ImageClassificationReconstruction

            return ImageClassificationReconstructionExperiment(
                ImageClassificationReconstruction(configuration),
                package_key=self.identity.catalog_key,
            )
        return super().build_model(configuration)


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
