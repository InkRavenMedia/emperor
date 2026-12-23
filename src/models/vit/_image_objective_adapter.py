"""Defer importing the ViT task and readouts until model construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

from models._package_adapter import ModelPackageAdapter

if TYPE_CHECKING:
    from torch.nn import Module

    from emperor.config import ModelConfig


class VitImageObjectivePackageAdapter(ModelPackageAdapter):
    def build_model(self, configuration: ModelConfig) -> Module:
        from models.vit._classification_reconstruction import (
            ImageClassificationReconstruction,
            ImageClassificationReconstructionModelConfig,
        )

        if isinstance(configuration, ImageClassificationReconstructionModelConfig):
            from emperor.experiments.classifier import (
                ImageClassificationReconstructionExperiment,
            )

            return ImageClassificationReconstructionExperiment(
                ImageClassificationReconstruction(configuration),
                package_key=self.identity.catalog_key,
            )
        return super().build_model(configuration)
