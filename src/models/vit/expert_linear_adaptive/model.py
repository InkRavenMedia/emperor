from torch import Tensor, nn

from emperor.layers import LayerState
from emperor.neuron import LocalLearningBatch
from models._masked_image import MaskedImageReadout
from models.vit._classifier import ExpertHeadClassifier, ImageTokenBackbone

from .experiment_config import (
    ExperimentConfig,
    ImageClassificationReconstructionModelConfig,
)


class Model(ExpertHeadClassifier):
    experiment_type = ExperimentConfig
    invalid_experiment_message = "config.experiment_config must be a ViT Expert Linear Adaptive ExperimentConfig."


class ImageClassificationReconstruction(MaskedImageReadout, nn.Module):
    """Share normalized ViT features between class and masked RGB readouts."""

    def __init__(self, config: ImageClassificationReconstructionModelConfig) -> None:
        super().__init__()
        self.cfg = config
        if config.reconstruction_head_config is not None:
            config.validate_patch_reconstruction(
                output_dim=config.reconstruction_head_config.output_dim
            )
        self.encoder = ImageTokenBackbone()
        self.encoder.build_backbone(config)
        self._local_learning = LocalLearningBatch.cluster_for(config) is not None
        class_head = config.classifier_head_config
        self.classifier = class_head.build() if class_head is not None else None
        self.decoder = None
        if config.reconstruction_head_config is not None:
            self._build_image_decoder(config, config.reconstruction_head_config)

    def forward(
        self,
        images: Tensor,
        *,
        mask: Tensor | None = None,
        classify: bool = True,
        reconstruct: bool = True,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        classifier = self.classifier if classify else None
        decoder = self.decoder if reconstruct else None
        if mask is not None and self.decoder is None:
            raise ValueError(
                "An image mask requires a reconstruction-enabled objective."
            )
        if decoder is not None and mask is None:
            mask = self.spatial_mask(images, deterministic=not self.training)
        encoded = self.encoder(
            images if mask is None else self._mask_image(images, mask)
        )
        logits = reconstruction = None
        class_auxiliary = reconstruction_auxiliary = None
        if classifier is not None:
            logits = classifier(encoded.hidden[:, 0, :])
            class_auxiliary = LayerState.module_loss(classifier)
        if decoder is not None:
            features = (
                encoded.hidden.detach() if self._local_learning else encoded.hidden
            )
            reconstruction = self._decode_image(features, images)
            reconstruction_auxiliary = LayerState.module_loss(decoder)
        auxiliary = LayerState.sum_losses(
            encoded.loss, class_auxiliary, reconstruction_auxiliary
        )
        return logits, reconstruction, auxiliary
