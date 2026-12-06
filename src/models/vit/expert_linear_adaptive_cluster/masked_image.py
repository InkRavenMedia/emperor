"""Compatibility import for the original clustered ViT pretrainer."""

from models._masked_image import MaskedImagePretrainer as _SharedPretrainer

from .experiment_config import MaskedImageModelConfig
from .model import Model


class MaskedImagePretrainer(_SharedPretrainer):
    def __init__(self, config: MaskedImageModelConfig) -> None:
        super().__init__(
            config, Model, package_key="vit/expert_linear_adaptive_cluster"
        )


__all__ = ["MaskedImagePretrainer"]
