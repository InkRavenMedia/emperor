"""Compatibility import for the original clustered ViT transfer helper."""

from models._masked_image_transfer import transfer_pretrained_backbone

__all__ = ["transfer_pretrained_backbone"]
