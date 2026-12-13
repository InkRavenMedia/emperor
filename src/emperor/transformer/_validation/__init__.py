"""Shared validator for Transformer models, layers, and configuration pairs."""

from emperor.transformer._validation.construction import (
    TransformerValidator,
    validate_config_family,
)

__all__ = ("TransformerValidator", "validate_config_family")
