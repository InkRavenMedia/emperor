"""Public interface for wrapping a shape-preserving computation in compression."""

from emperor.compression._base import Compression
from emperor.compression._config import CompressionConfig
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    RestorationOptions,
)

__all__ = (
    "Compression",
    "CompressionConfig",
    "CompressionAxisOptions",
    "CompressionOptions",
    "RestorationOptions",
)
