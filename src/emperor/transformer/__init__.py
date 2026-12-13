"""Public Interface for Transformer construction and execution."""

from emperor.transformer._config import (
    TransformerConfig,
    TransformerDecoderBlockLayerConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderBlockLayerConfig,
    TransformerEncoderLayerConfig,
)
from emperor.transformer._feed_forward.config import (
    FeedForwardConfig,
    SwiGLUFeedForwardConfig,
)
from emperor.transformer._feed_forward.soft_moe import build_soft_moe_stack
from emperor.transformer._feed_forward.variants.standard import FeedForward
from emperor.transformer._feed_forward.variants.swiglu import SwiGLUFeedForward
from emperor.transformer._layers.blocks import (
    TransformerDecoderBlockLayer,
    TransformerEncoderBlockLayer,
)
from emperor.transformer._layers.decoder import TransformerDecoderLayer
from emperor.transformer._layers.encoder import TransformerEncoderLayer
from emperor.transformer._model import Transformer
from emperor.transformer._state import (
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from emperor.transformer.sequence_expansion import (
    SequenceExpansion,
    SequenceExpansionConfig,
    SequenceExpansionRecord,
    SequenceExpansionResult,
)

__all__ = (
    "SequenceExpansion",
    "SequenceExpansionConfig",
    "SequenceExpansionRecord",
    "SequenceExpansionResult",
    "TransformerEncoderLayerState",
    "Transformer",
    "TransformerConfig",
    "TransformerEncoderLayer",
    "TransformerEncoderBlockLayer",
    "TransformerDecoderBlockLayer",
    "TransformerDecoderLayerState",
    "TransformerDecoderLayer",
    "TransformerEncoderLayerConfig",
    "TransformerEncoderBlockLayerConfig",
    "TransformerDecoderBlockLayerConfig",
    "TransformerDecoderLayerConfig",
    "build_soft_moe_stack",
    "FeedForward",
    "FeedForwardConfig",
    "SwiGLUFeedForward",
    "SwiGLUFeedForwardConfig",
)
