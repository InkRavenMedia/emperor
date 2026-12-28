from __future__ import annotations

from dataclasses import dataclass

from emperor.layers import MaskedSequenceLayerState


@dataclass
class AttentionLayerState(MaskedSequenceLayerState):
    """Sequence inputs for attention modules."""
