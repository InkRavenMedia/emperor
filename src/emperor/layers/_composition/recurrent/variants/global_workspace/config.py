from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class GlobalWorkspaceRecurrentConfig(RecurrentLayerConfig):
    """Coordinate private specialists through a bounded, shared slot bank."""

    workspace_slots: int = field(
        default=4,
        metadata={
            "help": "Positive number of shared, feature-width slots per example."
        },
    )
    max_workspace_elements: int = field(
        default=16_777_216,
        metadata={
            "help": "Bound one slot bank and one attention score tensor before allocation."
        },
    )
    top_k: int | None = optional_field(
        "Keep each slot's top k writers after softmax without "
        "renormalizing. Omit for soft competition among all valid specialists."
    )
    gated_workspace_flag: bool = field(
        default=True,
        metadata={"help": "Use separate input and forget gates for slot persistence."},
    )
    write_config: ConfigBase | None = optional_field(
        "Pointwise template for independent slot queries and specialist keys "
        "and values. Omit for linear projections."
    )
    read_config: ConfigBase | None = optional_field(
        "Pointwise template for independent specialist queries and slot keys "
        "and values. Omit for linear projections."
    )
    gate_projection_config: ConfigBase | None = optional_field(
        "Pointwise template for independent specialist, input gate and forget "
        "gate projections. Requires gated_workspace_flag. Omit for linear projections."
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.global_workspace.core import (
            GlobalWorkspaceRecurrent,
        )

        return GlobalWorkspaceRecurrent
