from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class GlobalWorkspaceRecurrentConfig(RecurrentLayerConfig):
    workspace_slots: int | None = optional_field(
        "Positive number of shared, feature-width slots per example."
    )
    max_workspace_elements: int | None = optional_field(
        "Bound one slot bank and one attention score tensor before allocation."
    )
    top_k: int | None = optional_field(
        "Keep each slot's top k writers after softmax without "
        "renormalizing. Omit for soft competition among all valid specialists."
    )
    gated_workspace_flag: bool | None = optional_field(
        "Use separate input and forget gates for slot persistence."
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

    DEFAULTS = RecurrentDefaults(
        workspace_slots=4,
        max_workspace_elements=16_777_216,
        gated_workspace_flag=True,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.global_workspace.core import (
            GlobalWorkspaceRecurrent,
        )

        return GlobalWorkspaceRecurrent
