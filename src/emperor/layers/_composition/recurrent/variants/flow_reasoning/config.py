from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class FlowReasoningRecurrentConfig(RecurrentLayerConfig):
    """Categorical answer flow with several self-conditioned beliefs per interval."""

    solution_classes: int | None = optional_field(
        "Number of possible answers per position. Required unless bound by a package."
    )
    belief_updates_per_interval: int = field(
        default=2, metadata={"help": "Shared block calls at each left endpoint."}
    )
    use_package_decoder_flag: bool | None = optional_field(
        "Read every candidate with the caller's bound decoder. Omit for a standalone head or package default."
    )
    field_projection_config: ConfigBase | None = optional_field(
        "Pointwise template projecting the continuous answer field to model width."
    )
    belief_projection_config: ConfigBase | None = optional_field(
        "Independent pointwise template projecting the previous clean probabilities."
    )
    time_projection_config: ConfigBase | None = optional_field(
        "Pointwise template projecting a scalar physical time to model width."
    )
    solution_head_config: ConfigBase | None = optional_field(
        "Pointwise template for class logits. Defaults to a linear head unless the package supplies one."
    )
    max_denoiser_calls: int = field(
        default=4096,
        metadata={
            "help": "Limit on outer intervals times belief updates, before any package readout."
        },
    )
    max_solution_elements: int = field(
        default=67_108_864,
        metadata={
            "help": "Maximum elements in one class field or one dense vocabulary projection."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.flow_reasoning.core import (
            FlowReasoningRecurrent,
        )

        return FlowReasoningRecurrent
