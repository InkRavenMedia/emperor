from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class FlowReasoningRecurrentConfig(RecurrentLayerConfig):
    solution_classes: int | None = optional_field(
        "Number of possible answers per position. Required unless bound by a package."
    )
    belief_updates_per_interval: int | None = optional_field(
        "Shared block calls at each left endpoint."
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
    max_denoiser_calls: int | None = optional_field(
        "Limit on outer intervals times belief updates, before any package readout."
    )
    max_solution_elements: int | None = optional_field(
        "Maximum elements in one class field or one dense vocabulary projection."
    )

    DEFAULTS = RecurrentDefaults(
        belief_updates_per_interval=2,
        max_denoiser_calls=4096,
        max_solution_elements=67_108_864,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.flow_reasoning.core import (
            FlowReasoningRecurrent,
        )

        return FlowReasoningRecurrent
