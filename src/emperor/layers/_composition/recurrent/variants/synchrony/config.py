from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class SynchronyRecurrentConfig(RecurrentLayerConfig):
    """Continuous Thought Machine with a shared synapse and private neuron histories."""

    history_length: int = field(
        default=4,
        metadata={
            "help": "Number of recent preactivations consumed independently by each neuron."
        },
    )
    neuron_hidden_dim: int | None = optional_field(
        "Private hidden width for two GLU stages. Omit for a single gated linear unit."
    )
    action_neurons: int | None = optional_field(
        "Number of trailing neurons paired for observation. Defaults to up to four."
    )
    output_neurons: int | None = optional_field(
        "Number of leading neurons paired for answers. Defaults to up to four."
    )
    query_config: ConfigBase | None = optional_field(
        "Project action synchrony to a feature-width observation query."
    )
    observation_config: ConfigBase | None = optional_field(
        "Template for independently built keys and values of the fixed input bank."
    )
    synapse_input_config: ConfigBase | None = optional_field(
        "Project the concatenated observation and previous activation into the shared processor."
    )
    readout_config: ConfigBase | None = optional_field(
        "Project answer synchrony to the original feature width."
    )
    max_synchrony_elements: int = field(
        default=16_777_216,
        metadata={
            "help": "Maximum elements per trace, pair, attention score or private model tensor."
        },
    )

    def selected_neurons(self, action: bool) -> int:
        explicit = self.action_neurons if action else self.output_neurons
        width = self.output_dim
        if explicit is not None:
            return explicit
        return min(4, max(1, (width or 1) // 2))

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.synchrony.core import (
            SynchronyRecurrent,
        )

        return SynchronyRecurrent
