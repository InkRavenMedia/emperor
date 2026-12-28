from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class EvolvingGraphRecurrentConfig(RecurrentLayerConfig):
    edge_slots: int | None = optional_field(
        "Number of outgoing edge slots at each node."
    )
    edge_dim: int | None = optional_field(
        "Number of features per edge and per referral query."
    )
    max_nodes: int | None = optional_field(
        "Maximum nodes per example, including padding."
    )
    max_referral_elements: int | None = optional_field(
        "Maximum elements in any dense referral tensor or graph projection matrix."
    )
    address_epsilon: float | None = optional_field(
        "Positive floor below one for logs of legal address probabilities."
    )
    referral_config: ConfigBase | None = optional_field(
        "Independent pointwise projections for referral keys, queries, values and temperatures."
    )
    message_config: ConfigBase | None = optional_field(
        "Independent pointwise projections for edge-augmented node attention."
    )
    edge_model_config: ConfigBase | None = optional_field(
        "Pointwise model for the edge feed-forward residual. Omit for a SiLU MLP."
    )

    DEFAULTS = RecurrentDefaults(
        edge_slots=3,
        edge_dim=8,
        max_nodes=128,
        max_referral_elements=4_194_304,
        address_epsilon=1e-8,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.evolving_graph.core import (
            EvolvingGraphRecurrent,
        )

        return EvolvingGraphRecurrent
