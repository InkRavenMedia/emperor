from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class EvolvingGraphRecurrentConfig(RecurrentLayerConfig):
    """Tied Graph Machine stages with explicit edge features and soft addresses."""

    edge_slots: int = field(
        default=3, metadata={"help": "Number of outgoing edge slots at each node."}
    )
    edge_dim: int = field(
        default=8,
        metadata={"help": "Number of features per edge and per referral query."},
    )
    max_nodes: int = field(
        default=128, metadata={"help": "Maximum nodes per example, including padding."}
    )
    max_referral_elements: int = field(
        default=4_194_304,
        metadata={
            "help": "Maximum elements in any dense referral tensor or graph projection matrix."
        },
    )
    address_epsilon: float = field(
        default=1e-8,
        metadata={
            "help": "Positive floor below one for logs of legal address probabilities."
        },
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

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.evolving_graph.core import (
            EvolvingGraphRecurrent,
        )

        return EvolvingGraphRecurrent
