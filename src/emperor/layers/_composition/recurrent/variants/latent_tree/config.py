from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class LatentTreeRecurrentConfig(RecurrentLayerConfig):
    """Expand a complete action tree and back up rewards and values per site."""

    action_count: int = field(
        default=2,
        metadata={"help": "Number of action-conditioned successors per parent."},
    )
    tree_depth: int = field(
        default=2, metadata={"help": "Lookahead depth measured in edges from the root."}
    )
    discount: float = field(
        default=0.99,
        metadata={"help": "Discount applied once on each parent to child edge."},
    )
    backup_mix: float = field(
        default=0.8,
        metadata={
            "help": "Weight of the softmax-weighted child backup versus the node's own value."
        },
    )
    normalize_latents_flag: bool = field(
        default=True,
        metadata={
            "help": "L2-normalize root and successor representations before scoring."
        },
    )
    residual_transition_flag: bool = field(
        default=True,
        metadata={
            "help": "Add the parent representation to each action-dependent transition."
        },
    )
    action_config: ConfigBase | None = optional_field(
        "Shared projection from D features to one update of width D per action."
    )
    reward_config: ConfigBase | None = optional_field(
        "Immediate reward vector predicted at each parent."
    )
    value_config: ConfigBase | None = optional_field(
        "Scalar value predicted at each nonroot node."
    )
    readout_config: ConfigBase | None = optional_field(
        "Root action-value projection to add to the weighted successor."
    )
    max_tree_nodes: int = field(
        default=127,
        metadata={
            "help": "Maximum nodes per tree including root, all parents and all leaves."
        },
    )
    max_tree_elements: int = field(
        default=16_777_216,
        metadata={
            "help": "Bound the batched node representations and action projection weight size."
        },
    )

    def bounded_node_count(self) -> int:
        """Count a complete tree, saturating at one past the configured limit."""
        nodes = level = 1
        for _ in range(self.tree_depth):
            if level > (self.max_tree_nodes - nodes) // self.action_count:
                return self.max_tree_nodes + 1
            level *= self.action_count
            nodes += level
        return nodes

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.latent_tree.core import (
            LatentTreeRecurrent,
        )

        return LatentTreeRecurrent
