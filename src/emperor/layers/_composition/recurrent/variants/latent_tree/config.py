from dataclasses import dataclass
from typing import cast

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class LatentTreeRecurrentConfig(RecurrentLayerConfig):
    action_count: int | None = optional_field(
        "Number of action-conditioned successors per parent."
    )
    tree_depth: int | None = optional_field(
        "Lookahead depth measured in edges from the root."
    )
    discount: float | None = optional_field(
        "Discount applied once on each parent to child edge."
    )
    backup_mix: float | None = optional_field(
        "Weight of the softmax-weighted child backup versus the node's own value."
    )
    normalize_latents_flag: bool | None = optional_field(
        "L2-normalize root and successor representations before scoring."
    )
    residual_transition_flag: bool | None = optional_field(
        "Add the parent representation to each action-dependent transition."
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
    max_tree_nodes: int | None = optional_field(
        "Maximum nodes per tree including root, all parents and all leaves."
    )
    max_tree_elements: int | None = optional_field(
        "Bound the batched node representations and action projection weight size."
    )

    DEFAULTS = RecurrentDefaults(
        action_count=2,
        tree_depth=2,
        discount=0.99,
        backup_mix=0.8,
        normalize_latents_flag=True,
        residual_transition_flag=True,
        max_tree_nodes=127,
        max_tree_elements=16_777_216,
    )

    def bounded_node_count(self) -> int:
        config = self.with_defaults()
        limit = cast(int, config.max_tree_nodes)
        actions = cast(int, config.action_count)
        nodes = level = 1
        for _ in range(cast(int, config.tree_depth)):
            if level > (limit - nodes) // actions:
                return limit + 1
            level *= actions
            nodes += level
        return nodes

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.latent_tree.core import (
            LatentTreeRecurrent,
        )

        return LatentTreeRecurrent
