from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor._validation import ConfigurationVisit
from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._composition.recurrent.validation.reasoning import (
    ReasoningValidator,
)
from emperor.layers._composition.recurrent.variants.latent_tree.config import (
    LatentTreeRecurrentConfig,
)
from emperor.layers._composition.residual.config import AttentionResidualConfig

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


class LatentTreeValidator(ReasoningValidator):
    CONFIG = LatentTreeRecurrentConfig
    PROJECTION_VALIDATOR = RecurrentProjectionValidator
    OPTIONAL_FIELDS = {
        *ReasoningValidator.OPTIONAL_FIELDS,
        "action_config",
        "reward_config",
        "value_config",
        "readout_config",
    }

    @classmethod
    def _validate_reasoning(cls, cfg: RecurrentLayerConfig) -> None:
        config = cast(LatentTreeRecurrentConfig, cfg)
        width = cast(int, config.output_dim)
        for key in (
            "tree_depth",
            "action_count",
            "max_tree_nodes",
            "max_tree_elements",
        ):
            cls.ITERATION_VALIDATOR.validate_positive_integer(key, getattr(config, key))
        actions = cast(int, config.action_count)
        if actions < 2:
            raise ValueError("action_count must be at least two for a branching plan.")
        for key in ("discount", "backup_mix"):
            value = getattr(config, key)
            cls.validate_finite(key, value)
            if not 0 <= value <= 1:
                raise ValueError(f"{key} must be in [0,1].")
        for key in ("normalize_latents_flag", "residual_transition_flag"):
            if type(getattr(config, key)) is not bool:
                raise TypeError(f"{key} must be boolean.")
        nodes = config.bounded_node_count()
        if nodes > cast(int, config.max_tree_nodes):
            raise ValueError(
                "The complete tree including its root exceeds max_tree_nodes."
            )
        if max(nodes * width, actions * width * width) > cast(
            int, config.max_tree_elements
        ):
            raise ValueError(
                "Even a single site or its action projection exceeds max_tree_elements."
            )
        for template, source, target in (
            (config.action_config, width, actions * width),
            (config.reward_config, width, actions),
            (config.value_config, width, 1),
            (config.readout_config, actions, width),
        ):
            if template is not None:
                cls.PROJECTION_VALIDATOR.validate_template(template, source, target)
        if isinstance(config.residual_config, AttentionResidualConfig):
            raise ValueError(
                "The parent and its siblings cannot share residual history."
            )
        for visit in ConfigurationVisit.walk(config, "latent_tree"):
            cls.validate_branch(visit)

    @staticmethod
    def validate_branch(visit: ConfigurationVisit) -> None:
        child = visit.config
        if getattr(child, "causal_attention_mask_flag", False) or hasattr(
            child, "cross_attention_config"
        ):
            raise ValueError("Latent tree planning requires full-context inputs.")
        for key in (
            "memory_config",
            "sequence_expansion_config",
            "grouping_config",
            "test_time_training_learning_rate",
        ):
            if getattr(child, key, None) is not None:
                raise ValueError(
                    f"Disable {visit.path}.{key} to preserve independent planning branches."
                )
        if getattr(child, "capacity_factor", None):
            raise ValueError(
                f"{visit.path}.capacity_factor can couple examples during planning."
            )

    @staticmethod
    def validate_frontier(
        hidden: Tensor, nodes: int, maximum: int, causal: bool
    ) -> None:
        if causal:
            raise ValueError("Latent tree planning does not support a causal mask.")
        if (
            hidden.ndim not in (2, 3)
            or not hidden.is_floating_point()
            or not hidden.numel()
        ):
            raise ValueError(
                "Use a nonempty floating vector or sequence per example for tree planning."
            )
        if hidden.numel() * nodes > maximum:
            raise ValueError("The batched latent tree exceeds max_tree_elements.")
