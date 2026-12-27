from __future__ import annotations

import math
from typing import TYPE_CHECKING

from emperor.neuron._exit import ExitConfig, WeightedReadinessVoteConfig
from emperor.neuron._feedback.config import NeuronFeedbackConfig
from emperor.neuron._options import NeuronSequenceRoutingOptions, NeuronUpdateOptions
from emperor.neuron._update.config import VisitOptimizerConfig

if TYPE_CHECKING:
    from emperor.neuron._config import LocalSequenceLearningConfig, NucleusConfig


class LocalSequenceLearningValidator:
    @classmethod
    def validate(
        cls, config: LocalSequenceLearningConfig, width: int, max_steps: int
    ) -> None:
        cls.validate_components(
            config.feedback, config.exit, config.update_option, config.optimizer_config
        )
        config.exit.validate(max_steps, width=width)
        config.feedback.validate(width)
        if (
            isinstance(config.exit, WeightedReadinessVoteConfig)
            and config.feedback.reconstruction is None
        ):
            raise ValueError("Local readiness voting requires reconstruction feedback.")

    @staticmethod
    def validate_components(
        feedback: object, policy: object, update: object, optimizer: object
    ) -> None:
        if not isinstance(feedback, NeuronFeedbackConfig):
            raise TypeError("feedback must be a NeuronFeedbackConfig.")
        if not isinstance(policy, ExitConfig):
            raise TypeError("exit must be a concrete ExitConfig.")
        if not isinstance(update, NeuronUpdateOptions):
            raise TypeError("update_option requires a NeuronUpdateOptions value.")
        if optimizer is not None:
            if update is not NeuronUpdateOptions.PER_VISIT:
                raise ValueError("optimizer_config requires PER_VISIT.")
            if not isinstance(optimizer, VisitOptimizerConfig):
                raise TypeError("optimizer_config requires a VisitOptimizerConfig.")
            optimizer.validate()


class NeuronClusterConfigValidator:
    @staticmethod
    def validate_learning_identity_config(
        learning: LocalSequenceLearningConfig | None,
    ) -> None:
        if learning is None:
            raise ValueError("A local learning identity requires learning_config.")

    @staticmethod
    def validate_sequential_routing(mode: NeuronSequenceRoutingOptions | None) -> None:
        if mode is not NeuronSequenceRoutingOptions.SEQUENTIAL:
            raise ValueError(
                "A hierarchical decoder cluster requires sequential routing"
            )

    @staticmethod
    def validate_backbone_model(nucleus: NucleusConfig | None) -> None:
        if nucleus is None or nucleus.model_config is None:
            raise ValueError("A sequential backbone requires a nucleus model_config")

    @staticmethod
    def validate_routing_balance_loss_weight(
        weight: object,
        mode: NeuronSequenceRoutingOptions | None,
        *,
        has_routing_tree: bool = False,
    ) -> None:
        if weight is None:
            return
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise TypeError("routing_balance_loss_weight must be a number.")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "routing_balance_loss_weight must be finite and non-negative."
            )
        if weight > 0 and mode is NeuronSequenceRoutingOptions.SEQUENTIAL:
            raise ValueError(
                "Positive routing_balance_loss_weight requires learned routing."
            )
        if weight > 0 and has_routing_tree:
            raise ValueError(
                "Positive routing_balance_loss_weight requires a flat terminal router. "
                "Set routing_tree_config to None or routing_balance_loss_weight to zero."
            )
