"""Bound supervision predictors before allocating an inspected model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from model_runtime.inspection._config_tree import ConfigTree
from model_runtime.inspection.errors import InspectionError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from emperor.config import ConfigBase, ModelConfig
    from emperor.supervision import SupervisionConfig
    from model_runtime.packages import InspectionConstructionLimits


@dataclass(frozen=True)
class SupervisionEstimate:
    limits: InspectionConstructionLimits

    def validate_sizes(self, config: ConfigBase) -> None:
        for name, value in ConfigTree.sizes(config):
            limit = self.limits.maximum_for(name)
            if limit is not None and value > limit:
                raise InspectionError(
                    f"Supervision field '{name}' exceeds the Inspection maximum of {limit}."
                )

    def total(self, config: ModelConfig) -> int:
        # A predictor belongs to a configured objective. Repeated matches of its
        # path and recurrent steps reuse the same weights.
        total = 0
        for objective in self._objectives(config):
            self.validate_sizes(objective)
            width = objective.input_dim or config.hidden_dim or 1
            classes = objective.num_classes or config.output_dim or 1
            total += self._head(objective, width, classes)
        return total

    @staticmethod
    def _objectives(config: ModelConfig) -> Iterator[SupervisionConfig]:
        from emperor.supervision import SupervisionConfig

        # Include task, package and nested owner settings. Shared components
        # must not be charged again when reached through multiple parents.
        for name, value in ConfigTree.entries(config, seen=set()):
            if value is not None and name.endswith("supervision_configs"):
                yield from SupervisionConfig.resolve_many(value)

    @staticmethod
    def _head(objective: SupervisionConfig, width: int, classes: int) -> int:
        from emperor.supervision import (
            LossConfig,
            PredictorOptions,
            SupervisionLossOptions,
            SupervisionOptions,
        )

        if objective.option is SupervisionOptions.AUXILIARY_TASK_DISCOVERY:
            return (width + 1) * classes
        if objective.option is SupervisionOptions.IMPROVEMENT_PREDICTION:
            return width + 1
        if objective.option is SupervisionOptions.DIFFICULTY_PREDICTION:
            assert isinstance(objective.loss, LossConfig)
            ranking = objective.loss.options[0] in (
                SupervisionLossOptions.MARGIN_RANKING,
                SupervisionLossOptions.BINARY_CROSS_ENTROPY,
            )
            return width + int(not ranking)
        predictor = objective.predictor_config
        if predictor is None or predictor.option is PredictorOptions.DIRECT:
            return 0
        if predictor.option is PredictorOptions.MLP or predictor.hidden_dim is not None:
            hidden = predictor.hidden_dim or width
            return (width + 1) * hidden + (hidden + 1) * width
        return (width + 1) * width
