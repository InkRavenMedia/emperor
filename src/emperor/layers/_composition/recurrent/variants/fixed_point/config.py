from dataclasses import dataclass
from typing import Self

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class DampedFixedPointSolverConfig(ConfigBase):
    tolerance: float | None = optional_field(
        "Strict residual threshold. Zero forces the full budget unless damping is exhausted."
    )
    epsilon: float | None = optional_field(
        "Positive denominator offset for the relative residual."
    )
    damping: float | None = optional_field(
        "Initial fraction of the raw proposal used for an update."
    )
    patience: int | None = optional_field("Consecutive non-improvements before decay.")
    training_decay: float | None = optional_field(
        "Next-step damping multiplier during training."
    )
    evaluation_decay: float | None = optional_field(
        "Next-step damping multiplier during evaluation."
    )
    minimum_damping: float | None = optional_field(
        "Report exhaustion when the next damping reaches this floor."
    )
    tokenwise_residual_flag: bool | None = optional_field(
        "Maximize tokenwise relative residuals. Disable for a ratio of whole-example maxima."
    )

    DEFAULTS = RecurrentDefaults(
        tolerance=1e-4,
        epsilon=1e-8,
        damping=1.0,
        patience=5,
        training_decay=0.9,
        evaluation_decay=0.99,
        minimum_damping=1e-3,
        tokenwise_residual_flag=True,
    )

    def with_recurrent_defaults(self) -> Self:
        return self.DEFAULTS.resolve(self)

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.fixed_point.solver import (
            DampedFixedPointSolver,
        )

        return DampedFixedPointSolver


@dataclass
class FixedPointRecurrentConfig(RecurrentLayerConfig):
    solver_config: DampedFixedPointSolverConfig | None = optional_field(
        "Damping and residual policy. Omit for DampedFixedPointSolverConfig defaults."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Scale of a fixed, shared initial guess. Zero starts at the origin."
    )

    DEFAULTS = RecurrentDefaults(
        initialization_standard_deviation=0.0,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.fixed_point.core import (
            FixedPointRecurrent,
        )

        return FixedPointRecurrent
