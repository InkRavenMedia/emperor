from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class DampedFixedPointSolverConfig(ConfigBase):
    """Policy for the bounded unrolled solver, separate from the learned map."""

    tolerance: float = field(
        default=1e-4,
        metadata={
            "help": "Strict residual threshold. Zero forces the full budget unless damping is exhausted."
        },
    )
    epsilon: float = field(
        default=1e-8,
        metadata={"help": "Positive denominator offset for the relative residual."},
    )
    damping: float = field(
        default=1.0,
        metadata={"help": "Initial fraction of the raw proposal used for an update."},
    )
    patience: int = field(
        default=5, metadata={"help": "Consecutive non-improvements before decay."}
    )
    training_decay: float = field(
        default=0.9, metadata={"help": "Next-step damping multiplier during training."}
    )
    evaluation_decay: float = field(
        default=0.99,
        metadata={"help": "Next-step damping multiplier during evaluation."},
    )
    minimum_damping: float = field(
        default=1e-3,
        metadata={
            "help": "Report exhaustion when the next damping reaches this floor."
        },
    )
    tokenwise_residual_flag: bool = field(
        default=True,
        metadata={
            "help": "Maximize tokenwise relative residuals. Disable for a ratio of whole-example maxima."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.fixed_point.solver import (
            DampedFixedPointSolver,
        )

        return DampedFixedPointSolver


@dataclass
class FixedPointRecurrentConfig(RecurrentLayerConfig):
    """Bounded solve of z = pipeline(block(z)) + x with explicit unrolled derivatives."""

    solver_config: DampedFixedPointSolverConfig | None = optional_field(
        "Damping and residual policy. Omit for DampedFixedPointSolverConfig defaults."
    )
    initialization_standard_deviation: float = field(
        default=0.0,
        metadata={
            "help": "Scale of a fixed, shared initial guess. Zero starts at the origin."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.fixed_point.core import (
            FixedPointRecurrent,
        )

        return FixedPointRecurrent
