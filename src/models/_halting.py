from dataclasses import replace

from emperor.halting import (
    AdaptiveComputationTimeConfig,
    HaltingConfig,
    HaltingHiddenStateModeOptions,
)
from emperor.layers import LayerStackConfig


def build_weighted_halting(
    option: type[HaltingConfig],
    *,
    threshold: float | None,
    min_steps: int,
    ponder_cost_weight: float,
    dropout_probability: float,
    hidden_state_mode: HaltingHiddenStateModeOptions,
    halting_gate_config: LayerStackConfig,
    input_dim: int | None = None,
) -> HaltingConfig:
    if option is AdaptiveComputationTimeConfig:
        if threshold is None:
            raise ValueError(
                "Adaptive computation time requires an explicit halting threshold."
            )
        if dropout_probability:
            raise ValueError("Configure ACT dropout on the gate stack.")
        if ponder_cost_weight not in (0.0, 1.0):
            raise ValueError("ACT does not support a ponder penalty.")
        ponder_cost_weight = 0.0
        halting_gate_config = replace(halting_gate_config, output_dim=1)
    return option(
        input_dim=input_dim,
        threshold=threshold,
        min_steps=min_steps,
        ponder_cost_weight=ponder_cost_weight,
        dropout_probability=dropout_probability,
        hidden_state_mode=hidden_state_mode,
        halting_gate_config=halting_gate_config,
    )
