from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.config import BaseOptions, ConfigBase, optional_field

if TYPE_CHECKING:
    from emperor.halting._interface import HaltingInterface
    from emperor.halting._variants.adaptive_computation_time import (
        AdaptiveComputationTime,
    )
    from emperor.layers import LayerStackConfig


class HaltingHiddenStateModeOptions(BaseOptions):
    RAW = 0
    ACCUMULATED = 1


@dataclass
class HaltingConfig(ConfigBase):
    input_dim: int | None = optional_field(
        "Hidden dimension used to build the halting gate network"
    )
    threshold: float | None = optional_field(
        "Halting probability threshold; tokens at or above this stop computing. "
        "Set this to 0.999 so tokens halt only after most of their probability "
        "mass has been assigned. Smaller values stop earlier, but can produce "
        "less stable accumulated representations."
    )
    dropout_probability: float | None = optional_field(
        "Dedicated dropout probability applied immediately before the final "
        "soft-halting gate projection. None or 0.0 disables it. This option is "
        "not used by StickBreaking, whose configured gate stack controls its "
        "own dropout."
    )
    hidden_state_mode: HaltingHiddenStateModeOptions | None = optional_field(
        "Controls whether each step returns the raw hidden state or the "
        "current accumulated weighted representation"
    )
    halting_gate_config: "LayerStackConfig | None" = optional_field(
        "Config used to build the model module within the layer"
    )
    ponder_cost_weight: float | None = optional_field(
        "Non-negative weight applied to the ponder-loss contribution. Zero "
        "disables the loss contribution without disabling adaptive halting."
    )
    min_steps: int | None = optional_field(
        "Minimum number of completed owner steps before adaptive halting becomes "
        "eligible."
    )


@dataclass
class StickBreakingConfig(HaltingConfig):
    def _registry_owner(self) -> "type[HaltingInterface]":
        from emperor.halting._variants.stick_breaking import StickBreaking

        return StickBreaking


@dataclass
class SoftHaltingConfig(HaltingConfig):
    def _registry_owner(self) -> "type[HaltingInterface]":
        from emperor.halting._variants.soft import SoftHalting

        return SoftHalting


@dataclass
class AdaptiveComputationTimeConfig(HaltingConfig):
    def _registry_owner(self) -> "type[AdaptiveComputationTime]":
        from emperor.halting._variants.adaptive_computation_time import (
            AdaptiveComputationTime,
        )

        return AdaptiveComputationTime
