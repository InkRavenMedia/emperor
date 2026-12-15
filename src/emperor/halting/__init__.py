"""Public Interface for adaptive-computation halting."""

from emperor.halting._base import HaltingBase, HaltingStateBase
from emperor.halting._config import (
    AdaptiveComputationTimeConfig,
    HaltingConfig,
    HaltingHiddenStateModeOptions,
    SoftHaltingConfig,
    StickBreakingConfig,
)
from emperor.halting._interface import HaltingInterface
from emperor.halting._monitoring.callback import HaltingMonitorCallback
from emperor.halting._monitoring.tracking import (
    HaltingUsageTracker,
    HaltingUsageTrackerManager,
)
from emperor.halting._variants.adaptive_computation_time import (
    AdaptiveComputationTime,
    AdaptiveComputationTimeState,
)
from emperor.halting._variants.soft import SoftHalting, SoftHaltingState
from emperor.halting._variants.stick_breaking import (
    StickBreaking,
    StickBreakingState,
)

__all__ = (
    "HaltingConfig",
    "SoftHaltingConfig",
    "StickBreakingConfig",
    "HaltingHiddenStateModeOptions",
    "HaltingInterface",
    "HaltingBase",
    "HaltingStateBase",
    "SoftHalting",
    "SoftHaltingState",
    "StickBreaking",
    "StickBreakingState",
    "HaltingMonitorCallback",
    "HaltingUsageTracker",
    "HaltingUsageTrackerManager",
    "AdaptiveComputationTimeConfig",
    "AdaptiveComputationTime",
    "AdaptiveComputationTimeState",
)
