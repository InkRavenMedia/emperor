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
from emperor.halting._stopping.calibration import (
    SpikeCalibration,
    SpikeCPConfig,
    SpikeRun,
)
from emperor.halting._stopping.convergence import (
    AccelerationConfig,
    AccelerationState,
    ContinuousStabilityConfig,
)
from emperor.halting._stopping.position import (
    JustOnTimeConfig,
    PixelEntropyConfig,
    TokenCommitment,
    TokenConvergenceConfig,
    TokenConvergenceState,
)
from emperor.halting._stopping.prediction import (
    AnswerConvergenceConfig,
    CATEConfig,
    ConfidenceStabilityConfig,
    DynamicConfidenceConfig,
    PredictionConfig,
    RavenConfig,
)
from emperor.halting._stopping.reference import ExitIdentity, ReferenceRun
from emperor.halting._stopping.retrieval import (
    RetrievalExitConfig,
    RetrievalIndex,
    RetrievalRun,
)
from emperor.halting._stopping.session import StoppingSession, TaskReadout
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
    "ConfidenceStabilityConfig",
    "PredictionConfig",
    "TaskReadout",
    "StoppingSession",
    "AccelerationConfig",
    "AccelerationState",
    "AdaptiveComputationTimeConfig",
    "AdaptiveComputationTime",
    "AdaptiveComputationTimeState",
    "PixelEntropyConfig",
    "RavenConfig",
    "TokenConvergenceConfig",
    "TokenConvergenceState",
    "CATEConfig",
    "DynamicConfidenceConfig",
    "ExitIdentity",
    "ReferenceRun",
    "SpikeCPConfig",
    "SpikeCalibration",
    "SpikeRun",
    "RetrievalExitConfig",
    "RetrievalIndex",
    "RetrievalRun",
    "AnswerConvergenceConfig",
    "ContinuousStabilityConfig",
    "JustOnTimeConfig",
    "TokenCommitment",
)
