import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_EXPORTS = (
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

EXPECTED_OWNERS = {
    "HaltingConfig": "emperor.halting._config",
    "SoftHaltingConfig": "emperor.halting._config",
    "StickBreakingConfig": "emperor.halting._config",
    "HaltingHiddenStateModeOptions": "emperor.halting._config",
    "HaltingInterface": "emperor.halting._interface",
    "HaltingBase": "emperor.halting._base",
    "HaltingStateBase": "emperor.halting._base",
    "SoftHalting": "emperor.halting._variants.soft",
    "SoftHaltingState": "emperor.halting._variants.soft",
    "StickBreaking": "emperor.halting._variants.stick_breaking",
    "StickBreakingState": "emperor.halting._variants.stick_breaking",
    "HaltingMonitorCallback": "emperor.halting._monitoring.callback",
    "HaltingUsageTracker": "emperor.halting._monitoring.tracking",
    "HaltingUsageTrackerManager": "emperor.halting._monitoring.tracking",
    "ConfidenceStabilityConfig": "emperor.halting._stopping.prediction",
    "PredictionConfig": "emperor.halting._stopping.prediction",
    "TaskReadout": "emperor.halting._stopping.session",
    "StoppingSession": "emperor.halting._stopping.session",
    "AccelerationConfig": "emperor.halting._stopping.convergence",
    "AccelerationState": "emperor.halting._stopping.convergence",
    "AdaptiveComputationTimeConfig": "emperor.halting._config",
    "AdaptiveComputationTime": "emperor.halting._variants.adaptive_computation_time",
    "AdaptiveComputationTimeState": "emperor.halting._variants.adaptive_computation_time",
    "PixelEntropyConfig": "emperor.halting._stopping.position",
    "RavenConfig": "emperor.halting._stopping.prediction",
    "TokenConvergenceConfig": "emperor.halting._stopping.position",
    "TokenConvergenceState": "emperor.halting._stopping.position",
    "CATEConfig": "emperor.halting._stopping.prediction",
    "DynamicConfidenceConfig": "emperor.halting._stopping.prediction",
    "ExitIdentity": "emperor.halting._stopping.reference",
    "ReferenceRun": "emperor.halting._stopping.reference",
    "SpikeCPConfig": "emperor.halting._stopping.calibration",
    "SpikeCalibration": "emperor.halting._stopping.calibration",
    "SpikeRun": "emperor.halting._stopping.calibration",
    "RetrievalExitConfig": "emperor.halting._stopping.retrieval",
    "RetrievalIndex": "emperor.halting._stopping.retrieval",
    "RetrievalRun": "emperor.halting._stopping.retrieval",
    "AnswerConvergenceConfig": "emperor.halting._stopping.prediction",
    "ContinuousStabilityConfig": "emperor.halting._stopping.convergence",
    "JustOnTimeConfig": "emperor.halting._stopping.position",
    "TokenCommitment": "emperor.halting._stopping.position",
}


class TestHaltingPublicInterface(unittest.TestCase):
    def test_unknown_attribute_raises_exact_module_error(self):
        import emperor.halting as halting

        with self.assertRaisesRegex(
            AttributeError,
            r"^module 'emperor\.halting' has no attribute 'unknown_halting'$",
        ):
            _ = halting.unknown_halting  # type: ignore[attr-defined]

    def test_exact_exports_resolve_eagerly_from_their_owning_modules(self):
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import json
import sys

import emperor.halting as halting

private_modules = (
    "emperor.halting._config",
    "emperor.halting._interface",
    "emperor.halting._base",
    "emperor.halting._stopping",
    "emperor.halting._stopping.calibration",
    "emperor.halting._stopping.convergence",
    "emperor.halting._stopping.position",
    "emperor.halting._stopping.prediction",
    "emperor.halting._stopping.reference",
    "emperor.halting._stopping.retrieval",
    "emperor.halting._stopping.session",
    "emperor.halting._variants.adaptive_computation_time",
    "emperor.halting._variants",
    "emperor.halting._variants.soft",
    "emperor.halting._variants.stick_breaking",
    "emperor.halting._monitoring",
    "emperor.halting._monitoring.callback",
    "emperor.halting._monitoring.diagnostics",
    "emperor.halting._monitoring.tracking",
)
before = {name: name in sys.modules for name in private_modules}
runtime_before = {
    "lightning": "lightning" in sys.modules,
    "torch": "torch" in sys.modules,
}
owners = {name: getattr(halting, name).__module__ for name in halting.__all__}

print(json.dumps({
    "after": {name: name in sys.modules for name in private_modules},
    "all": halting.__all__,
    "before": before,
    "owners": owners,
    "removed_exports": {
        name: hasattr(halting, name)
        for name in ("HaltingOptions", "StickBreakingValidator")
    },
    "runtime_before": runtime_before,
}))
""",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            env={
                **os.environ,
                "MPLCONFIGDIR": str(
                    Path(tempfile.gettempdir()) / "matplotlib-halting-interface"
                ),
            },
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)

        self.assertEqual(tuple(result["all"]), EXPECTED_EXPORTS)
        self.assertEqual(result["owners"], EXPECTED_OWNERS)
        expected_loaded = dict.fromkeys(result["before"], True)
        self.assertEqual(result["before"], expected_loaded)
        self.assertEqual(result["after"], expected_loaded)
        self.assertEqual(
            result["runtime_before"],
            {"lightning": True, "torch": True},
        )
        self.assertEqual(
            result["removed_exports"],
            {"HaltingOptions": False, "StickBreakingValidator": False},
        )


if __name__ == "__main__":
    unittest.main()
