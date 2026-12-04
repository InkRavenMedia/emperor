from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from emperor.augmentations.adaptive_parameters import (
    LowRankDynamicWeightConfig,
)
from emperor.layers import LayerControllerMonitorCallback
from model_runtime.runs import (
    CheckpointContinuation,
    InvalidCheckpointContinuation,
    PlanningBudget,
    RunRequest,
    plan_runs,
)
from model_runtime.runs.experiment import ExperimentBase
from models.catalog import model_package
from models.experiment_cli_parser import get_experiment_parser
from models.linears.linear.runtime_defaults import runtime_from_flat
from models.linears.linear_adaptive.presets import ExperimentPreset
from models.package_cli import _search_spec, run_model_package_cli


def _linears_linear():
    package = model_package("linears/linear")
    if package is None:
        raise AssertionError("Expected the linears/linear Model Package.")
    return package


def _linears_linear_adaptive():
    package = model_package("linears/linear_adaptive")
    if package is None:
        raise AssertionError("Expected the linears/linear_adaptive Model Package.")
    return package


class PackageCliRunsTests(unittest.TestCase):
    def test_package_cli_supplies_a_finite_planning_budget(self) -> None:
        args = SimpleNamespace(datasets=["mnist"], logdir=None)
        mode = SimpleNamespace(
            experiment_task=_linears_linear().default_experiment_task,
            preset=_linears_linear().default_preset,
            selected_presets=None,
            search_mode=None,
            search_keys=None,
            config_overrides={},
            search_overrides={},
            monitor_names=[],
        )
        parser = SimpleNamespace(parse_args=lambda _argv=None: args)
        semantic_plan = object()
        with (
            patch("models.package_cli.get_experiment_parser", return_value=parser),
            patch("models.package_cli.resolve_cli_selection", return_value=mode),
            patch(
                "models.package_cli.plan_runs",
                return_value=semantic_plan,
            ) as planner,
            patch("models.package_cli.execute_runs", return_value=()),
        ):
            run_model_package_cli("linears/linear")

        self.assertEqual(planner.call_args.kwargs["budget"], PlanningBudget())

    def test_explicit_monitor_cadence_survives_run_materialization(self) -> None:
        for requested_cadence in (37, 100):
            with self.subTest(requested_cadence=requested_cadence):
                with (
                    patch.object(
                        _linears_linear().presets,
                        "_runtime_factory",
                        wraps=runtime_from_flat,
                    ) as bind_runtime,
                    patch.object(
                        ExperimentBase,
                        "execute_training",
                        autospec=True,
                        return_value=({}, "logs/dry-run"),
                    ) as execute_training,
                ):
                    status = run_model_package_cli(
                        "linears/linear",
                        argv=[
                            "--presets",
                            "baseline",
                            "gating",
                            "--datasets",
                            "mnist",
                            "fashion-mnist",
                            "cifar10",
                            "cifar100",
                            "--monitors",
                            "layer-controller",
                            "--config",
                            "--num-epochs",
                            "1",
                            "--monitor-log-every-n-steps",
                            str(requested_cadence),
                        ],
                    )

                execution_requests = [
                    call.args[1] for call in execute_training.call_args_list
                ]
                materialized_runs = [
                    request.training_run for request in execution_requests
                ]
                callback_groups = [
                    tuple(request.callbacks) for request in execution_requests
                ]
                self.assertEqual(status, 0)
                self.assertEqual(len(materialized_runs), 8)
                self.assertEqual({run.run_total for run in materialized_runs}, {8})
                self.assertEqual(bind_runtime.call_count, 8)
                self.assertEqual(
                    len({id(callbacks[0]) for callbacks in callback_groups}),
                    8,
                )
                for call in bind_runtime.call_args_list:
                    self.assertNotIn("monitor_log_every_n_steps", call.args[0])
                for training_run, callbacks in zip(
                    materialized_runs,
                    callback_groups,
                    strict=True,
                ):
                    self.assertEqual(
                        training_run.config_overrides["monitor_log_every_n_steps"],
                        requested_cadence,
                    )
                    self.assertEqual(len(callbacks), 1)
                    self.assertIsInstance(
                        callbacks[0],
                        LayerControllerMonitorCallback,
                    )
                    self.assertEqual(
                        callbacks[0].log_every_n_steps,
                        requested_cadence,
                    )

    def test_parser_accepts_checkpoint_path(self) -> None:
        args = get_experiment_parser(_linears_linear_adaptive()).parse_args(
            ["--preset", "baseline", "--resume-checkpoint", "last.ckpt"]
        )

        self.assertEqual(args.resume_checkpoint, "last.ckpt")

    def test_single_run_forwards_typed_checkpoint_continuation(self) -> None:
        checkpoint = Path("relative/checkpoints/last.ckpt")
        with (
            patch.object(
                sys,
                "argv",
                [
                    "model-package",
                    "--preset",
                    "baseline",
                    "--datasets",
                    "mnist",
                    "--resume-checkpoint",
                    str(checkpoint),
                ],
            ),
            patch("models.package_cli.execute_runs", return_value=()) as execute,
        ):
            run_model_package_cli("linears/linear_adaptive")

        self.assertEqual(
            execute.call_args.kwargs["continuation"],
            CheckpointContinuation(checkpoint),
        )
        self.assertNotIn("checkpoint_admission", execute.call_args.kwargs)

    def test_mixed_checkpoint_continuation_selects_its_default_bundle(self) -> None:
        checkpoint = Path("relative/checkpoints/last.ckpt")
        with patch("models.package_cli.execute_runs") as execute:
            run_model_package_cli(
                "vit/expert_linear_adaptive",
                [
                    "--experiment-task",
                    "mixed-image-classification",
                    "--preset",
                    "baseline",
                    "--resume-checkpoint",
                    str(checkpoint),
                ],
            )
        (run,) = execute.call_args.args[1].runs
        self.assertEqual(run.dataset, "MixedImageClassification")
        self.assertEqual(
            execute.call_args.kwargs["continuation"], CheckpointContinuation(checkpoint)
        )

    def test_checkpoint_continuation_requires_explicit_dataset(self) -> None:
        args = SimpleNamespace(
            all_presets=False,
            datasets=None,
            grid_search=False,
            logdir=None,
            preset="baseline",
            presets=None,
            random_search=None,
            resume_checkpoint="last.ckpt",
            search_keys=None,
            search_set=None,
        )
        parser = SimpleNamespace(parse_args=lambda _argv=None: args)
        with (
            patch("models.package_cli.get_experiment_parser", return_value=parser),
            patch("models.package_cli.resolve_cli_selection") as resolve_mode,
            self.assertRaisesRegex(
                InvalidCheckpointContinuation,
                "exactly one explicitly selected --dataset",
            ),
        ):
            run_model_package_cli("linears/linear_adaptive")

        resolve_mode.assert_not_called()

    def test_checkpoint_continuation_rejects_multiple_datasets(self) -> None:
        args = SimpleNamespace(
            all_presets=False,
            datasets=["mnist", "cifar10"],
            grid_search=False,
            logdir=None,
            preset="baseline",
            presets=None,
            random_search=None,
            resume_checkpoint="last.ckpt",
            search_keys=None,
            search_set=None,
        )
        parser = SimpleNamespace(parse_args=lambda _argv=None: args)
        with (
            patch("models.package_cli.get_experiment_parser", return_value=parser),
            patch("models.package_cli.resolve_cli_selection") as resolve_mode,
            self.assertRaisesRegex(
                InvalidCheckpointContinuation,
                "exactly one explicitly selected --dataset",
            ),
        ):
            run_model_package_cli("linears/linear_adaptive")

        resolve_mode.assert_not_called()

    def test_checkpoint_continuation_requires_singular_preset_flag(self) -> None:
        for selection in ("presets", "all_presets"):
            with self.subTest(selection=selection):
                args = SimpleNamespace(
                    all_presets=selection == "all_presets",
                    datasets=["mnist"],
                    grid_search=False,
                    logdir=None,
                    preset=None,
                    presets=["baseline"] if selection == "presets" else None,
                    random_search=None,
                    resume_checkpoint="last.ckpt",
                    search_keys=None,
                    search_set=None,
                )
                parser = SimpleNamespace(parse_args=lambda _argv=None, args=args: args)
                with (
                    patch(
                        "models.package_cli.get_experiment_parser",
                        return_value=parser,
                    ),
                    patch("models.package_cli.resolve_cli_selection") as resolve_mode,
                    self.assertRaisesRegex(
                        InvalidCheckpointContinuation,
                        "exactly one --preset",
                    ),
                ):
                    run_model_package_cli("linears/linear_adaptive")

                resolve_mode.assert_not_called()

    def test_checkpoint_continuation_rejects_search_modes(self) -> None:
        for search_mode in ("grid", "random"):
            with self.subTest(search_mode=search_mode):
                args = SimpleNamespace(
                    all_presets=False,
                    datasets=["mnist"],
                    grid_search=search_mode == "grid",
                    logdir=None,
                    preset="baseline",
                    presets=None,
                    random_search=2 if search_mode == "random" else None,
                    resume_checkpoint="last.ckpt",
                    search_keys=None,
                    search_set=None,
                )
                parser = SimpleNamespace(parse_args=lambda _argv=None, args=args: args)
                with (
                    patch(
                        "models.package_cli.get_experiment_parser",
                        return_value=parser,
                    ),
                    patch("models.package_cli.resolve_cli_selection") as resolve_mode,
                    self.assertRaisesRegex(
                        InvalidCheckpointContinuation,
                        "does not support search flags",
                    ),
                ):
                    run_model_package_cli("linears/linear_adaptive")

                resolve_mode.assert_not_called()

    def test_invalid_log_folder_rejects_before_plan_materialization(self) -> None:
        args = SimpleNamespace(datasets=["mnist"], logdir="../invalid")
        mode = SimpleNamespace(
            experiment_task=_linears_linear_adaptive().default_experiment_task,
            preset=ExperimentPreset.BASELINE,
            selected_presets=None,
            search_mode="grid",
            random_samples=None,
            search_keys=None,
            config_overrides={},
            search_overrides={},
            monitor_names=[],
        )
        parser = SimpleNamespace(parse_args=lambda _argv=None: args)
        with (
            patch("models.package_cli.get_experiment_parser", return_value=parser),
            patch("models.package_cli.resolve_cli_selection", return_value=mode),
            patch("models.package_cli.plan_runs") as planner,
            self.assertRaisesRegex(ValueError, "single relative folder"),
        ):
            run_model_package_cli("linears/linear_adaptive")

        planner.assert_not_called()

    def test_search_adapter_preserves_axis_order_and_replaces_selected_values(
        self,
    ) -> None:
        search = _search_spec(
            SimpleNamespace(
                search_mode="grid",
                random_samples=None,
                search_keys=["stack_activation", "hidden_dim"],
                search_overrides={
                    "hidden_dim": [64, 128],
                    "learning_rate": [0.001],
                },
            )
        )

        self.assertIsNotNone(search)
        assert search is not None
        self.assertEqual(
            [axis.key for axis in search.axes or ()],
            ["stack_activation", "hidden_dim", "learning_rate"],
        )
        self.assertIsNone(search.axes[0].values)
        self.assertEqual(search.axes[1].values, (64, 128))
        self.assertTrue(search.axes[1].allow_custom_values)

    def test_random_adapter_and_accepted_plan_do_not_serialize_caller_policy(
        self,
    ) -> None:
        request_search = _search_spec(
            SimpleNamespace(
                search_mode="random",
                random_samples=2,
                search_keys=None,
                search_overrides={"hidden_dim": [64, 128]},
            )
        )

        self.assertIsNotNone(request_search)
        assert request_search is not None
        self.assertEqual(request_search.mode, "random")
        self.assertEqual(request_search.random_samples, 2)
        self.assertTrue(request_search.axes[0].allow_custom_values)

        plan = plan_runs(
            _linears_linear(),
            RunRequest(
                presets=("baseline",),
                datasets=("Mnist",),
                search=request_search,
            ),
            random_source=random.Random(7),
        )

        accepted_search = plan.search_for_preset("baseline")
        self.assertIsNotNone(accepted_search)
        assert accepted_search is not None
        self.assertFalse(accepted_search.axes[0].allow_custom_values)
        self.assertIsNotNone(plan.search)
        assert plan.search is not None
        self.assertFalse(plan.search.axes[0].allow_custom_values)

    def test_search_set_can_add_supported_runtime_default_axes(self) -> None:
        request_search = _search_spec(
            SimpleNamespace(
                search_mode="grid",
                random_samples=None,
                search_keys=None,
                search_overrides={
                    "batch_size": [16, 32],
                    "num_epochs": [1, 2],
                },
            )
        )

        plan = plan_runs(
            _linears_linear(),
            RunRequest(
                presets=("baseline",),
                datasets=("Mnist",),
                search=request_search,
            ),
        )

        self.assertEqual(
            [
                (run.overrides["BATCH_SIZE"], run.overrides["NUM_EPOCHS"])
                for run in plan.runs
            ],
            [(16, 1), (16, 2), (32, 1), (32, 2)],
        )
        self.assertEqual(
            [axis.key for axis in plan.search.axes],
            ["BATCH_SIZE", "NUM_EPOCHS"],
        )

    def test_search_set_keeps_custom_values_duplicates_and_class_values(
        self,
    ) -> None:
        custom_plan = plan_runs(
            _linears_linear(),
            RunRequest(
                presets=("baseline",),
                datasets=("Mnist",),
                search=_search_spec(
                    SimpleNamespace(
                        search_mode="grid",
                        random_samples=None,
                        search_keys=None,
                        search_overrides={"hidden_dim": [17, 17, 19]},
                    )
                ),
            ),
        )
        class_plan = plan_runs(
            _linears_linear_adaptive(),
            RunRequest(
                presets=("baseline",),
                datasets=("Mnist",),
                search=_search_spec(
                    SimpleNamespace(
                        search_mode="grid",
                        random_samples=None,
                        search_keys=None,
                        search_overrides={
                            "weight_option": [None, LowRankDynamicWeightConfig]
                        },
                    )
                ),
            ),
        )

        self.assertEqual(
            [run.overrides["HIDDEN_DIM"] for run in custom_plan.runs],
            [17, 17, 19],
        )
        self.assertEqual(
            [run.overrides["WEIGHT_OPTION"] for run in class_plan.runs],
            [None, "LowRankDynamicWeightConfig"],
        )

    def test_package_cli_serializes_typed_fixed_class_override(self) -> None:
        args = SimpleNamespace(datasets=["mnist"], logdir=None)
        mode = SimpleNamespace(
            experiment_task=_linears_linear_adaptive().default_experiment_task,
            preset=ExperimentPreset.BASELINE,
            selected_presets=None,
            search_mode=None,
            search_keys=None,
            config_overrides={"weight_option": LowRankDynamicWeightConfig},
            search_overrides={},
            monitor_names=[],
        )
        parser = SimpleNamespace(parse_args=lambda _argv=None: args)
        with (
            patch("models.package_cli.get_experiment_parser", return_value=parser),
            patch("models.package_cli.resolve_cli_selection", return_value=mode),
            patch("models.package_cli.execute_runs", return_value=()) as execute,
        ):
            run_model_package_cli("linears/linear_adaptive")

        execute.assert_called_once()
        _package, plan = execute.call_args.args
        self.assertEqual(
            dict(plan.overrides),
            {"WEIGHT_OPTION": "LowRankDynamicWeightConfig"},
        )
        self.assertEqual(
            dict(plan.runs[0].overrides),
            {"WEIGHT_OPTION": "LowRankDynamicWeightConfig"},
        )


if __name__ == "__main__":
    unittest.main()
