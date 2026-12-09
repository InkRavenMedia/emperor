import json
import shlex

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from emperor.datasets.image.classification import (
    MixedImageClassification,
    MixedImageClassificationExtended,
)
from model_runtime.runs import RunRequest, plan_runs
from models.catalog import model_package
from models.project_cli.main import run_experiment
from tests.support.dataset_metadata import offline_dataset_metadata

TASK = "mixed-image-classification"
PACKAGE = "vit/expert_linear_adaptive"


def test_clustered_model_cli_plans_one_mixed_image_run(monkeypatch, tmp_path):
    arguments = shlex.split(
        "--model-type vit --model expert_linear_adaptive "
        "--experiment-task mixed-image-classification --preset baseline "
        "--datasets mixed-image-classification --config --cluster-flag true"
    )
    observed_runs = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "models.package_cli.execute_runs",
        lambda package, plan, **kwargs: observed_runs.append((package, plan)),
    )
    assert run_experiment(arguments) == 0
    assert len(observed_runs) == 1
    package, plan = observed_runs[0]
    assert package.catalog_key == PACKAGE
    (run,) = plan.runs
    assert (run.dataset, run.experiment_task) == ("MixedImageClassification", TASK)
    assert (
        package.runtime_defaults_spec.parse_overrides(run.overrides)["cluster_flag"]
        is True
    )


def test_task_discovery_advertises_replacement_and_keeps_legacy_resolution(capsys):
    assert (
        run_experiment(
            [
                "--model-type",
                "vit",
                "--model",
                "expert_linear_adaptive",
                "--list-datasets",
            ]
        )
        == 0
    )
    available = capsys.readouterr().out
    assert f"--experiment-task {TASK} " not in available
    assert (
        "--experiment-task image-classification-reconstruction "
        "--datasets mixed-image-pretraining-extended" in available
    )
    package = model_package(PACKAGE)
    assert package.dataset_options_for_task(TASK) == [
        MixedImageClassification,
        MixedImageClassificationExtended,
    ]
    request = RunRequest(experiment_task=TASK, datasets=(), presets=("baseline",))
    (run,) = plan_runs(package, request).runs
    assert (run.dataset, run.experiment_task) == ("MixedImageClassification", TASK)


def test_list_config_prints_the_independent_output_bank_default(capsys):
    assert (
        run_experiment(
            [
                "--model-type",
                "vit",
                "--model",
                "expert_linear_adaptive",
                "--list-config",
            ]
        )
        == 0
    )
    flags = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["--output-weight-mixture-num-experts", "12"] in flags
    assert any(line[:1] == ["--weight-mixture-num-experts"] for line in flags)


@pytest.mark.training
def test_offline_cli_writes_workbench_curves_and_pair_accuracy(tmp_path, monkeypatch):
    arguments = shlex.split(
        "--model-type vit --model expert_linear_adaptive "
        "--experiment-task mixed-image-classification --preset baseline "
        "--logdir mixed_vit --config --weight-option-flag true "
        "--weight-option MatrixWeightsMixtureConfig --weight-mixture-num-experts 64 "
        "--output-weight-mixture-num-experts 12"
    )
    smoke_settings = shlex.split(
        "--num-epochs 1 --batch-size 32 --stack-num-layers 1 --image-patch-size 16 "
        "--hidden-dim 16 --attn-num-heads 4 --trainer-log-every-n-steps 2 "
        "--data-num-workers 0 --seed 13"
    )
    monkeypatch.chdir(tmp_path)
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=13):
        assert run_experiment([*arguments, *smoke_settings]) == 0

    (receipt,) = (tmp_path / "logs").rglob("result.json")
    result = json.loads(receipt.read_text())
    assert result["experimentTask"] == TASK
    events = EventAccumulator(str(receipt.parent)).Reload()
    metrics = result["metrics"]
    for stage in ("train", "validation", "test"):
        for measure in ("dataset_accuracy", "class_accuracy", "pair_accuracy"):
            tags = [
                f"{stage}/{name}/{measure}" for name in MixedImageClassification.sources
            ]
            mean_tag = f"{stage}/macro_{measure}"
            expected_mean = sum(metrics[tag] for tag in tags) / len(tags)
            assert metrics[mean_tag] == pytest.approx(expected_mean)
            assert all(tag in events.Tags()["scalars"] for tag in [*tags, mean_tag])
        assert metrics[f"{stage}/accuracy"] == metrics[f"{stage}/macro_pair_accuracy"]
        assert 0 <= metrics[f"{stage}/invalid_pair_rate"] <= 1
    checkpoint = torch.load(
        receipt.parent / "checkpoints" / "last.ckpt", weights_only=True
    )
    final_step = checkpoint["global_step"]
    aggregate_steps = [event.step for event in events.Scalars("train/class_loss")]
    assert aggregate_steps == sorted({*range(2, final_step + 1, 2), final_step})
    for name in MixedImageClassification.sources:
        assert events.Scalars(f"train/{name}/loss")


@pytest.mark.training
@pytest.mark.parametrize("monitor", [None, "validation/loss"])
def test_partial_validation_saves_last_and_checks_only_available_metrics(
    monitor, tmp_path, monkeypatch
):
    arguments = shlex.split(
        "--model-type vit --model expert_linear_adaptive "
        "--experiment-task mixed-image-classification --preset baseline --config "
        "--num-epochs 2 --batch-size 2 --hidden-dim 8 --attn-num-heads 2 "
        "--stack-num-layers 1 --image-patch-size 16 --data-num-workers 0 --seed 13 "
        "--trainer-limit-train-batches 0.03 --trainer-limit-val-batches 0.2 "
        "--callback-early-stopping-patience 2 --run-test-after-fit false"
    )
    if monitor:
        arguments.extend(["--callback-early-stopping-metric", monitor])
    monkeypatch.chdir(tmp_path)
    with offline_dataset_metadata(MixedImageClassification, tmp_path, seed=13):
        assert run_experiment(arguments) == 0

    (receipt,) = (tmp_path / "logs").rglob("result.json")
    metrics = json.loads(receipt.read_text())["metrics"]
    assert "validation/loss" in metrics
    assert "validation/macro_pair_accuracy" not in metrics
    events = EventAccumulator(str(receipt.parent)).Reload()
    assert "validation/accuracy" not in events.Tags()["scalars"]
    last = torch.load(receipt.parent / "checkpoints/last.ckpt", weights_only=True)
    assert last["epoch"] >= 1
    checkpoint = next(v for v in last["callbacks"].values() if "best_model_path" in v)
    stopping = next(v for v in last["callbacks"].values() if "wait_count" in v)
    assert bool(checkpoint["best_model_path"]) == bool(monitor)
    if monitor:
        assert torch.isfinite(stopping["best_score"])
    else:
        assert stopping["wait_count"] == 0
        assert torch.isneginf(stopping["best_score"])
