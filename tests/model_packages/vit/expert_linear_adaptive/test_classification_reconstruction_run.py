import json
import math
import shlex

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from emperor.datasets.image.classification import MixedImagePretrainingExtended
from emperor.experiments import ExperimentTask
from model_runtime.runs.errors import InvalidCheckpointContinuation
from model_runtime.task_behavior import experiment_task_behavior
from models.project_cli.main import main, run_experiment
from tests.support.dataset_metadata import offline_dataset_metadata

TASK = "image-classification-reconstruction"
DATASET = "MixedImagePretrainingExtended"
CHECKPOINT_IDENTITY = "emperor_image_classification_reconstruction"
LABELED_SOURCES = (
    "mnist",
    "fashion-mnist",
    "cifar10",
    "cifar100",
    "svhn",
    "image-net32",
)
ALL_SOURCES = (*LABELED_SOURCES, "stl10")
CLASS_METRICS = ("classification_accuracy", "classification_cross_entropy")
CLASS_EXAMPLE_COUNT = "classification_example_count"
SELECTORS = [
    "--model-type",
    "vit",
    "--model",
    "expert_linear_adaptive",
    "--experiment-task",
    TASK,
    "--preset",
    "baseline",
    "--datasets",
    "mixed-image-pretraining-extended",
]
MODEL_OPTIONS = shlex.split(
    "--hidden-dim 16 --attn-num-heads 4 --image-patch-size 16 "
    "--cluster-flag false --stack-num-layers 2 "
    "--attention-option SoftMixtureAttentionConfig "
    "--attention-soft-moe-num-experts 8 --expert-option SoftMixtureOfExpertsConfig "
    "--soft-moe-num-experts 8 --weight-option-flag true "
    "--weight-option MatrixWeightsMixtureConfig --weight-mixture-num-experts 48 "
    "--classifier-head-option ADAPTIVE_LINEAR --classifier-head-bank-size 12 "
    "--reconstruction-head-option ADAPTIVE_LINEAR --reconstruction-head-bank-size 48 "
    "--reconstruction-loss-weight 0.25"
)
TRAINING_OPTIONS = shlex.split(
    "--trainer-accelerator cpu --trainer-devices 1 --trainer-precision 32-true "
    "--trainer-limit-train-batches 0.5 --trainer-num-sanity-val-steps 0 "
    "--trainer-enable-progress-bar false --trainer-enable-model-summary false "
    "--trainer-log-every-n-steps 1 --batch-size 32 --data-num-workers 0 --seed 13"
)


@pytest.mark.training
@pytest.mark.parametrize("objective", ["classification", "reconstruction", "both"])
def test_offline_cli_trains_validates_and_ranks_each_objective(
    objective, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    loader_sources = {}
    get_dataloader = MixedImagePretrainingExtended.get_dataloader

    def record_loader_sources(dataset, train):
        loader = get_dataloader(dataset, train)
        source_names = tuple(dataset.sources)
        loader_sources["train" if train else "validation"] = tuple(
            source_names[source.dataset_id] for source in loader.dataset.datasets
        )
        return loader

    monkeypatch.setattr(
        MixedImagePretrainingExtended, "get_dataloader", record_loader_sources
    )
    expected_sources = LABELED_SOURCES if objective == "both" else ALL_SOURCES
    arguments = [
        *SELECTORS,
        "--logdir",
        "offline",
        "--config",
        *MODEL_OPTIONS,
        *TRAINING_OPTIONS,
        "--objective",
        objective,
    ]
    with offline_dataset_metadata(
        MixedImagePretrainingExtended, tmp_path / "data", seed=13
    ):
        assert run_experiment([*arguments, "--num-epochs", "1"]) == 0
        assert loader_sources == {
            "train": LABELED_SOURCES
            if objective == "classification"
            else expected_sources,
            "validation": expected_sources,
        }

        (receipt,) = (tmp_path / "logs").rglob("result.json")
        result = json.loads(receipt.read_text())
        assert result["experimentTask"] == TASK
        assert result["dataset"] == DATASET
        assert result["objective"] == objective
        assert result["sourceNames"] == list(expected_sources)
        assert result["classVocabulary"] == "mixed-image-classes-v1"
        assert result["params"]["objective"] == objective.upper()
        metric = (
            "reconstruction_loss" if objective == "reconstruction" else "class_accuracy"
        )
        assert result["rankingMetric"] == f"validation/{metric}"
        metrics = result["metrics"]
        events = EventAccumulator(str(receipt.parent)).Reload()
        scalar_tags = set(events.Tags()["scalars"])
        expected_source_tags = set()
        for stage in ("train", "validation"):
            assert math.isfinite(metrics[f"{stage}/loss"])
            assert math.isfinite(metrics[f"{stage}/auxiliary_loss"])
            assert (f"{stage}/class_accuracy" in metrics) == (
                objective != "reconstruction"
            )
            assert (f"{stage}/class_loss" in metrics) == (objective != "reconstruction")
            assert (f"{stage}/reconstruction_loss" in metrics) == (
                objective != "classification"
            )
            if objective != "reconstruction":
                expected_source_tags.update(
                    f"{stage}/{source}/{metric}"
                    for source in LABELED_SOURCES
                    for metric in CLASS_METRICS
                )
        assert {
            tag
            for tag in metrics
            if tag.count("/") == 2 and tag.rsplit("/", 1)[-1] in CLASS_METRICS
        } == expected_source_tags
        expected_step_tags = (
            {
                f"train_step/{source}/{metric}"
                for source in LABELED_SOURCES
                for metric in CLASS_METRICS
            }
            if objective != "reconstruction"
            else set()
        )
        assert {
            tag
            for tag in scalar_tags
            if tag.count("/") == 2 and tag.rsplit("/", 1)[-1] in CLASS_METRICS
        } == expected_source_tags | expected_step_tags
        observed_steps = set()
        for tag in expected_step_tags:
            samples = events.Scalars(tag)
            observed_steps.update(sample.step for sample in samples)
            assert all(
                sample.step > 0 and math.isfinite(sample.value) for sample in samples
            )
            assert all(
                left.step < right.step
                for left, right in zip(samples[:-1], samples[1:], strict=True)
            )
        count_tags = {
            tag for tag in scalar_tags if tag.endswith(f"/{CLASS_EXAMPLE_COUNT}")
        }
        expected_count_tags = {
            tag.rsplit("/", 1)[0] + f"/{CLASS_EXAMPLE_COUNT}"
            for tag in expected_step_tags
        }
        assert count_tags == expected_count_tags
        for tag in count_tags:
            samples = events.Scalars(tag)
            accuracy_tag = tag.rsplit("/", 1)[0] + "/classification_accuracy"
            assert [sample.step for sample in samples] == [
                sample.step for sample in events.Scalars(accuracy_tag)
            ]
            assert all(
                sample.value > 0 and sample.value.is_integer() for sample in samples
            )
        for disabled_objective, loss, count in (
            ("reconstruction", "class_loss", "class_example_count"),
            (
                "classification",
                "reconstruction_loss",
                "reconstruction_masked_value_count",
            ),
        ):
            loss_tag, count_tag = f"train_step/{loss}", f"train_step/{count}"
            if objective == disabled_objective:
                assert {loss_tag, count_tag}.isdisjoint(scalar_tags)
                continue
            loss_samples = events.Scalars(loss_tag)
            count_samples = events.Scalars(count_tag)
            assert [sample.step for sample in loss_samples] == [
                sample.step for sample in count_samples
            ]
            assert all(math.isfinite(sample.value) for sample in loss_samples)
            assert all(sample.value > 0 for sample in count_samples)
        if expected_step_tags:
            assert len(observed_steps) >= 2
        for tag in expected_source_tags:
            assert math.isfinite(metrics[tag])
            assert events.Scalars(tag)[-1].value == pytest.approx(metrics[tag])
        assert not any(key.startswith("test/") for key in metrics)
        assert not any(
            name in key
            for key in metrics
            for name in (
                "dataset_accuracy",
                "dataset_loss",
                "pair_accuracy",
                "invalid_pair",
            )
        )
        (summary,) = (tmp_path / "logs").rglob("best_results.json")
        ranking = json.loads(summary.read_text())
        assert list(ranking) == [f"{TASK}/{objective}/{DATASET}"]

        last = receipt.parent / "checkpoints" / "last.ckpt"
        checkpoint = torch.load(last, weights_only=True)
        assert checkpoint[CHECKPOINT_IDENTITY]["objective"] == objective
        assert checkpoint[CHECKPOINT_IDENTITY]["source_names"] == expected_sources
        assert checkpoint[DATASET]["source_names"] == expected_sources
        assert checkpoint[DATASET].get("labeled_only", False) == (
            objective == "classification"
        )
        assert checkpoint["optimizer_states"]
        callback = next(
            state
            for state in checkpoint["callbacks"].values()
            if "best_model_path" in state
        )
        assert callback["monitor"] == result["rankingMetric"]
        assert callback["best_model_path"]

        if objective == "both":
            resume = [*arguments, "--num-epochs", "2", "--resume-checkpoint"]
            assert run_experiment([*resume, str(last)]) == 0
            (resumed_receipt,) = set((tmp_path / "logs").rglob("result.json")) - {
                receipt
            }
            resumed_last = resumed_receipt.parent / "checkpoints" / "last.ckpt"
            resumed_checkpoint = torch.load(resumed_last, weights_only=True)
            assert (
                resumed_checkpoint[CHECKPOINT_IDENTITY]
                == checkpoint[CHECKPOINT_IDENTITY]
            )
            assert resumed_checkpoint["global_step"] == 2 * checkpoint["global_step"]
            assert json.loads(resumed_receipt.read_text())["resumedFrom"]
            resumed_events = EventAccumulator(str(resumed_receipt.parent)).Reload()
            assert all(
                resumed_events.Scalars(tag)[0].step > checkpoint["global_step"]
                for tag in expected_step_tags
            )

            checkpoint[CHECKPOINT_IDENTITY]["source_names"] = ALL_SOURCES
            checkpoint[DATASET]["source_names"] = ALL_SOURCES
            legacy_joint = tmp_path / "seven-source-joint.ckpt"
            torch.save(checkpoint, legacy_joint)
            with pytest.raises(
                (ValueError, InvalidCheckpointContinuation), match="source|compatib"
            ):
                run_experiment([*resume, str(legacy_joint)])

            checkpoint[CHECKPOINT_IDENTITY]["source_names"] = expected_sources
            checkpoint[DATASET]["source_names"] = expected_sources
            checkpoint[CHECKPOINT_IDENTITY]["class_vocabulary"] = "different-vocabulary"
            incompatible = tmp_path / "different-vocabulary.ckpt"
            torch.save(checkpoint, incompatible)
            with pytest.raises(
                (ValueError, InvalidCheckpointContinuation), match="vocabulary|compatib"
            ):
                run_experiment([*resume, str(incompatible)])


def test_result_receipts_protect_per_source_class_metrics_for_all_stages():
    behavior = experiment_task_behavior(
        ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
    )
    assert {key for key in behavior.core_result_metric_keys if key.count("/") == 2} == {
        f"{stage}/{source}/{metric}"
        for stage in ("train", "validation", "test")
        for source in LABELED_SOURCES
        for metric in CLASS_METRICS
    }


def test_cli_inspection_reports_both_adaptive_banks_and_output_shapes(capsys):
    assert (
        main(
            [
                "inspect",
                *SELECTORS,
                "--format",
                "json",
                "--shape-trace",
                "outputs",
                "--config",
                *MODEL_OPTIONS,
                "--objective",
                "both",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    root = result["nodes"][0]
    fields = {field["key"]: field["value"] for field in root["config"]["fields"]}
    assert fields["objective"] == "BOTH"
    assert fields["classifier_head_bank_size"] == 12
    assert fields["reconstruction_head_bank_size"] == 48
    banks = {
        node["details"]["parameterBankShape"]
        for node in result["nodes"]
        if "parameterBankShape" in node["details"]
    }
    assert "12 x 16 x 1140" in banks
    assert "48 x 16 x 768" in banks
    for head, count in (("classifier", 12), ("decoder", 48)):
        assert any(
            node["path"].startswith(f"network.{head}.")
            and node["typeName"] == "LayerStack"
            and node["details"].get("outputDim") == count
            for node in result["nodes"]
        )
