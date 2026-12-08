from types import SimpleNamespace

import pytest

from emperor.datasets.image.classification import (
    STL10,
    ImageNet32,
    MixedImageClassification,
    MixedImageClassificationExtended,
    MixedImagePretrainingExtended,
    Mnist,
    STL10Unlabeled,
)
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import (
    MaskedImageModelConfig,
    MixedImageClassifierConfig,
)
from model_runtime.inspection.materialization import materialize_configuration
from model_runtime.inspection.records import InspectionRequest
from model_runtime.runs import (
    FilesystemRunArtifacts,
    InvalidCheckpointContinuation,
    InvalidRunRequest,
    RunRequest,
    plan_runs,
)
from model_runtime.runs._handoff import TrainingRunRequest
from model_runtime.runs._terminal_checkpoint import MixedImageBundleCheckpointCheck
from models.catalog import model_package
from models.linears.linear import config as linear_defaults

PACKAGE = model_package("vit/expert_linear_adaptive")
PRETRAIN = ExperimentTask.MASKED_IMAGE_PRETRAINING
SUPERVISED = ExperimentTask.MIXED_IMAGE_CLASSIFICATION


def test_extended_bundles_are_selectable_and_use_task_specific_configs():
    assert PACKAGE.resolve_datasets(None, SUPERVISED) == [MixedImageClassification]
    assert PACKAGE.resolve_datasets(None, PRETRAIN) == [MixedImageClassification]
    assert (
        PACKAGE.resolve_dataset("mixed-image-classification", SUPERVISED)
        is MixedImageClassification
    )
    assert (
        PACKAGE.resolve_dataset("mixed-image-classification", PRETRAIN)
        is MixedImageClassification
    )
    assert (
        PACKAGE.resolve_dataset("mixed-image-classification-extended", SUPERVISED)
        is MixedImageClassificationExtended
    )
    assert (
        PACKAGE.resolve_dataset("mixed-image-pretraining-extended", PRETRAIN)
        is MixedImagePretrainingExtended
    )

    configuration = PACKAGE.build_configuration(
        dataset=MixedImageClassificationExtended,
        experiment_task=SUPERVISED,
        config_overrides={"cluster_flag": True},
    )
    assert isinstance(configuration, MixedImageClassifierConfig)
    assert configuration.output_dim == 1_007
    assert configuration.source_classes[-2:] == (("image-net32", 1_000), ("stl10", 10))
    classifier = PACKAGE.build_model(configuration)
    assert (classifier.dataset_logit_count, classifier.local_class_logit_count) == (
        7,
        1_000,
    )
    totals = classifier._new_totals()
    totals[[0, 1, 2, 3, 4, 6], 0] = 1
    totals[6, 3] = 1
    test_metrics = classifier._metrics(totals, "test")
    assert test_metrics["test/stl10/pair_accuracy"] == 1.0
    assert test_metrics["test/macro_pair_accuracy"] == pytest.approx(1 / 6)

    pretrainer = PACKAGE.build_configuration(
        dataset=MixedImagePretrainingExtended,
        experiment_task=PRETRAIN,
        config_overrides={"cluster_flag": True},
    )
    assert isinstance(pretrainer, MaskedImageModelConfig)
    assert (
        pretrainer.image_channels,
        pretrainer.image_height,
        pretrainer.image_width,
    ) == (3, 32, 32)
    assert pretrainer.experiment_config.output_config is None


def test_imagenet32_is_opt_in_for_classification_and_masked_pretraining():
    classification = ExperimentTask.IMAGE_CLASSIFICATION
    assert PACKAGE.resolve_datasets(None, classification) == [Mnist]
    for task in (classification, PRETRAIN):
        assert PACKAGE.resolve_dataset("image-net32", task) is ImageNet32

    classifier = PACKAGE.build_configuration(
        dataset=ImageNet32, experiment_task=classification
    )
    assert classifier.output_dim == 1_000
    assert classifier.experiment_config.patch_config.num_input_channels == 3

    pretrainer = PACKAGE.build_configuration(
        dataset=ImageNet32, experiment_task=PRETRAIN
    )
    assert isinstance(pretrainer, MaskedImageModelConfig)
    assert (
        pretrainer.image_channels,
        pretrainer.image_height,
        pretrainer.image_width,
    ) == (3, 32, 32)
    assert pretrainer.experiment_config.output_config is None


def test_stl10_selects_labeled_and_unlabeled_data_by_task():
    classification = ExperimentTask.IMAGE_CLASSIFICATION
    assert PACKAGE.resolve_dataset("stl10", classification) is STL10
    assert PACKAGE.resolve_dataset("stl10-unlabeled", PRETRAIN) is STL10Unlabeled
    with pytest.raises(ValueError, match="Unknown dataset"):
        PACKAGE.resolve_dataset("stl10-unlabeled", classification)
    with pytest.raises(ValueError, match="Unknown dataset"):
        PACKAGE.resolve_dataset("stl10", PRETRAIN)

    classifier = PACKAGE.build_configuration(
        dataset=STL10, experiment_task=classification
    )
    assert classifier.input_dim == 3 * 32 * 32
    assert classifier.output_dim == 10
    pretrainer = PACKAGE.build_configuration(
        dataset=STL10Unlabeled, experiment_task=PRETRAIN
    )
    assert isinstance(pretrainer, MaskedImageModelConfig)
    assert (
        pretrainer.image_channels,
        pretrainer.image_height,
        pretrainer.image_width,
    ) == (3, 32, 32)


def test_pretraining_task_uses_the_mixed_bundle_across_inspection_and_training(
    tmp_path,
):
    task = PACKAGE.task_name(PRETRAIN)
    assert task == "masked-image-pretraining"
    assert PACKAGE.resolve_dataset(None, task) is MixedImageClassification
    assert PACKAGE.default_experiment_task is ExperimentTask.IMAGE_CLASSIFICATION
    assert isinstance(
        PACKAGE.build_configuration(dataset=MixedImageClassification),
        MixedImageClassifierConfig,
    )
    assert isinstance(
        PACKAGE.build_configuration(experiment_task=SUPERVISED),
        MixedImageClassifierConfig,
    )
    overrides = {
        "cluster_flag": True,
        "mask_ratio": 0.25,
        "mask_block_size": 8,
        "image_patch_size": 4,
    }
    request = InspectionRequest(
        preset="baseline",
        dataset=MixedImagePretrainingExtended.__name__,
        experiment_task=task,
        overrides=overrides,
    )
    inspected = materialize_configuration(PACKAGE, request).configuration
    experiment = PACKAGE.build_experiment(
        PACKAGE.default_preset,
        experiment_task=PRETRAIN,
        run_artifacts=FilesystemRunArtifacts(tmp_path),
    )
    run = TrainingRunRequest(
        "run-0001",
        1,
        1,
        PACKAGE.default_preset,
        MixedImagePretrainingExtended,
        {},
        overrides,
    )
    (training_run,) = experiment.materialize_training_runs([run])
    for model_config in (inspected, training_run.config):
        assert isinstance(model_config, MaskedImageModelConfig)
        assert (
            model_config.mask_ratio,
            model_config.mask_block_size,
            model_config.output_dim,
        ) == (0.25, 8, 48)
        assert model_config.experiment_config.output_config is None
    default = PACKAGE.build_configuration(experiment_task=PRETRAIN)
    assert (default.mask_ratio, default.mask_block_size) == (0.5, 4)
    assert experiment._monitor_policy(PACKAGE.runtime_defaults_spec, {}) == (
        "validation/reconstruction_loss",
        "min",
    )
    assert experiment._monitor_policy(
        PACKAGE.runtime_defaults_spec, {"callback_early_stopping_metric": "test/loss"}
    ) == ("test/loss", "min")
    with pytest.raises(ValueError, match="Unknown experiment task"):
        model_package("bert/linear").build_configuration(experiment_task=PRETRAIN)


@pytest.mark.parametrize("task", (SUPERVISED, PRETRAIN))
def test_source_list_is_shared_by_the_model_and_the_data_module(task, tmp_path):
    dataset_type = (
        MixedImageClassificationExtended
        if task is SUPERVISED
        else MixedImagePretrainingExtended
    )
    request = RunRequest(
        presets=("baseline",),
        datasets=(dataset_type.__name__,),
        experiment_task=PACKAGE.task_name(task),
        overrides={"cluster_flag": True, "mixed_image_sources": "stl10, mnist"},
    )
    (planned,) = plan_runs(PACKAGE, request).runs
    experiment = PACKAGE.build_experiment(
        PACKAGE.default_preset,
        experiment_task=task,
        run_artifacts=FilesystemRunArtifacts(tmp_path),
    )
    run = TrainingRunRequest(
        planned.id,
        1,
        1,
        PACKAGE.default_preset,
        PACKAGE.resolve_dataset(planned.dataset, task),
        planned.overrides,
        PACKAGE.runtime_defaults_spec.parse_overrides(planned.overrides),
    )
    (training_run,) = experiment.materialize_training_runs([run])
    dataset = experiment._build_dataset(training_run)
    assert (
        training_run.config.source_names == tuple(dataset.sources) == ("mnist", "stl10")
    )
    assert dataset.sources["stl10"] is (STL10 if task is SUPERVISED else STL10Unlabeled)
    if task is SUPERVISED:
        assert training_run.config.output_dim == dataset.num_classes == 12


def test_plan_rejects_an_unknown_mixed_source():
    with pytest.raises(InvalidRunRequest, match="unknown-source"):
        plan_runs(
            PACKAGE,
            RunRequest(
                presets=("baseline",),
                datasets=(),
                experiment_task=PACKAGE.task_name(SUPERVISED),
                overrides={"mixed_image_sources": "mnist,unknown-source"},
            ),
        )


def test_masked_checkpoint_requires_its_exact_source_bundle():
    checkpoint = {"MixedImageClassification": {"run_seed": 23}}
    check = MixedImageBundleCheckpointCheck()
    trainer = SimpleNamespace(datamodule=MixedImagePretrainingExtended(batch_size=64))
    with pytest.raises(InvalidCheckpointContinuation, match="MixedImageClassification"):
        check.on_load_checkpoint(trainer, None, checkpoint)
    trainer.datamodule = MixedImageClassification(batch_size=64)
    check.on_load_checkpoint(trainer, None, checkpoint)


def test_best_reconstruction_and_classification_runs_are_ranked_independently(tmp_path):
    artifacts = FilesystemRunArtifacts(tmp_path)
    dataset = MixedImageClassification.__name__

    def record(task, metric, value):
        return artifacts.update_best_results(
            PACKAGE.identity,
            task,
            {
                "dataset": dataset,
                "experimentTask": PACKAGE.task_name(task),
                "metrics": {metric: value},
            },
        )

    supervised = record(SUPERVISED, "validation/macro_pair_accuracy", 0.8)[dataset]
    record(PRETRAIN, "validation/reconstruction_loss", 0.4)
    record(PRETRAIN, "validation/reconstruction_loss", 0.2)
    merged = record(SUPERVISED, "validation/macro_pair_accuracy", 0.6)
    assert merged[dataset][0] == supervised[0]
    assert [
        row["metrics"]["validation/reconstruction_loss"]
        for row in merged[f"masked-image-pretraining/{dataset}"]
    ] == [0.2, 0.4]


def test_image_package_mask_settings_follow_its_runtime_defaults(monkeypatch):
    package = model_package("linears/linear")
    monkeypatch.setattr(linear_defaults, "MASK_RATIO", 0.25)
    monkeypatch.setattr(linear_defaults, "MASK_BLOCK_SIZE", 7)
    selected = package.build_configuration(experiment_task=PRETRAIN)
    assert (selected.mask_ratio, selected.mask_block_size) == (0.25, 7)
    overridden = package.build_configuration(
        experiment_task=PRETRAIN, config_overrides={"mask_ratio": 0.625}
    )
    assert (overridden.mask_ratio, overridden.mask_block_size) == (0.625, 7)


def test_masked_single_dataset_keeps_its_image_geometry():
    package = model_package("mlp_mixer/linear")
    dataset = package.resolve_dataset("Mnist", PRETRAIN)
    with pytest.raises(ValueError, match="Mnist fixes image_height=28"):
        package.build_configuration(
            dataset=dataset,
            experiment_task=PRETRAIN,
            config_overrides={"image_height": 16},
        )
