"""Exercise the native masked objective with the batch format of every image loader."""

import pytest
import torch

from emperor.experiments import ExperimentTask
from model_runtime.runs import FilesystemRunArtifacts
from model_runtime.runs._handoff import TrainingRunRequest
from models.catalog import discover_model_packages
from support.dataset_metadata import DATASET_TASKS, offline_dataset_metadata

_IMAGE_PACKAGES = tuple(
    package
    for package in discover_model_packages()
    if ExperimentTask.IMAGE_CLASSIFICATION in package.dataset_metadata
)
_IMAGE_DATASETS = tuple(
    dataset
    for dataset, task in DATASET_TASKS.items()
    if task
    in (
        ExperimentTask.IMAGE_CLASSIFICATION,
        ExperimentTask.JOINT_IMAGE_CLASSIFICATION,
        ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
    )
)


@pytest.fixture(scope="module", params=_IMAGE_DATASETS, ids=lambda item: item.__name__)
def image_batches(request, tmp_path_factory):
    dataset_type = request.param
    root = tmp_path_factory.mktemp(dataset_type.__name__)
    with offline_dataset_metadata(dataset_type, root, seed=37) as dataset:
        dataset.setup("fit")
        return (
            dataset_type,
            next(iter(dataset.train_dataloader())),
            next(iter(dataset.val_dataloader())),
        )


@pytest.mark.parametrize("package", _IMAGE_PACKAGES, ids=lambda item: item.catalog_key)
@pytest.mark.training
def test_native_masked_fit_and_validation(
    package, image_batches, tmp_path, monkeypatch
):
    dataset_type, train_batch, validation_batch = image_batches
    task = ExperimentTask.MASKED_IMAGE_PRETRAINING
    assert package.resolve_dataset(dataset_type.__name__, task) is dataset_type
    experiment = package.build_experiment(
        package.default_preset,
        experiment_task=task,
        run_artifacts=FilesystemRunArtifacts(tmp_path),
    )
    request = TrainingRunRequest(
        "run-0001",
        1,
        1,
        package.default_preset,
        dataset_type,
        {},
        {"hidden_dim": 8, "stack_num_layers": 1, "batch_size": 2},
    )
    (run,) = experiment.materialize_training_runs([request])
    model = package.build_model(run.config)
    metrics = {}
    monkeypatch.setattr(
        model, "log_dict", lambda values, **kwargs: metrics.update(values)
    )
    optimizer = model.configure_optimizers()
    loss = model.training_step(train_batch, 0)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.any()
        for p in model.decoder.parameters()
    )
    optimizer.step()

    model.eval()
    with torch.no_grad():
        reconstruction = model(validation_batch[0])
        assert reconstruction.shape == validation_batch[0].shape
        assert reconstruction.isfinite().all()
        held_out = model.validation_step(validation_batch, 0)
        assert held_out.ndim == 0 and torch.isfinite(held_out)
        torch.testing.assert_close(
            held_out,
            metrics["validation/reconstruction_loss"]
            + metrics["validation/auxiliary_loss"],
        )
