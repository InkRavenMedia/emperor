import pytest
import torch

from emperor.datasets.image.classification import (
    Cifar10,
    JointImageClassification,
    MixedImageClassification,
)
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import JointImageClassifier, MixedImageClassifier
from models._masked_image_transfer import transfer_pretrained_backbone
from models.catalog import discover_model_packages, model_package
from models.experiment_cli_parser import get_experiment_parser

_IMAGE_PACKAGES = tuple(
    package.catalog_key
    for package in discover_model_packages()
    if ExperimentTask.IMAGE_CLASSIFICATION in package.dataset_metadata
)
_SUPERVISED_DATASETS = {
    ExperimentTask.IMAGE_CLASSIFICATION: Cifar10,
    ExperimentTask.JOINT_IMAGE_CLASSIFICATION: JointImageClassification,
    ExperimentTask.MIXED_IMAGE_CLASSIFICATION: MixedImageClassification,
}


def build(package, task, dataset):
    settings = {"hidden_dim": 8, "stack_num_layers": 1}
    if package.identity.model_type in {"vit", "mlp_mixer"}:
        settings["image_patch_size"] = 16
    config = package.build_configuration(
        dataset=dataset, experiment_task=task, config_overrides=settings
    )
    return package.build_model(config)


@pytest.mark.parametrize("name", _IMAGE_PACKAGES)
def test_transfer_to_each_supported_supervised_task(name, tmp_path):
    package = model_package(name)
    masked = build(package, ExperimentTask.MASKED_IMAGE_PRETRAINING, Cifar10)
    with torch.no_grad():
        for parameter in masked.encoder.parameters():
            parameter.fill_(0.25)
    payload = {"state_dict": masked.state_dict()}
    masked.on_save_checkpoint(payload)
    assert payload["emperor_pretraining_package"] == name
    path = tmp_path / "source.ckpt"
    torch.save(payload, path)
    for task, dataset in _SUPERVISED_DATASETS.items():
        if task not in package.dataset_metadata:
            continue
        args = get_experiment_parser(package).parse_args(
            [
                "--preset",
                package.preset_name(package.default_preset),
                "--experiment-task",
                package.task_name(task),
                "--transfer-backbone-checkpoint",
                str(path),
            ]
        )
        assert args.transfer_backbone_checkpoint == str(path)
        target = build(package, task, dataset)
        classifier = (
            target.encoder
            if isinstance(target, (JointImageClassifier, MixedImageClassifier))
            else target
        )
        if isinstance(target, JointImageClassifier):
            head = target.heads
        elif hasattr(classifier, "output_model"):
            head = classifier.output_model
        else:
            head = classifier.output
        before = {key: value.clone() for key, value in head.state_dict().items()}
        assert before
        transfer_pretrained_backbone(path, target)
        for key, value in masked.encoder.named_parameters():
            assert torch.equal(classifier.get_parameter(key), value), (name, task, key)
        for key, value in head.state_dict().items():
            assert torch.equal(value, before[key]), (name, task, key)
        assert not target.configure_optimizers().state


@pytest.mark.parametrize("provenance", ["incorrect", "absent"])
def test_matching_tensor_names_and_shapes_require_matching_package(
    provenance, tmp_path
):
    masked = build(
        model_package("linears/linear_adaptive"),
        ExperimentTask.MASKED_IMAGE_PRETRAINING,
        Cifar10,
    )
    target = build(
        model_package("linears/linear"), ExperimentTask.IMAGE_CLASSIFICATION, Cifar10
    )
    assert {key: value.shape for key, value in masked.encoder.state_dict().items()} == {
        key: value.shape
        for key, value in target.state_dict().items()
        if not key.startswith("output_model.")
    }
    payload = {"state_dict": masked.state_dict()}
    masked.on_save_checkpoint(payload)
    if provenance == "absent":
        del payload["emperor_pretraining_package"]
    path = tmp_path / "source.ckpt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="package"):
        transfer_pretrained_backbone(path, target)
