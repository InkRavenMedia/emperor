"""Verify the shared output head through every image package's native entry points."""

import pytest
import torch
from torch.nn.functional import cross_entropy

from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.datasets.image.classification import Cifar10, MixedImageClassification
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import MixedImageClassifier
from model_runtime.cli import package_metadata_to_wire
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_soft_moe_cli import cli_values

_IMAGE_PACKAGES = tuple(
    package.catalog_key
    for package in discover_model_packages()
    if ExperimentTask.IMAGE_CLASSIFICATION in package.dataset_metadata
)
_MIXED_TASK = "mixed-image-classification"


def _small_config(package):
    # Keep each package's native readout, preset and routing defaults.
    values = {"hidden_dim": 8, "stack_num_layers": 1}
    if package.identity.model_type in {"vit", "mlp_mixer"}:
        values["image_patch_size"] = 16
    return values


def test_mixed_support_matches_the_existing_image_catalog():
    actual = {
        package.catalog_key
        for package in discover_model_packages()
        if ExperimentTask.MIXED_IMAGE_CLASSIFICATION in package.dataset_metadata
    }
    assert len(_IMAGE_PACKAGES) == 15
    assert actual == set(_IMAGE_PACKAGES)


@pytest.mark.parametrize("size", [0, -1, True, None])
def test_programmatic_mixed_output_size_requires_a_positive_integer(size):
    with pytest.raises(
        (TypeError, ValueError), match="output_weight_mixture_num_experts"
    ):
        model_package("linears/linear").build_configuration(
            dataset=MixedImageClassification,
            config_overrides={"output_weight_mixture_num_experts": size},
        )


def test_mixed_head_keeps_native_preset_locks():
    package = model_package("linears/linear")
    with pytest.raises(ValueError, match="stack_gate_flag"):
        package.build_configuration(
            preset=package.resolve_preset("gating"),
            dataset=MixedImageClassification,
            config_overrides={
                "stack_gate_flag": False,
                "output_weight_mixture_num_experts": 3,
            },
        )


@pytest.mark.parametrize(
    ("name", "clustered"),
    [
        *((name, False) for name in _IMAGE_PACKAGES),
        ("vit/expert_linear_adaptive", True),
    ],
)
def test_workbench_metadata_and_cli_construct_a_trainable_shared_head(name, clustered):
    package = model_package(name)
    metadata = package_metadata_to_wire(package)
    group = next(
        group
        for group in metadata["dataset_groups"]
        if group["experiment_task"] == _MIXED_TASK
    )
    datasets = group["datasets"]
    if name == "vit/expert_linear_adaptive":
        assert [entry["name"] for entry in datasets] == [
            "MixedImageClassification",
            "MixedImageClassificationExtended",
        ]
        assert (datasets[1]["input_dim"], datasets[1]["output_dim"]) == (
            3 * 32 * 32,
            1007,
        )
        dataset = datasets[0]
    else:
        (dataset,) = datasets
    assert (dataset["name"], dataset["input_dim"], dataset["output_dim"]) == (
        "MixedImageClassification",
        3 * 32 * 32,
        105,
    )
    arguments = [
        "--experiment-task",
        _MIXED_TASK,
        "--output-weight-mixture-num-experts",
        "3",
    ]
    if clustered:
        arguments.extend(["--cluster-flag", "true"])
    cli = cli_values(
        package, arguments, preset=package.preset_name(package.default_preset)
    )
    torch.manual_seed(29)
    configuration = package.build_configuration(
        dataset=MixedImageClassification,
        config_overrides={**_small_config(package), **cli},
    )
    model = package.build_model(configuration).eval()
    assert isinstance(model, MixedImageClassifier)
    mixture_type = MatrixWeightsMixtureConfig().registry_owner()
    (output_mixture,) = (
        layer
        for layer in model.modules()
        if isinstance(layer, mixture_type) and layer.parameter_bank.shape[-1] == 105
    )
    assert output_mixture.parameter_bank.shape == (3, configuration.hidden_dim, 105)

    contexts = []
    with output_mixture.register_forward_pre_hook(
        lambda _module, inputs: contexts.append(inputs[1].detach())
    ):
        output = model(torch.randn(2, 3, 32, 32))
    (context,) = contexts
    assert context.shape == (2, configuration.hidden_dim)
    with torch.no_grad():
        probabilities = output_mixture.model.forward_hidden(context).softmax(-1)
    assert not torch.equal(probabilities[0], probabilities[1])
    logits, auxiliary = output if isinstance(output, tuple) else (output, 0)
    assert logits.shape == (2, 105)
    dataset_loss = cross_entropy(logits[:, :5], torch.tensor([0, 3]))
    class_loss = cross_entropy(logits[:, 5:], torch.tensor([7, 99]))
    loss = dataset_loss + class_loss + auxiliary
    assert torch.isfinite(loss)
    loss.backward()
    gradient = output_mixture.parameter_bank.grad
    assert torch.isfinite(gradient).all()
    assert gradient[..., :5].count_nonzero() and gradient[..., 5:].count_nonzero()
    assert any(
        p.grad is not None and p.grad.count_nonzero()
        for p in output_mixture.model.parameters()
    )


@pytest.mark.parametrize("name", _IMAGE_PACKAGES)
def test_legacy_image_model_accepts_its_checkpoint_with_mixed_setting_present(name):
    package = model_package(name)
    small = _small_config(package)
    config = package.build_configuration(dataset=Cifar10, config_overrides=small)
    original = package.build_model(config)
    replay_config = package.build_configuration(
        dataset=Cifar10,
        config_overrides={**small, "output_weight_mixture_num_experts": 3},
    )
    restored = package.build_model(replay_config)
    assert type(restored) is type(original)
    assert not isinstance(restored, MixedImageClassifier)
    assert restored.cfg.output_dim == 10
    restored.load_state_dict(original.state_dict(), strict=True)
