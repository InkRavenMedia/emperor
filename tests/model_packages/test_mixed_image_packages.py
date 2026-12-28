"""Verify the shared output head through every image package's native entry points."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import cross_entropy

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.datasets.image.classification import Cifar10, MixedImageClassification
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import MixedImageClassifier
from emperor.layers import WeightedResidualConfig
from emperor.linears import LinearLayerConfig
from model_runtime.cli import package_metadata_to_wire
from model_runtime.inspection import configuration_schema
from model_runtime.runs.experiment import ExperimentBase
from models.catalog import discover_model_packages, model_package
from models.inspection_cli import run_inspection
from models.project_cli.main import run_experiment
from tests.model_packages.test_soft_moe_cli import cli_values

_IMAGE_PACKAGES = tuple(
    package.catalog_key
    for package in discover_model_packages()
    if ExperimentTask.IMAGE_CLASSIFICATION in package.dataset_metadata
)
_MIXED_TASK = "mixed-image-classification"
_ADAPTIVE_HEAD_SETTINGS = {
    "MIXED_IMAGE_HEAD_OPTION": "ADAPTIVE_LINEAR",
    "MIXED_IMAGE_HEAD_BANK_SIZE": 3,
    "MIXED_IMAGE_HEAD_MATRIX_SCORER_DEPTH": 2,
    "MIXED_IMAGE_HEAD_BIAS_GENERATOR_DEPTH": 3,
    "MIXED_IMAGE_HEAD_RESIDUAL_OPTION": "WEIGHTED",
    "MIXED_IMAGE_HEAD_BIAS_OPTION": "GENERATED",
}
_ADAPTIVE_HEAD_ARGUMENTS = [
    value
    for key, setting in _ADAPTIVE_HEAD_SETTINGS.items()
    for value in ("--" + key.lower().replace("_", "-"), str(setting))
]
_VIT_MIXED_CLI = """
    --model-type vit --model expert_linear_adaptive --preset baseline
    --experiment-task mixed-image-classification --datasets mixed-image-classification
    --hidden-dim 8 --attn-num-heads 2 --image-patch-size 16 --stack-num-layers 1
    --mixed-image-sources mnist,cifar10
""".split()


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


def test_mixed_image_head_fields_are_visible_to_every_supported_package():
    expected = [*_ADAPTIVE_HEAD_SETTINGS, "MIXED_IMAGE_HEAD_ADAPTIVE_CONFIG"]
    for package in discover_model_packages():
        keys = [field.key for field in configuration_schema(package).fields]
        if ExperimentTask.MIXED_IMAGE_CLASSIFICATION in package.dataset_metadata:
            start = keys.index("MIXED_IMAGE_HEAD_OPTION")
            assert keys[start : start + len(expected)] == expected, package.catalog_key
        else:
            assert not set(expected).intersection(keys), package.catalog_key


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
def test_inspection_metadata_and_cli_construct_a_trainable_shared_head(name, clustered):
    package = model_package(name)
    metadata = package_metadata_to_wire(package)
    group = next(
        group
        for group in metadata["dataset_groups"]
        if group["experiment_task"] == _MIXED_TASK
    )
    datasets = group["datasets"]
    if package.identity.model_type == "vit":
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
        "--mixed-image-head-bank-size",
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


def test_inspection_reports_the_configured_mixed_image_head(capsys):
    assert (
        run_inspection([*_VIT_MIXED_CLI, "--format", "json", *_ADAPTIVE_HEAD_ARGUMENTS])
        == 0
    )
    graph = json.loads(capsys.readouterr().out)
    nodes = {node["path"]: node["typeName"] for node in graph["nodes"]}
    assert nodes["encoder.output"] == "AdaptiveLinearLayer"
    assert nodes["encoder.output.adaptive_behaviour.weight_model"] == (
        "MatrixWeightsMixture"
    )
    assert nodes["encoder.output.adaptive_behaviour.bias_model"] == (
        "GeneratorDynamicBias"
    )


def test_cli_saves_the_mixed_image_head_and_builds_trainable_generators(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    models = []

    def stub_trainer(_experiment, _state, runtime, _started):
        models.append(runtime.model)
        return SimpleNamespace(callback_metrics={})

    monkeypatch.setattr(ExperimentBase, "_build_training_trainer", stub_trainer)
    monkeypatch.setattr(ExperimentBase, "_fit_and_test_training", lambda *_args: None)
    legacy_flags = "--output-weight-mixture-num-experts 7 --output-weight-mixture-scorer-num-layers 4".split()
    assert (
        run_experiment([*_VIT_MIXED_CLI, *legacy_flags, *_ADAPTIVE_HEAD_ARGUMENTS]) == 0
    )

    (receipt,) = (tmp_path / "logs").rglob("result.json")
    params = json.loads(receipt.read_text())["params"]
    assert {
        key: value
        for key, value in params.items()
        if key.startswith("MIXED_IMAGE_HEAD_")
    } == _ADAPTIVE_HEAD_SETTINGS
    (model,) = models
    package = model_package("vit/expert_linear_adaptive")
    restored = package.build_configuration(
        dataset=MixedImageClassification,
        config_overrides=package.runtime_defaults_spec.parse_overrides(params),
    )
    package.build_model(restored).load_state_dict(model.state_dict(), strict=True)
    assert model.dataset_logit_count == 2
    assert model.local_class_logit_count == 10
    head = model.encoder.output
    assert isinstance(head, AdaptiveLinearLayerConfig().registry_owner())
    weight = head.adaptive_behaviour.weight_model
    bias = head.adaptive_behaviour.bias_model
    assert isinstance(bias, GeneratorDynamicBiasConfig().registry_owner())
    assert weight.parameter_bank.shape == (3, 8, 12)
    assert len(weight.model.layers) == 2
    assert len(bias.model.layers) == 3
    for generator in (weight.model, bias.model):
        for layer in generator.layers[:-1]:
            skip = layer.pipeline.residual.connection
            assert isinstance(skip, WeightedResidualConfig().registry_owner())
            assert skip.raw_weight.ndim == 0

    output = model.eval()(torch.randn(2, 3, 32, 32))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 12)
    loss = cross_entropy(logits[:, :2], torch.tensor([0, 1])) + cross_entropy(
        logits[:, 2:], torch.tensor([2, 7])
    )
    loss.backward()
    for generator in (weight.model, bias.model):
        gradients = [p.grad for p in generator.parameters() if p.grad is not None]
        assert all(gradient.isfinite().all() for gradient in gradients)
        assert any(gradient.count_nonzero() for gradient in gradients)


def test_mixed_and_reconstruction_head_options_configure_only_their_own_tasks():
    package = model_package("vit/expert_linear_adaptive")
    options = {
        **_small_config(package),
        **cli_values(
            package,
            "--mixed-image-head-option LINEAR --reconstruction-head-option ADAPTIVE_LINEAR --reconstruction-head-bank-size 3".split(),
        ),
    }
    mixed = package.build_configuration(
        dataset=MixedImageClassification, config_overrides=options
    )
    mixed_model = package.build_model(mixed).eval()
    assert type(mixed_model.encoder.output) is LinearLayerConfig().registry_owner()
    with torch.no_grad():
        output = mixed_model(torch.randn(2, 3, 32, 32))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 105)

    masked = package.build_configuration(
        dataset=Cifar10,
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
        config_overrides=options,
    )
    decoder = package.build_model(masked).decoder
    assert decoder.adaptive_behaviour.weight_model.num_experts == 3

    classifier = package.build_configuration(dataset=Cifar10, config_overrides=options)
    assert type(classifier.experiment_config.output_config) is LinearLayerConfig
    assert classifier.output_dim == 10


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
