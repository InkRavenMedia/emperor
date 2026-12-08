import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixture,
)
from emperor.datasets.image.classification import Cifar10, Mnist
from emperor.experiments import ExperimentTask
from emperor.layers import AdditiveResidualConfig, WeightedResidualConfig
from emperor.transformer import TransformerEncoderLayer
from model_runtime.inspection import configuration_schema
from model_runtime.runs.experiment import ExperimentBase
from models._masked_image_transfer import transfer_pretrained_backbone
from models.catalog import discover_model_packages, model_package
from models.inspection_cli import run_inspection
from models.project_cli.main import run_experiment
from tests.model_packages.test_soft_moe_cli import cli_values

_TASK = ExperimentTask.MASKED_IMAGE_PRETRAINING
_TASK_ARGUMENT = ["--experiment-task", "masked-image-pretraining"]
_DECODER_ARGUMENT = ["--reconstruction-head-option", "ADAPTIVE_LINEAR"]
_VIT_ARGUMENTS = """
    --hidden-dim 32 --stack-num-layers 1 --image-patch-size 5 --image-patch-stride 3
    --attn-num-heads 4 --attn-weight-option-flag true
    --attn-weight-option MatrixWeightsMixtureConfig --attn-weight-mixture-num-experts 64
    --attn-weight-mixture-router-generator-stack-independent-flag true
    --attn-weight-mixture-router-generator-stack-num-layers 5
    --attn-weight-mixture-router-generator-stack-residual-connection-option WeightedResidualConfig
    --attn-bias-option-flag true --attn-bias-option GeneratorDynamicBiasConfig
    --attn-bias-generator-stack-independent-flag true
    --attn-bias-generator-stack-num-layers 5
    --attn-bias-generator-stack-residual-connection-option WeightedResidualConfig
""".split()


def test_decoder_fields_are_visible_to_every_masked_image_package():
    expected = [
        "MASK_RATIO",
        "MASK_BLOCK_SIZE",
        "RECONSTRUCTION_HEAD_OPTION",
        "RECONSTRUCTION_HEAD_BANK_SIZE",
        "RECONSTRUCTION_HEAD_MATRIX_SCORER_DEPTH",
        "RECONSTRUCTION_HEAD_BIAS_GENERATOR_DEPTH",
        "RECONSTRUCTION_HEAD_RESIDUAL_OPTION",
        "RECONSTRUCTION_HEAD_BIAS_OPTION",
        "RECONSTRUCTION_HEAD_ADAPTIVE_CONFIG",
    ]
    for package in discover_model_packages():
        keys = [field.key for field in configuration_schema(package).fields]
        if _TASK in package.dataset_metadata:
            start = keys.index("MASK_RATIO")
            assert keys[start : start + len(expected)] == expected, package.catalog_key
        else:
            assert not set(expected).intersection(keys), package.catalog_key


def test_inspection_cli_reports_the_adaptive_decoder(capsys):
    options = "--model-type vit --model linear_adaptive --preset baseline --datasets cifar10 --format json".split()
    assert (
        run_inspection([*options, *_TASK_ARGUMENT, *_DECODER_ARGUMENT, *_VIT_ARGUMENTS])
        == 0
    )
    graph = json.loads(capsys.readouterr().out)
    nodes = {node["path"]: node for node in graph["nodes"]}
    assert nodes["decoder"]["typeName"] == "AdaptiveLinearLayer"
    assert nodes["decoder.adaptive_behaviour.weight_model"]["typeName"] == (
        "MatrixWeightsMixture"
    )
    assert nodes["decoder.adaptive_behaviour.bias_model"]["typeName"] == (
        "GeneratorDynamicBias"
    )


def test_vit_decoder_inherits_projection_settings_and_reconstructs_overlapping_patches():
    package = model_package("vit/linear_adaptive")
    config = package.build_configuration(
        dataset=Cifar10,
        experiment_task=_TASK,
        config_overrides=cli_values(
            package, [*_TASK_ARGUMENT, *_DECODER_ARGUMENT, *_VIT_ARGUMENTS]
        ),
    )
    torch.manual_seed(29)
    pretrainer = package.build_model(config).eval()
    decoder = pretrainer.decoder
    assert isinstance(decoder, AdaptiveLinearLayerConfig().registry_owner())
    assert (decoder.input_dim, decoder.output_dim) == (32, 75)
    weight = decoder.adaptive_behaviour.weight_model
    bias = decoder.adaptive_behaviour.bias_model
    assert isinstance(weight, MatrixWeightsMixture)
    assert isinstance(bias, GeneratorDynamicBiasConfig().registry_owner())
    assert weight.parameter_bank.shape == (64, 32, 75)
    (encoder,) = (
        layer
        for layer in pretrainer.encoder.modules()
        if isinstance(layer, TransformerEncoderLayer)
    )
    query = encoder.self_attention_model.projector.query_model.layers[0].model
    assert query.adaptive_behaviour.weight_model.parameter_bank.shape == (64, 32, 32)
    residual_type = WeightedResidualConfig().registry_owner()
    for generator in (weight.model, bias.model):
        assert len(generator.layers) == 5
        residuals = [
            layer.pipeline.residual.connection for layer in generator.layers[:-1]
        ]
        assert all(
            isinstance(residual, residual_type) and residual.raw_weight.shape == ()
            for residual in residuals
        )
        assert (
            sum(
                name.endswith(".raw_weight") for name, _ in generator.named_parameters()
            )
            == 4
        )

    images = torch.randn(2, 3, 32, 32)
    mask = pretrainer.spatial_mask(images, deterministic=True)
    assert mask.shape == (2, 1, 32, 32) and mask.dtype == torch.bool
    assert mask.flatten(1).sum(dim=1).tolist() == [512, 512]
    decoded_rows = []
    with decoder.register_forward_hook(
        lambda _module, _args, output: decoded_rows.append(output)
    ):
        predictions, _ = pretrainer.reconstruct(images, mask)
    assert predictions.shape == images.shape and predictions.isfinite().all()
    with torch.no_grad():
        first, _ = pretrainer.reconstruct(images[:1], mask[:1])
    torch.testing.assert_close(predictions[:1], first)

    flat_rows = torch.cat(decoded_rows)
    assert flat_rows.shape == (200, 75)
    patches = flat_rows.reshape(2, 10, 10, 3, 5, 5)
    overlap = torch.stack(
        (
            patches[:, 0, 0, :, 3, 3],
            patches[:, 0, 1, :, 3, 0],
            patches[:, 1, 0, :, 0, 3],
            patches[:, 1, 1, :, 0, 0],
        )
    ).mean(0)
    torch.testing.assert_close(predictions[:, :, 3, 3], overlap)
    torch.testing.assert_close(predictions[:, :, -1, -1], patches[:, -1, -1, :, -1, -1])

    loss = (predictions - images).abs().masked_select(mask).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for generator in (weight.model, bias.model):
        gradients = [p.grad for p in generator.parameters() if p.grad is not None]
        assert all(gradient.isfinite().all() for gradient in gradients)
        assert any(gradient.count_nonzero() for gradient in gradients)
    assert weight.parameter_bank.grad.isfinite().all()
    assert weight.parameter_bank.grad.count_nonzero()


@pytest.mark.parametrize(
    ("bias_mode", "has_static_bias"), [("STATIC", True), ("DISABLED", False)]
)
def test_mixer_patch_decoder_supports_static_bias_or_no_bias(
    bias_mode, has_static_bias
):
    package = model_package("mlp_mixer/linear")
    args = [
        *_TASK_ARGUMENT,
        *_DECODER_ARGUMENT,
        "--reconstruction-head-bias-option",
        bias_mode,
    ]
    config = package.build_configuration(
        dataset=Mnist,
        experiment_task=_TASK,
        config_overrides={
            **cli_values(package, args),
            "hidden_dim": 8,
            "image_patch_size": 14,
            "stack_num_layers": 1,
        },
    )
    model = package.build_model(config).eval()
    assert model.decoder.adaptive_behaviour.bias_model is None
    assert (model.decoder.bias_params is not None) is has_static_bias
    images = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        reconstructions = model(images)
    assert reconstructions.shape == images.shape and reconstructions.isfinite().all()


def test_flat_cli_saves_decoder_overrides_and_transfer_uses_only_the_backbone(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    models = []

    def stub_trainer(_experiment, _state, runtime, _started):
        models.append(runtime.model)
        return SimpleNamespace(callback_metrics={})

    monkeypatch.setattr(ExperimentBase, "_build_training_trainer", stub_trainer)
    monkeypatch.setattr(ExperimentBase, "_fit_and_test_training", lambda *_args: None)
    options = """
        --model-type linears --model linear --preset baseline --datasets mnist
        --hidden-dim 8 --stack-num-layers 1 --reconstruction-head-bank-size 3
        --reconstruction-head-matrix-scorer-depth 2 --reconstruction-head-bias-generator-depth 3
        --reconstruction-head-residual-option ADDITIVE --reconstruction-head-bias-option GENERATED
    """.split()
    assert run_experiment([*options, *_TASK_ARGUMENT, *_DECODER_ARGUMENT]) == 0

    (receipt,) = (tmp_path / "logs").rglob("result.json")
    params = json.loads(receipt.read_text())["params"]
    assert {
        key: value
        for key, value in params.items()
        if key.startswith("RECONSTRUCTION_HEAD_")
    } == {
        "RECONSTRUCTION_HEAD_OPTION": "ADAPTIVE_LINEAR",
        "RECONSTRUCTION_HEAD_BANK_SIZE": 3,
        "RECONSTRUCTION_HEAD_MATRIX_SCORER_DEPTH": 2,
        "RECONSTRUCTION_HEAD_BIAS_GENERATOR_DEPTH": 3,
        "RECONSTRUCTION_HEAD_RESIDUAL_OPTION": "ADDITIVE",
        "RECONSTRUCTION_HEAD_BIAS_OPTION": "GENERATED",
    }
    (pretrainer,) = models
    augmentation = pretrainer.decoder.adaptive_behaviour
    assert augmentation.weight_model.parameter_bank.shape == (3, 8, 784)
    assert len(augmentation.weight_model.model.layers) == 2
    assert len(augmentation.bias_model.model.layers) == 3
    assert isinstance(
        augmentation.weight_model.model.layers[0].pipeline.residual.connection,
        AdditiveResidualConfig().registry_owner(),
    )
    images = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        predictions = pretrainer.eval()(images)
    assert predictions.shape == images.shape and predictions.isfinite().all()

    package = model_package("linears/linear")
    options = {"hidden_dim": 8, "stack_num_layers": 1}
    default_config = package.build_configuration(
        dataset=Mnist, experiment_task=_TASK, config_overrides=options
    )
    assert isinstance(package.build_model(default_config).decoder, nn.Linear)
    saved_settings = package.runtime_defaults_spec.parse_overrides(params)
    config = package.build_configuration(dataset=Mnist, config_overrides=saved_settings)
    target = package.build_model(config)
    assert not hasattr(target, "decoder")
    assert not hasattr(config.experiment_config, "reconstruction_head_option")
    state = pretrainer.state_dict()
    assert set(state) == {
        f"encoder.{key}" for key in pretrainer.encoder.state_dict()
    } | {f"decoder.{key}" for key in pretrainer.decoder.state_dict()}
    replay_config = package.build_configuration(
        dataset=Mnist, experiment_task=_TASK, config_overrides=saved_settings
    )
    package.build_model(replay_config).load_state_dict(state, strict=True)
    checkpoint = {"state_dict": state}
    pretrainer.on_save_checkpoint(checkpoint)
    path = tmp_path / "adaptive.ckpt"
    torch.save(checkpoint, path)
    transfer_pretrained_backbone(path, target)
    for key, tensor in pretrainer.encoder.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], tensor)
