import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    LinearDecayConfig,
    OuterProductDynamicWeightConfig,
    WeightNormalizationOptions,
)
from emperor.datasets.image.classification import Cifar10, MixedImageClassification
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import (
    ImageHeadOptions,
    MaskedImageModelConfig,
    MixedImageClassifierConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.runs.experiment import ExperimentBase
from models.catalog import model_package
from models.inspection_cli import run_inspection
from models.project_cli.main import run_experiment
from tests.model_packages.test_soft_moe_cli import cli_values

_RECONSTRUCTION_ARGUMENTS = """
    --experiment-task masked-image-pretraining --reconstruction-head-option ADAPTIVE_LINEAR
    --hidden-dim 8 --image-patch-size 16 --attn-num-heads 2 --stack-num-layers 1
""".split()


def _adaptive_config(scope: str, chunk_size: int) -> dict:
    return {
        "type": "AdaptiveParameterAugmentationConfig",
        "weight_config": {
            "type": "OuterProductDynamicWeightConfig",
            "generator_depth": 2,
            "share_generator_flag": False,
            "normalization_config": {
                "type": "WeightNormalizationConfig",
                "normalization_option": "WeightNormalizationOptions.SOFTSIGN",
                "normalization_position_option": (
                    "WeightNormalizationPositionOptions.AFTER_OUTER_PRODUCT"
                ),
                "normalization_learnable_scale_flag": False,
            },
            "decay_config": {
                "type": "LinearDecayConfig",
                "decay_rate": 0.01,
                "decay_warmup_batches": 0,
            },
        },
        "bias_config": {"type": "GeneratorDynamicBiasConfig"},
        "grouping_config": {
            "type": "MeanGroupingConfig",
            "scope": f"AdaptiveParameterGroupingScopeOptions.{scope}",
            "chunk_size": chunk_size,
        },
        "model_config": {
            "type": "LayerStackConfig",
            "num_layers": 2,
            "hidden_dim": 8,
            "apply_output_postprocessing_flag": False,
            "last_layer_bias_option": "LastLayerBiasOptions.DEFAULT",
            "layer_config": {
                "type": "LayerConfig",
                "activation": "ActivationOptions.GELU",
                "dropout_probability": 0.0,
                "layer_norm_position": "LayerNormPositionOptions.DISABLED",
                "layer_model_config": {"type": "LinearLayerConfig", "bias_flag": True},
            },
        },
    }


def _assert_finite_generator_gradients(head):
    weight = head.adaptive_behaviour.weight_model
    bias = head.adaptive_behaviour.bias_model
    assert isinstance(weight.cfg, OuterProductDynamicWeightConfig)
    assert (weight.input_dim, weight.output_dim) == (head.input_dim, head.output_dim)
    assert (
        weight.normalization_config.normalization_option
        is WeightNormalizationOptions.SOFTSIGN
    )
    assert isinstance(weight.cfg.decay_config, LinearDecayConfig)
    assert weight.cfg.decay_config.decay_rate == 0.01
    assert len(bias.model.layers) == 2
    for generator in (weight.input_model, weight.output_model, bias.model):
        gradients = [p.grad for p in generator.parameters() if p.grad is not None]
        assert all(gradient.isfinite().all() for gradient in gradients)
        assert any(gradient.count_nonzero() for gradient in gradients)


def test_native_reconstruction_groups_patches_within_each_image():
    torch.manual_seed(29)
    package = model_package("vit/linear")
    overrides = cli_values(
        package,
        [
            *_RECONSTRUCTION_ARGUMENTS,
            "--reconstruction-head-adaptive-config",
            json.dumps(_adaptive_config("SEQUENCE", 3)),
        ],
    )
    config = package.build_configuration(
        dataset=Cifar10,
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
        config_overrides=overrides,
    )
    pretrainer = package.build_model(config).eval()
    head = pretrainer.decoder
    assert (head.input_dim, head.output_dim) == (8, 768)
    grouping = head.adaptive_behaviour.grouping_config
    assert grouping.scope is AdaptiveParameterGroupingScopeOptions.SEQUENCE
    assert grouping.sequence_length == 4
    assert grouping.input_order is AdaptiveParameterInputOrderOptions.BATCH_FIRST

    images = torch.randn(2, 3, 32, 32)
    mask = pretrainer.spatial_mask(images, deterministic=True)
    contexts = []
    with head.adaptive_behaviour.weight_model.register_forward_pre_hook(
        lambda _module, args: contexts.append(args[1].detach())
    ):
        reconstructed, _ = pretrainer.reconstruct(images, mask)
    assert len(contexts) == 1 and contexts[0].shape == (4, 8)
    with torch.no_grad():
        reconstructed_one, _ = pretrainer.reconstruct(images[:1], mask[:1])
    torch.testing.assert_close(reconstructed[0], reconstructed_one[0])
    assert reconstructed.shape == images.shape
    assert reconstructed.isfinite().all()
    (reconstructed - images).masked_select(mask).abs().mean().backward()
    _assert_finite_generator_gradients(head)

    plain = package.build_configuration(
        dataset=Cifar10,
        experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
        config_overrides={
            **overrides,
            "reconstruction_head_option": ImageHeadOptions.LINEAR,
        },
    )
    assert isinstance(package.build_model(plain).decoder, nn.Linear)


@pytest.mark.parametrize(
    ("scope", "sequence_length", "error"),
    [
        ("ROWS", None, "SEQUENCE scope per image"),
        ("SEQUENCE", 8, "uses 4 rows per image"),
    ],
)
def test_native_reconstruction_rejects_grouping_that_could_mix_images(
    scope, sequence_length, error
):
    package = model_package("vit/linear")
    config = _adaptive_config(scope, 3)
    config["grouping_config"]["sequence_length"] = sequence_length
    overrides = cli_values(
        package,
        [
            *_RECONSTRUCTION_ARGUMENTS,
            "--reconstruction-head-adaptive-config",
            json.dumps(config),
        ],
    )
    with pytest.raises(ValueError, match=error):
        configuration = package.build_configuration(
            dataset=Cifar10,
            experiment_task=ExperimentTask.MASKED_IMAGE_PRETRAINING,
            config_overrides=overrides,
        )
        package.build_model(configuration)


def test_native_mixed_head_uses_config_through_inspection_cli_and_saved_replay(
    capsys, monkeypatch, tmp_path
):
    torch.manual_seed(29)
    payload = _adaptive_config("ROWS", 2)
    args = """
        --model-type vit --model expert_linear_adaptive --preset baseline
        --experiment-task mixed-image-classification --datasets mixed-image-classification
        --hidden-dim 8 --attn-num-heads 2 --image-patch-size 16 --stack-num-layers 1
        --mixed-image-sources mnist,cifar10 --mixed-image-head-option ADAPTIVE_LINEAR
        --mixed-image-head-bias-generator-depth 1
    """.split()
    args += ["--mixed-image-head-adaptive-config", json.dumps(payload)]
    assert run_inspection([*args, "--format", "json"]) == 0
    graph = json.loads(capsys.readouterr().out)
    nodes = {node["path"]: node["typeName"] for node in graph["nodes"]}
    assert (
        nodes["encoder.output.adaptive_behaviour.weight_model"]
        == "OuterProductDynamicWeight"
    )
    assert (
        nodes["encoder.output.adaptive_behaviour.bias_model"] == "GeneratorDynamicBias"
    )
    assert nodes["encoder.output.adaptive_behaviour.grouper"] == "MeanGrouper"

    monkeypatch.chdir(tmp_path)
    models = []

    def stub_trainer(_experiment, _state, runtime, _started):
        models.append(runtime.model)
        return SimpleNamespace(callback_metrics={})

    monkeypatch.setattr(ExperimentBase, "_build_training_trainer", stub_trainer)
    monkeypatch.setattr(ExperimentBase, "_fit_and_test_training", lambda *_args: None)
    assert run_experiment(args) == 0

    (receipt,) = (tmp_path / "logs").rglob("result.json")
    params = json.loads(receipt.read_text())["params"]
    assert json.loads(params["MIXED_IMAGE_HEAD_ADAPTIVE_CONFIG"]) == payload
    (model,) = models
    head = model.encoder.output
    assert (head.input_dim, head.output_dim) == (8, 12)
    assert (
        head.adaptive_behaviour.grouping_config.scope
        is AdaptiveParameterGroupingScopeOptions.ROWS
    )
    contexts = []
    with head.adaptive_behaviour.weight_model.register_forward_pre_hook(
        lambda _module, args: contexts.append(args[1].detach())
    ):
        output = model.eval()(torch.randn(3, 3, 32, 32))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (3, 12) and logits.isfinite().all()
    assert len(contexts) == 1 and contexts[0].shape == (2, 8)
    loss = cross_entropy(logits[:, :2], torch.tensor([0, 1, 0])) + cross_entropy(
        logits[:, 2:], torch.tensor([2, 7, 4])
    )
    loss.backward()
    _assert_finite_generator_gradients(head)

    package = model_package("vit/expert_linear_adaptive")
    restored = package.build_configuration(
        dataset=MixedImageClassification,
        config_overrides=package.runtime_defaults_spec.parse_overrides(params),
    )
    package.build_model(restored).load_state_dict(model.state_dict(), strict=True)


def test_head_options_delegate_after_linear_fast_path(monkeypatch):
    visits = []

    class Validator(ImageHeadOptions.VALIDATOR):
        @staticmethod
        def validate_adaptive_config(adaptive) -> None:
            visits.append(adaptive)
            raise ValueError("adaptive sentinel")

    assert ImageHeadOptions.names() == ["LINEAR", "ADAPTIVE_LINEAR"]
    monkeypatch.setattr(ImageHeadOptions, "VALIDATOR", Validator)
    linear = LinearLayerConfig(input_dim=2, output_dim=3)
    assert ImageHeadOptions.LINEAR.build_projection(linear, None) is linear
    assert visits == []
    with pytest.raises(ValueError, match="adaptive sentinel"):
        ImageHeadOptions.ADAPTIVE_LINEAR.build_projection(linear, None)
    assert visits == [None]


def test_image_config_delegates_keep_subclass_dispatch():
    events = []

    class MixedValidator(MixedImageClassifierConfig.VALIDATOR):
        @staticmethod
        def validate_bank_size(num_experts) -> None:
            events.append(("bank", num_experts))

        @staticmethod
        def validate_scorer_depth(num_layers) -> None:
            events.append(("scorer", num_layers))

    class MixedConfig(MixedImageClassifierConfig):
        VALIDATOR = MixedValidator

    class MaskedValidator(MaskedImageModelConfig.VALIDATOR):
        @staticmethod
        def validate_patch_reconstruction(config, output_dim) -> None:
            events.append(("patch", config, output_dim))

    class MaskedConfig(MaskedImageModelConfig):
        VALIDATOR = MaskedValidator

    assert MixedConfig.validate_bank_size(2) is None
    assert MixedConfig.validate_scorer_depth(3) is None
    masked = MaskedConfig()
    assert masked.validate_patch_reconstruction(output_dim=1) is None
    assert events == [("bank", 2), ("scorer", 3), ("patch", masked, 1)]
