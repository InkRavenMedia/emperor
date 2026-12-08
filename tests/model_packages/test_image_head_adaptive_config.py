import json

import pytest
import torch
from torch import nn

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    LinearDecayConfig,
    OuterProductDynamicWeightConfig,
    WeightNormalizationOptions,
)
from emperor.datasets.image.classification import Cifar10
from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import ImageHeadOptions
from models.catalog import model_package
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
