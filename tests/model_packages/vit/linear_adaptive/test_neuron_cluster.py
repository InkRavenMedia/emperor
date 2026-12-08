import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    GeneratorDynamicBiasConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.layers import ActivationOptions, MirroredLayerStack
from emperor.neuron import NeuronCluster
from emperor.transformer import TransformerEncoderLayer
from model_runtime.inspection.errors import InspectionError
from model_runtime.inspection.materialization import materialize_inspection
from model_runtime.inspection.records import InspectionRequest
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values

PACKAGE = model_package("vit/linear_adaptive")
SMALL = {"image_patch_size": 14, "stack_num_layers": 1}
ADAPTIVE_FEED_FORWARD = """
    --soft-moe-flag false --hidden-dim 32 --attn-num-heads 4
    --ff-num-layers 1 --ff-stack-hidden-dim 32 --ff-stack-activation GELU
    --ff-stack-apply-output-postprocessing-flag false
    --weight-option-flag true --weight-option MatrixWeightsMixtureConfig
    --weight-mixture-num-experts 48
    --bias-option-flag true --bias-option GeneratorDynamicBiasConfig
""".split()


def inspect(overrides, *, task="image-classification"):
    return materialize_inspection(
        PACKAGE,
        InspectionRequest(
            preset="baseline",
            dataset="mnist",
            experiment_task=task,
            overrides={**SMALL, **overrides},
        ),
    ).model


def test_cluster_defaults_off_and_preserves_unclustered_model():
    assert PACKAGE.runtime_defaults_spec.current_value("CLUSTER_FLAG") is False
    baseline = inspect({}).eval()
    disabled = inspect(cli_values(PACKAGE, ["--cluster-flag", "false"])).eval()
    assert not any(isinstance(module, NeuronCluster) for module in disabled.modules())
    disabled.load_state_dict(baseline.state_dict(), strict=True)

    images = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        torch.testing.assert_close(disabled(images), baseline(images))


def test_cluster_inspection_checks_capacity_only_when_enabled():
    axes = {
        "cluster_x_axis_total_neurons": 65,
        "cluster_y_axis_total_neurons": 65,
        "cluster_z_axis_total_neurons": 1,
        "cluster_initial_x_axis_total_neurons": 1,
        "cluster_initial_y_axis_total_neurons": 1,
        "cluster_initial_z_axis_total_neurons": 1,
    }
    model = inspect({**axes, "cluster_flag": False})
    assert not isinstance(model.transformer, NeuronCluster)
    with pytest.raises(InspectionError, match="neuron capacity"):
        inspect({**axes, "cluster_flag": True})


def test_cluster_inspection_builds_independent_adaptive_feedforward_blocks():
    options = cli_values(
        PACKAGE,
        [
            *ADAPTIVE_FEED_FORWARD,
            *"""
                --cluster-flag true --cluster-routing-mode LEARNED
                --cluster-x-axis-total-neurons 7 --cluster-initial-x-axis-total-neurons 7
                --cluster-y-axis-total-neurons 7 --cluster-initial-y-axis-total-neurons 7
                --cluster-z-axis-total-neurons 1 --cluster-initial-z-axis-total-neurons 1
                --cluster-terminal-top-k 2 --cluster-adaptive-router-flag true
                --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 32
                --recurrent-flag true --recurrent-composition-option TinyRecursiveModelRecurrentConfig
                --recurrent-compression-slots 12
            """.split(),
        ],
    )
    model = inspect(options)
    (cluster,) = (
        module for module in model.modules() if isinstance(module, NeuronCluster)
    )
    assert len(cluster.cluster) == 49
    assert cluster.entry_sampler.sampler_config.top_k == 2
    router = cluster.entry_sampler.router.model.layers[0].model
    assert router.adaptive_behaviour.weight_model.parameter_bank.shape == (48, 32, 49)
    for neuron in cluster.cluster.values():
        assert neuron.sequence_compressor.max_slots == 32
        assert neuron.nucleus.model.step.compressor.max_slots == 12
        assert neuron.terminal.sampler.sampler_config.top_k == 2

    adaptive_linear = AdaptiveLinearLayerConfig().registry_owner()
    generated_bias = GeneratorDynamicBiasConfig().registry_owner()
    matrix_mixture = MatrixWeightsMixtureConfig().registry_owner()
    encoders = [
        module
        for module in cluster.modules()
        if isinstance(module, TransformerEncoderLayer)
    ]
    assert len(encoders) == 49
    banks = []
    for encoder in encoders:
        feed_forward = encoder.feed_forward_model
        assert not feed_forward.uses_soft_moe
        assert isinstance(feed_forward.model, MirroredLayerStack)
        up, down = feed_forward.model.layers
        assert up.cfg.activation is ActivationOptions.GELU
        assert down.cfg.activation is ActivationOptions.DISABLED
        assert encoder.self_attention_model.cfg.num_heads == 4
        projector = encoder.self_attention_model.projector
        for projection in (
            up.model,
            down.model,
            projector.query_model.layers[0].model,
            projector.key_model.layers[0].model,
            projector.value_model.layers[0].model,
        ):
            assert isinstance(projection, adaptive_linear)
            assert (projection.input_dim, projection.output_dim) == (32, 32)
            assert isinstance(projection.adaptive_behaviour.bias_model, generated_bias)
            weight_model = projection.adaptive_behaviour.weight_model
            assert isinstance(weight_model, matrix_mixture)
            assert weight_model.parameter_bank.shape == (48, 32, 32)
            banks.append(weight_model.parameter_bank)
    assert len({bank.data_ptr() for bank in banks}) == len(banks)


def test_clustered_masked_image_reconstruction_backpropagates_through_feedforward():
    options = cli_values(
        PACKAGE,
        [
            *ADAPTIVE_FEED_FORWARD,
            *"""
                --cluster-flag true --cluster-x-axis-total-neurons 1
                --ff-grouping-method SumGroupingConfig --ff-grouping-scope SEQUENCE
                --ff-grouping-input-order BATCH_FIRST --ff-grouping-sequence-length 5
                --ff-chunk-size 3
            """.split(),
        ],
    )
    model = inspect(options, task="masked-image-pretraining").train()
    (encoder,) = (
        module
        for module in model.modules()
        if isinstance(module, TransformerEncoderLayer)
    )
    images = torch.randn(2, 1, 28, 28)
    mask = model.spatial_mask(images, deterministic=True)
    reconstructed, _ = model.reconstruct(images, mask)
    assert reconstructed.shape == images.shape
    loss = (reconstructed - images).masked_select(mask).abs().mean()
    assert torch.isfinite(loss)
    loss.backward()

    for layer in encoder.feed_forward_model.model.layers:
        augmentation = layer.model.adaptive_behaviour
        bank = augmentation.weight_model.parameter_bank
        assert bank.grad is not None
        assert torch.isfinite(bank.grad).all()
        assert bank.grad.abs().sum() > 0
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in augmentation.bias_model.parameters()
        )
