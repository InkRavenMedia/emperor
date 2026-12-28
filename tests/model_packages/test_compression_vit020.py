"""VIT-020 geometry on a small standalone recurrent ViT, using synthetic images."""

from contextlib import ExitStack
from copy import deepcopy

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderQueryOptions,
    SoftClusterCompressionConfig,
)
from emperor.datasets.image.classification import Cifar10
from emperor.layers import RecurrentCompressionConfig, RecurrentLayerConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from support.attention import build_attention_config, make_projection_model_config
from tests.model_packages.test_soft_moe_cli import cli_values


def _vit(**updates):
    package = model_package("vit/expert_linear_adaptive")
    settings = dict(
        batch_size=2,
        hidden_dim=32,
        image_patch_size=5,
        image_patch_stride=3,
        stack_num_layers=2,
        num_experts=4,
        top_k=2,
        attention_option="SelfAttentionConfig",
        cluster_flag=False,
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
    )
    arguments = []
    for key, value in (settings | updates).items():
        arguments.extend(["--" + key.replace("_", "-"), str(value)])
    config = package.build_configuration(
        dataset=Cifar10, config_overrides=cli_values(package, arguments)
    )
    assert config.sequence_length == 101
    assert isinstance(config.experiment_config.encoder_config, RecurrentLayerConfig)
    return package.build_model(config).eval()


def _forward_and_backward(model):
    images = torch.randn(2, 3, 32, 32, requires_grad=True)
    result = model(images)
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert torch.isfinite(images.grad).all() and images.grad.abs().sum() > 0


@pytest.mark.parametrize("method", ["SOFT_SLOT", "SOFT_CLUSTER"])
@pytest.mark.parametrize("decoder", [None, "CROSS_ATTENTION"], ids=["native", "cross"])
def test_standalone_vit_restores_both_encoders_before_each_recurrent_update(
    method, decoder
):
    torch.manual_seed(20)
    decode = (
        {} if decoder is None else {"recurrent_compression_decoder_option": decoder}
    )
    model = _vit(
        recurrent_compression_slots=32, recurrent_compression_option=method, **decode
    )
    step = model.transformer.step
    compression = step.compressor
    assert compression.option is CompressionOptions[method]
    if decoder is None:
        assert compression.decoder is None
    else:
        assert isinstance(compression.decoder.cfg, CrossAttentionDecoderConfig)

    encoder1, encoder2 = (layer.model for layer in step.block_model.layers)
    events = []
    restored = []

    def entering(module, args):
        assert args[0] is step.block_model
        if restored:
            assert args[1].hidden is restored[-1]
        events.append(("input", args[1].hidden.shape))

    def encoding(module, args):
        events.append((module, args[0].shape))

    def leaving(module, args, output):
        restored.append(output.hidden)
        events.append(("restored", output.hidden.shape))

    def updated(module, args, output):
        # With no outer residual or normalization the update consumes this exact tensor.
        assert output.hidden is restored[-1]
        events.append(("update", output.hidden.shape))

    with (
        compression.register_forward_pre_hook(entering),
        encoder1.register_forward_pre_hook(encoding),
        encoder2.register_forward_pre_hook(encoding),
        compression.register_forward_hook(leaving),
        step.register_forward_hook(updated),
    ):
        _forward_and_backward(model)
    assert (
        events
        == [
            ("input", (2, 101, 32)),
            (encoder1, (2, 32, 32)),
            (encoder2, (2, 32, 32)),
            ("restored", (2, 101, 32)),
            ("update", (2, 101, 32)),
        ]
        * 2
    )
    for parameter in compression.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all()
    for child in (compression.scorer, encoder1, encoder2, compression.decoder):
        if child is not None:
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in child.parameters()
            )


@pytest.mark.parametrize("concrete", [False, True], ids=["nested", "concrete"])
def test_vit_explicit_adaptive_scorer_and_independent_learned_queries_round_trip(
    concrete,
):
    torch.manual_seed(21)
    scorer = AdaptiveLinearLayerConfig(
        bias_flag=False,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=MatrixWeightsMixtureConfig(
                num_experts=3,
                model_config=make_projection_model_config(num_layers=2, hidden_dim=9),
            )
        ),
    )
    settings = dict(
        max_slots=32,
        scorer_config=scorer,
        decoder_config=CrossAttentionDecoderConfig(
            query_option=DecoderQueryOptions.LEARNED, max_positions=101, num_heads=4
        ),
    )
    template = (
        SoftClusterCompressionConfig(**settings)
        if concrete
        else RecurrentCompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER, **settings
        )
    )
    original = deepcopy(template)
    model = _vit(recurrent_compression_config=serialize_config_value(template))
    compression = model.transformer.step.compressor
    assert template == original
    assert compression.cfg.scorer_config == scorer
    assert compression.cfg.decoder_config == template.decoder_config
    bank = compression.scorer.model.adaptive_behaviour.weight_model.parameter_bank
    table = compression.decoder.query_embeddings.weight
    assert bank.shape == (3, 32, 32)
    assert table.shape == (101, 32)
    _forward_and_backward(model)
    for tensor in (bank, table):
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


def test_nested_vit_compresses_recurrent_stack_and_each_encoder_separately():
    torch.manual_seed(22)
    # This decoder is sequence-first inside a batch-first image encoder.
    writer_config = build_attention_config(
        batch_size=2,
        num_heads=4,
        embedding_dim=32,
        target_sequence_length=16,
        source_sequence_length=8,
        batch_first_flag=False,
    )
    inner = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        max_slots=8,
        decoder_config=CrossAttentionDecoderConfig(attention_config=writer_config),
    )
    model = _vit(
        recurrent_compression_option="LATENT_RESAMPLER",
        recurrent_compression_slots=32,
        stack_compression_option="LOCAL_POOL",
        stack_compression_slots=16,
        layer_compression_config=serialize_config_value(inner),
    )
    step = model.transformer.step
    stack = step.block_model
    first, second = stack.layers
    compressors = {
        step.compressor: "recurrent",
        stack.compressor: "stack",
        first.compressor: "first",
        second.compressor: "second",
    }
    trace = []

    def entering(module, args):
        trace.append((compressors[module], "input", args[1].hidden.size(1)))

    def leaving(module, args, output):
        trace.append((compressors[module], "restored", output.hidden.size(1)))

    def encoding(module, args):
        trace.append(("encoder", "input", args[0].size(1)))

    def writing(module, args):
        assert args[0].shape == (16, 2, 32)
        assert args[1].shape == (8, 2, 32)
        trace.append(("decoder", "queries", args[0].size(0)))

    with ExitStack() as hooks:
        for module in compressors:
            hooks.enter_context(module.register_forward_pre_hook(entering))
            hooks.enter_context(module.register_forward_hook(leaving))
        for layer in stack.layers:
            hooks.enter_context(layer.model.register_forward_pre_hook(encoding))
            attention = layer.compressor.decoder.attention.model
            hooks.enter_context(attention.register_forward_pre_hook(writing))
        _forward_and_backward(model)
    assert (
        trace
        == [
            ("recurrent", "input", 101),
            ("stack", "input", 32),
            ("first", "input", 16),
            ("encoder", "input", 8),
            ("decoder", "queries", 16),
            ("first", "restored", 16),
            ("second", "input", 16),
            ("encoder", "input", 8),
            ("decoder", "queries", 16),
            ("second", "restored", 16),
            ("stack", "restored", 32),
            ("recurrent", "restored", 101),
        ]
        * 2
    )
    assert step.compressor.latents.grad.abs().sum() > 0
    for layer in stack.layers:
        writer = layer.compressor.decoder
        assert isinstance(writer.cfg, CrossAttentionDecoderConfig)
        assert writer.cfg.attention_config == writer_config
        assert any(p.grad.abs().sum() > 0 for p in writer.parameters())
