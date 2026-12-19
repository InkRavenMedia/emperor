"""Opt-in preservation of processed image slots across Model Package boundaries."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from emperor.augmentations.adaptive_parameters import GeneratorDynamicBiasConfig
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    RestorationOptions,
)
from emperor.layers import ActivationOptions, RecurrentCompressionConfig
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerEncoderLayerState
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_compression import _reference
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
def test_image_cli_resolves_independent_restoration_lengths_in_execution_order(name):
    package = model_package(name)
    arguments = [
        "--cluster-flag",
        "true",
        "--cluster-nucleus-compression-flag",
        "true",
        "--recurrent-flag",
        "true",
        "--stack-compression-option",
        "TOKEN_MIXER",
        "--stack-num-layers",
        "1",
    ]
    for prefix, slots in (
        ("cluster-nucleus", 5),
        ("recurrent", 4),
        ("stack", 3),
        ("layer", 2),
    ):
        arguments.extend(
            [
                f"--{prefix}-compression-slots",
                str(slots),
                f"--{prefix}-compression-restoration-option",
                "PRESERVE_AND_APPEND",
                f"--{prefix}-compression-generator-gate-flag",
                "true" if slots % 2 else "false",
            ]
        )
    config = package.build_configuration(
        config_overrides=cli_values(package, arguments)
    )
    neuron = config.experiment_config.encoder_config.neuron_config
    recurrent = neuron.nucleus_config.model_config
    stack = recurrent.block_config
    specs = [
        neuron.sequence_compression_config,
        recurrent.compression_config,
        stack.compression_config,
        stack.layer_config.compression_config,
    ]
    assert [spec.sequence_length for spec in specs] == [config.sequence_length, 5, 4, 3]
    assert [spec.generator_gate_flag for spec in specs] == [True, False, True, False]
    assert all(
        spec.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        for spec in specs
    )
    output = package.build_model(config).eval()(torch.randn(2, 1, 28, 28))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 10)


@pytest.mark.parametrize("method", ["SOFT_SLOT", "TOKEN_MIXER"])
def test_reference_append_inherits_the_adaptive_generator_independently(method):
    settings = dict(
        cluster_nucleus_compression_option="SOFT_SLOT",
        recurrent_compression_option=method,
    )
    control = _reference(**settings).experiment_config.encoder_config.neuron_config
    experiment = _reference(
        **settings,
        recurrent_compression_restoration_option="PRESERVE_AND_APPEND",
        recurrent_compression_generator_gate_flag=True,
        recurrent_compression_share_parameters_flag=True,
    )
    neuron = experiment.experiment_config.encoder_config.neuron_config
    assert neuron.sequence_compression_config == control.sequence_compression_config
    baseline = control.nucleus_config.model_config.compression_config
    inner = neuron.nucleus_config.model_config.compression_config
    assert inner.compression_model_config == baseline.compression_model_config
    assert inner.decompression_model_config is None
    assert inner.sequence_length == 32 and inner.max_slots == 12
    generator = inner.generator_model_config
    assert generator is not None
    assert generator.num_layers == 2 and generator.hidden_dim == 32
    assert generator.layer_config.activation is ActivationOptions.GELU
    projection = generator.layer_config.layer_model_config
    augmentation = projection.adaptive_augmentation_config
    assert augmentation.weight_config.num_experts == 32
    assert isinstance(augmentation.bias_config, GeneratorDynamicBiasConfig)
    assert augmentation.grouping_config is None


@pytest.mark.parametrize("method", ["SOFT_SLOT", "TOKEN_MIXER"])
def test_full_slot_count_skips_generator_and_gate_for_adaptive_packages(method):
    config = _reference(
        recurrent_compression_option=method,
        recurrent_compression_slots=32,
        recurrent_compression_restoration_option="PRESERVE_AND_APPEND",
        recurrent_compression_generator_gate_flag=True,
    )
    neuron = config.experiment_config.encoder_config.neuron_config
    spec = neuron.nucleus_config.model_config.resolve_compression_config()
    assert spec.sequence_length == spec.max_slots == 32
    assert spec.generator_model_config is None
    compressed = spec.build(CompressionConfig(input_dim=32))
    assert compressed.generator_model is compressed.generator_gate is None


def test_serialized_generator_template_round_trips_and_conflicts_are_rejected():
    package = model_package("vit/linear")
    template = RecurrentCompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        max_slots=3,
        restoration_option=RestorationOptions.PRESERVE_AND_APPEND,
        generator_model_config=LinearLayerConfig(bias_flag=False),
        generator_gate_flag=True,
    )
    arguments = [
        "--recurrent-flag",
        "true",
        "--recurrent-compression-config",
        serialize_config_value(template),
    ]
    values = cli_values(package, arguments)
    assert values["recurrent_compression_config"] == template
    config = package.build_configuration(config_overrides=values)
    resolved = config.experiment_config.encoder_config.compression_config
    assert resolved.sequence_length == config.sequence_length
    assert resolved.generator_model_config == template.generator_model_config
    assert template.sequence_length is None
    for key, override in (
        ("recurrent_compression_restoration_option", RestorationOptions.DECOMPRESS),
        ("recurrent_compression_generator_gate_flag", False),
    ):
        with pytest.raises(ValueError, match="conflicts"):
            package.build_configuration(config_overrides=values | {key: override})


@pytest.mark.parametrize(
    "name, overrides, message",
    [
        ("linears/linear", {}, "SEQUENCE"),
        ("bert/linear", {}, "fixed-length image"),
        ("gpt/linear", {}, "fixed-length image"),
        ("transformer/linear", {}, "fixed-length image"),
        ("vit/linear", {"max_slots": 10000}, "slots"),
        ("vit/linear", {"sequence_length": 1}, "must match"),
        ("vit/linear", {"sequence_length": 50.0}, "must match"),
        (
            "vit/linear",
            {
                "restoration_option": RestorationOptions.DECOMPRESS,
                "generator_gate_flag": True,
            },
            "PRESERVE_AND_APPEND",
        ),
        (
            "vit/linear",
            {
                "option": CompressionOptions.TOKEN_MIXER,
                "decompression_model_config": LinearLayerConfig(),
            },
            "decompression_model_config",
        ),
    ],
)
def test_invalid_restoration_templates_fail_during_model_configuration(
    name, overrides, message
):
    settings = (
        dict(max_slots=3, restoration_option=RestorationOptions.PRESERVE_AND_APPEND)
        | overrides
    )
    package = model_package(name)
    with pytest.raises(ValueError, match=message):
        package.build_configuration(
            config_overrides={"stack_compression_config": CompressionConfig(**settings)}
        )


@pytest.mark.parametrize("prefix", ["cluster_nucleus", "recurrent", "layer"])
def test_masked_word_mixer_rejects_append(prefix):
    from tests.model_packages.test_mlp_mixer_masked_words import configuration

    flags = (
        {"cluster_flag": True, "cluster_nucleus_compression_flag": True}
        if prefix == "cluster_nucleus"
        else {}
    )
    with pytest.raises(ValueError, match="fixed-length image"):
        configuration(
            **flags,
            **{
                f"{prefix}_compression_slots": 2,
                f"{prefix}_compression_restoration_option": "PRESERVE_AND_APPEND",
            },
        )


@pytest.mark.parametrize("prefix", ["cluster_nucleus", "recurrent", "stack", "layer"])
def test_fixed_image_restoration_rejects_sequence_expansion(prefix):
    package = model_package("vit/linear")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "sequence_expansion_flag": True,
            "sequence_expansion_max_new_tokens": 2,
            "sequence_expansion_model_option": "LINEAR",
            "sequence_expansion_model_bias_flag": True,
            "cluster_flag": prefix == "cluster_nucleus",
            "cluster_nucleus_compression_flag": prefix == "cluster_nucleus",
            "recurrent_flag": prefix == "recurrent",
            f"{prefix}_compression_slots": 2,
            f"{prefix}_compression_restoration_option": "PRESERVE_AND_APPEND",
        }
    )
    with pytest.raises(ValueError, match="sequence expansion"):
        package.build_configuration(config_overrides=values)


def test_vit_019_inner_generator_preserves_processed_slots_on_six_transitions():
    path = Path(__file__).parent / "fixtures/vit_019_preserve_and_append.json"
    config = _reference(**json.loads(path.read_text()))
    cluster = config.experiment_config.encoder_config
    assert cluster.learning_config is None and config.objective.value == "both"
    template = cluster.neuron_config
    terminal = replace(
        template.terminal_config,
        x_axis_position=1,
        y_axis_position=1,
        z_axis_position=1,
    )
    neuron = replace(template, terminal_config=terminal).build().eval()
    outer = neuron.sequence_compressor
    step = neuron.nucleus.model.step
    inner = step.compressor
    assert outer.option is inner.option is CompressionOptions.SOFT_SLOT
    assert outer.restoration_option is RestorationOptions.DECOMPRESS
    assert outer.generator_model is outer.generator_gate is None
    assert inner.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
    assert inner.generator_gate.item() == pytest.approx(0.01)
    assert [(layer.input_dim, layer.output_dim) for layer in inner.generator_model] == [
        (12, 32),
        (32, 20),
    ]

    processed, restored = [], []

    def observe_block(module, args, output):
        processed.append(output.hidden.detach().clone())

    def observe_inner(module, args, output):
        restored.append(output.hidden.detach().clone())

    images = torch.randn(2, 101, 32, requires_grad=True)
    with (
        step.block_model.register_forward_hook(observe_block),
        inner.register_forward_hook(observe_inner),
    ):
        output = neuron(TransformerEncoderLayerState(hidden=images))
    assert output.hidden.shape == images.shape
    assert len(processed) == len(restored) == 6
    for slots, result in zip(processed, restored, strict=True):
        assert slots.shape == (2, 12, 32) and result.shape == (2, 32, 32)
        torch.testing.assert_close(result[:, :12], slots, rtol=0, atol=0)
    objective = output.hidden.square().mean()
    if output.loss is not None:
        objective = objective + output.loss.sum()
    objective.backward()
    banks = [
        p
        for k, p in inner.generator_model.named_parameters()
        if k.endswith("parameter_bank")
    ]
    assert len(banks) == 2 and all(bank.size(0) == 32 for bank in banks)
    for parameter in (images, inner.generator_gate, *banks):
        assert parameter.grad is not None and parameter.grad.isfinite().all()
        assert parameter.grad.count_nonzero()
