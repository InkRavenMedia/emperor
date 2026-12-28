"""The config class selects both halves of a compression boundary."""

from copy import deepcopy
from dataclasses import fields, replace

import pytest
import torch

from emperor import compression
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    PatchLayoutConfig,
    SoftClusterConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from support.layers import linear_stack_config


class Transform(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, state):
        self.inputs.append(state.hidden.detach().clone())
        return replace(state, hidden=state.hidden.sin() + 0.3 * state.hidden)


def _forward_and_backward(module, values):
    block = Transform()
    x = values.detach().clone().requires_grad_()
    restored = module(block, LayerState(x)).hidden
    assert restored.shape == values.shape
    assert block.inputs and all(0 < t.size(1) <= 3 for t in block.inputs)
    restored.square().sum().backward()
    return block.inputs, restored, x.grad, [p.grad for p in module.parameters()]


@pytest.mark.parametrize("method", tuple(CompressionOptions))
@pytest.mark.parametrize("decoder", (None, *DecoderOptions))
def test_config_class_selects_the_pair_and_preserves_checkpoints(method, decoder):
    name = method.name.title().replace("_", "")
    config_type = getattr(compression, f"{name}CompressionConfig")
    common = dict(max_slots=3, decoder_option=decoder)
    if method is CompressionOptions.TOKEN_MIXER:
        common["sequence_length"] = 7
    if method is CompressionOptions.SUPER_TOKEN:
        common["patch_layout"] = PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1)
    template = config_type(**common)
    assert isinstance(template, CompressionConfig)
    assert template.option is method
    assert not {"method_config", "option"} & {
        f.name for f in fields(template) if f.init
    }
    legacy = CompressionConfig(option=method, input_dim=4, **common)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(774)
        expected = legacy.build().double().eval()
        rng = torch.random.get_rng_state()
        torch.manual_seed(774)
        actual = template.build(CompressionConfig(input_dim=4)).double().eval()
        assert torch.equal(rng, torch.random.get_rng_state())
        assert type(actual) is template.registry_owner() is type(expected)
        assert type(actual.cfg) is config_type
        assert type(actual).__name__ == f"{name}Compression"
        assert template.input_dim is None
        torch.testing.assert_close(
            actual.state_dict(), expected.state_dict(), rtol=0, atol=0
        )
        actual.load_state_dict(expected.state_dict(), strict=True)
        values = torch.randn(2, 7, 4, dtype=torch.double)
        torch.testing.assert_close(
            _forward_and_backward(actual, values),
            _forward_and_backward(expected, values),
            rtol=0,
            atol=0,
        )


def test_method_settings_can_select_a_pair_in_a_shared_template():
    template = CompressionConfig(
        input_dim=4, max_slots=2, method_config=SoftClusterConfig(temperature=0.7)
    )
    model = template.build()
    assert model.option is CompressionOptions.SOFT_CLUSTER
    assert model.temperature == 0.7
    assert model.use_native_decoder
    assert template.option is None

    changed = replace(template, method_config=compression.DynamicChunkConfig())
    assert changed.compressed_length(7) is None
    assert changed.build().option is CompressionOptions.DYNAMIC_CHUNK
    template.method_config = compression.SpectralConfig()
    assert template.build().option is CompressionOptions.SPECTRAL
    assert (
        template.build(CompressionConfig(method_config=SoftClusterConfig())).option
        is CompressionOptions.SOFT_CLUSTER
    )


def test_method_settings_cannot_override_an_explicitly_selected_pair():
    template = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER, input_dim=4, max_slots=3
    )
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="method_config is incompatible"):
        template.build(
            CompressionConfig(method_config=compression.OptimalTransportConfig())
        )
    assert torch.equal(before, torch.random.get_rng_state())


def test_only_compatible_method_fields_are_settable():
    template = compression.LocalPoolCompressionConfig(max_slots=3)
    with pytest.raises(ValueError, match="method"):
        template.option = CompressionOptions.SOFT_CLUSTER
    with pytest.raises(ValueError, match="method_config"):
        template.method_config = SoftClusterConfig()
    with pytest.raises(ValueError, match="scorer_config"):
        template.scorer_config = LinearLayerConfig()
    with pytest.raises(ValueError, match="compression_model_config"):
        template.compression_model_config = LinearLayerConfig()
    assert template == compression.LocalPoolCompressionConfig(max_slots=3)


def test_manually_selected_owner_cannot_build_a_different_pair():
    owner = compression.SoftClusterCompressionConfig().registry_owner()
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="OptimalTransportCompression"):
        owner(compression.OptimalTransportCompressionConfig(input_dim=4, max_slots=3))
    assert torch.equal(before, torch.random.get_rng_state())


def test_direct_constructor_and_update_cannot_drop_concrete_fields():
    template = CompressionConfig(input_dim=4, max_slots=3)
    leaf = compression.SoftClusterCompressionConfig(temperature=0.125)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="method"):
        leaf.registry_owner()(template, leaf)
    with pytest.raises(ValueError, match="method"):
        template.update(leaf)
    assert torch.equal(before, torch.random.get_rng_state())
    assert template == CompressionConfig(input_dim=4, max_slots=3)


def test_incompatible_updates_leave_the_template_unchanged():
    template = compression.LocalPoolCompressionConfig(
        input_dim=4, max_slots=3, interpolation_flag=True
    )
    original = deepcopy(template)
    for update in (
        compression.SoftClusterCompressionConfig(input_dim=5, max_slots=2),
        CompressionConfig(input_dim=6, scorer_config=LinearLayerConfig()),
        CompressionConfig(input_dim=7, method_config=SoftClusterConfig()),
    ):
        with pytest.raises(ValueError):
            template.update(update)
        assert template == original
    assert (
        template.update(
            compression.LocalPoolCompressionConfig(interpolation_flag=False)
        )
        is template
    )
    assert template.build().cfg.interpolation_flag is False


@pytest.mark.parametrize("dimension", [True, 1.0])
def test_assignment_scorer_dimensions_must_be_integers(dimension):
    template = compression.SoftClusterCompressionConfig(
        input_dim=1,
        max_slots=1,
        scorer_config=LinearLayerConfig(input_dim=dimension, bias_flag=False),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="scorer input_dim"):
        template.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_leaf_parameters_and_independent_decoder_survive_rebinding():
    template = compression.SoftClusterCompressionConfig(
        max_slots=3,
        temperature=0.7,
        scorer_config=linear_stack_config(4),
        decoder_config=CrossAttentionDecoderConfig(num_heads=2),
    )
    original = deepcopy(template)
    model = template.build(CompressionConfig(input_dim=4))
    assert model.temperature == 0.7
    assert not model.use_native_decoder
    assert type(model.decoder) is template.decoder_config.registry_owner()
    assert type(model.scorer.model) is template.scorer_config.registry_owner()
    _forward_and_backward(model, torch.randn(2, 7, 4))
    other = template.build(
        compression.SoftClusterCompressionConfig(
            input_dim=6,
            temperature=0.4,
            scorer_config=LinearLayerConfig(bias_flag=False),
            decoder_config=compression.TokenFuserDecoderConfig(mix_slots_flag=False),
        )
    )
    assert other.temperature == 0.4
    assert other.scorer.model.cfg.bias_flag is False
    assert other.cfg.decoder_config.mix_slots_flag is False
    _forward_and_backward(other, torch.randn(2, 7, 6))
    assert template == original


def test_leaf_rejects_reselection_before_constructing_children():
    template = compression.LocalPoolCompressionConfig(
        input_dim=4, max_slots=3, group_size=4
    )
    assert template.compressed_length(7) == 2
    before = torch.random.get_rng_state()
    for incompatible in (
        CompressionConfig(option=CompressionOptions.SPECTRAL),
        CompressionConfig(method_config=SoftClusterConfig()),
        compression.SoftClusterCompressionConfig(temperature=0.7),
    ):
        with pytest.raises((ValueError, TypeError), match="(method|option|override)"):
            template.build(incompatible)
    assert torch.equal(before, torch.random.get_rng_state())
    assert template.build().group_size == 4
