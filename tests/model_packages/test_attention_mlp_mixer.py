"""Token mixer selection leaves the MLP-Mixer's channel block intact."""

import pytest
import torch

import emperor.attention as A
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_grouped_attention_memory import parse_overrides
from tests.model_packages.test_mlp_mixer_source_memory import PACKAGES, configuration


@pytest.fixture(autouse=True)
def isolated_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(390)
        yield


def _channel_shapes(model):
    return {
        key: tuple(p.shape)
        for key, p in model.named_parameters()
        if "feed_forward" in key
    }


@pytest.mark.parametrize("name", PACKAGES)
@pytest.mark.parametrize(
    "family", [A.SelfAttentionConfig, A.LinearAttentionConfig, A.FourierMixerConfig]
)
def test_token_path_cli_switch_executes_with_the_same_channel_block(name, family):
    package = model_package(name)
    baseline = package.build_model(configuration(name)).eval()
    args = ["--token-mixer-option", family.__name__]
    if family is not A.FourierMixerConfig:
        args += [
            "--token-mixer-num-heads",
            "2",
            "--token-mixer-output-model-config",
            serialize_config_value(LinearLayerConfig(bias_flag=False)),
        ]
    if family is A.LinearAttentionConfig:
        args += [
            "--token-mixer-variant-config",
            serialize_config_value(family(epsilon=0.07)),
        ]
    updates = parse_overrides(name, *args)
    config = configuration(name, **updates)
    model = package.build_model(config).eval()
    assert _channel_shapes(model) and _channel_shapes(baseline) == _channel_shapes(
        model
    )
    assert any(
        type(m) is A.MixerAttentionConfig().registry_owner() for m in baseline.modules()
    )
    assert not any(
        type(m) is A.MixerAttentionConfig().registry_owner() for m in model.modules()
    )
    (layer,) = (m for m in model.modules() if type(m) is family().registry_owner())
    if family is not A.FourierMixerConfig:
        assert layer.cfg.num_heads == 2
        assert layer.cfg.output_model_config.bias_flag is False
    if family is A.LinearAttentionConfig:
        assert layer.cfg.epsilon == 0.07

    calls = []

    def observe(module, args, result):
        calls.append(result[0])

    inputs = torch.randn(2, 1, 8, 8, requires_grad=True)
    with layer.register_forward_hook(observe):
        outputs = model(inputs)
    assert len(calls) == 1 and calls[0].shape == (2, 4, 8)
    logits = outputs[0] if isinstance(outputs, tuple) else outputs
    assert logits.shape == (2, 3) and logits.isfinite().all()
    loss = logits.square().mean()
    loss.backward()
    assert inputs.grad.isfinite().all() and inputs.grad.count_nonzero()
    if family is not A.FourierMixerConfig:
        grad = layer.projector.output_model.weight_params.grad
        assert grad.isfinite().all() and grad.count_nonzero()
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    repeated = restored(inputs.detach())
    torch.testing.assert_close(
        repeated[0] if isinstance(repeated, tuple) else repeated, logits
    )


@pytest.mark.parametrize(
    "choices,reason",
    [
        (
            {"token_mixer_option": A.FourierMixerConfig, "token_mixer_num_heads": 2},
            "num_heads",
        ),
        (
            {
                "token_mixer_option": A.SelfAttentionConfig,
                "token_mixer_source_memory_flag": True,
            },
            "memory",
        ),
        (
            {
                "token_mixer_option": A.LinearAttentionConfig,
                "token_mixer_weight_dropout_probability": 0.4,
            },
            "dropout",
        ),
        (
            {
                "token_mixer_option": A.LinearAttentionConfig,
                "token_mixer_variant_config": A.GMLPMixerConfig(),
            },
            "match",
        ),
        (
            {"token_mixer_variant_config": A.GMLPMixerConfig(hidden_dim=-1)},
            "hidden_dim",
        ),
        (
            {
                "token_mixer_option": A.MixerAttentionConfig,
                "token_mixer_query_model_config": LinearLayerConfig(bias_flag=True),
            },
            "query_model_config",
        ),
    ],
)
def test_incompatible_token_settings_fail_at_configuration_time(choices, reason):
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=reason):
        configuration("mlp_mixer/linear", **choices)
    assert torch.equal(before, torch.random.get_rng_state())


def test_mlp_mixer_keeps_chunk_memory_when_switching_to_standard_attention():
    name = "mlp_mixer/linear"
    package = model_package(name)
    config = configuration(
        name,
        token_mixer_option=A.SelfAttentionConfig,
        token_mixer_source_memory_flag=True,
        token_mixer_source_memory_chunk_size=2,
    )
    model = package.build_model(config)
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.SelfAttentionConfig().registry_owner()
    )
    assert isinstance(layer.cfg.source_memory_config, A.AttentionSourceMemoryConfig)
    result = model(torch.randn(2, 1, 8, 8))
    output = result[0] if isinstance(result, tuple) else result
    output.sum().backward()
    assert any(
        p.grad is not None and p.grad.count_nonzero()
        for p in layer.projector.source_memory.parameters()
    )


@pytest.mark.parametrize("name", PACKAGES)
@pytest.mark.parametrize("heads", [0, 3])
def test_explicit_attention_head_count_is_checked_before_the_patch_model(name, heads):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="num_heads"):
        configuration(
            name, token_mixer_option=A.SelfAttentionConfig, token_mixer_num_heads=heads
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", PACKAGES)
@pytest.mark.parametrize(
    "family", [A.SelfAttentionConfig, A.FourierMixerConfig, A.DepthwiseMixerConfig]
)
def test_explicit_soft_token_routing_is_never_discarded(name, family):
    from tests.model_packages.test_memory_expert_parity import soft_routing

    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="token_mixer_soft_moe_config"):
        configuration(
            name, token_mixer_option=family, token_mixer_soft_moe_config=soft_routing()
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "name, argument",
    [
        ("mlp_mixer/linear", "--token-mixer-variant-config"),
        ("vit/linear", "--attn-variant-config"),
        ("transformer/linear", "--encoder-attn-variant-config"),
    ],
)
@pytest.mark.parametrize("field, value", [("num_layers", 0), ("hidden_dim", -1)])
def test_invalid_positional_mixer_stack_is_caught_before_any_child_build(
    name, argument, field, value
):
    from dataclasses import replace

    from models._projection_model import projection_stack_config
    from tests.model_packages.test_sequence_expansion import (
        configuration as package_config,
    )

    stack = projection_stack_config(
        LinearLayerConfig(bias_flag=False), num_layers=2, hidden_dim=10
    )
    bad = replace(stack, **{field: value})
    template = A.MixerAttentionConfig(mixing_model_config=bad)
    options = parse_overrides(name, argument, serialize_config_value(template))
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=field):
        package_config(name, options)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "name, option, family",
    [
        ("mlp_mixer/linear", "token_mixer_option", A.DepthwiseMixerConfig),
        ("vit/linear", "attention_option", A.LinearAttentionConfig),
        ("bert/linear", "attention_option", A.GMLPMixerConfig),
        ("gpt/linear", "attention_option", A.RetentionConfig),
        ("transformer/linear", "encoder_attn_option", A.FourierMixerConfig),
        ("transformer/linear", "decoder_self_attn_option", A.MambaMixerConfig),
        ("transformer/linear", "decoder_cross_attn_option", A.LinformerAttentionConfig),
    ],
)
def test_expanding_stages_check_the_selected_path_at_configuration(
    name, option, family
):
    from tests.model_packages.test_sequence_expansion import LINEAR_ARGUMENTS
    from tests.model_packages.test_sequence_expansion import (
        configuration as package_config,
    )

    settings = parse_overrides(name, *LINEAR_ARGUMENTS)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="SequenceExpansion"):
        package_config(name, settings | {option: family})
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", [name for name in PACKAGES if "expert" in name])
def test_legacy_capacity_is_preserved_and_local_to_each_token_mixer_input(name):
    config = configuration(
        name,
        capacity_factor=0.5,
        token_mixer_stack_hidden_dim=4,
        channel_mixer_stack_hidden_dim=8,
    )
    model = model_package(name).build_model(config).eval()
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.MixerAttentionConfig().registry_owner()
    )
    assert layer.cfg.per_sample_routing_flag is True
    assert layer.processor.mixing_model.expert_config.capacity_factor == 0.5
    x = torch.randn(2, 4, 8)
    baseline = layer(x, x, x)[0]
    changed = x.clone()
    changed[0] *= -4.0
    other = layer(changed, changed, changed)[0]
    torch.testing.assert_close(other[1], baseline[1])
    second = x[1:]
    torch.testing.assert_close(baseline[1:], layer(second, second, second)[0])
    output = model(torch.randn(2, 1, 8, 8))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 3) and logits.isfinite().all()
