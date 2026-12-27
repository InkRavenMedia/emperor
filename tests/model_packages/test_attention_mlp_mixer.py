"""Token mixer selection leaves the MLP-Mixer's channel block intact."""

import pytest
import torch

from emperor import attention as A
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
