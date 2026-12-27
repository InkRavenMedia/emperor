"""Translation path selection at the public package boundary."""

import pytest
import torch

from emperor import attention as A
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_grouped_attention_memory import (
    PACKAGES,
    build_config,
    execute,
    parse_overrides,
)

TRANSLATORS = [name for name in PACKAGES if name.startswith("transformer/")]


@pytest.fixture(autouse=True)
def isolated_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9035)
        yield


def _model(name, **options):
    settings = dict(
        source_sequence_length=4,
        target_sequence_length=3,
        attn_source_memory_flag=False,
    )
    settings.update(options)
    return model_package(name).build_model(build_config(name, settings)).eval()


@pytest.mark.parametrize("name", TRANSLATORS)
def test_independent_paths_choose_three_implementations_from_the_cli(name):
    template = A.LinearAttentionConfig(epsilon=0.012, chunk_size=2)
    output = LinearLayerConfig(bias_flag=False)
    opts = parse_overrides(
        name,
        "--encoder-attn-option",
        "DepthwiseMixerConfig",
        "--decoder-self-attn-option",
        "RetentionConfig",
        "--decoder-cross-attn-option",
        "LinearAttentionConfig",
        "--decoder-cross-attn-variant-config",
        serialize_config_value(template),
        "--decoder-cross-attn-output-model-config",
        serialize_config_value(output),
    )
    default = _model(name)
    model = _model(name, **opts)
    baseline = (
        A.SparseTopKAttentionConfig if "expert" in name else A.SelfAttentionConfig
    )
    assert any(type(m) is baseline().registry_owner() for m in default.modules())
    assert not any(type(m) is baseline().registry_owner() for m in model.modules())
    events = []

    def record(module, args, kwargs, result):
        q, k = args[:2] if args else (kwargs["q"], kwargs["k"])
        events.append((type(module), q.shape[1], k.shape[1]))

    types = [
        config().registry_owner()
        for config in (
            A.DepthwiseMixerConfig,
            A.RetentionConfig,
            A.LinearAttentionConfig,
        )
    ]
    layers = [m for m in model.modules() if type(m) in types]
    assert len(layers) == 3
    (cross,) = [m for m in layers if type(m) is types[-1]]
    assert cross.cfg.epsilon == 0.012
    assert cross.cfg.output_model_config == output
    handles = [m.register_forward_hook(record, with_kwargs=True) for m in layers]
    try:
        logits, aux = execute(model, name)
    finally:
        for handle in handles:
            handle.remove()
    assert events == [(types[0], 4, 4), (types[1], 3, 3), (types[2], 3, 4)]
    loss = (logits * torch.randn_like(logits)).sum() + aux
    loss.backward()
    for module in layers:
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.isfinite().all() for g in grads)
        assert any(g.count_nonzero() for g in grads)


@pytest.mark.parametrize(
    "family",
    [
        A.SelfAttentionConfig,
        A.LinearAttentionConfig,
        A.PerformerAttentionConfig,
        A.DifferentialAttentionConfig,
        A.LinformerAttentionConfig,
        A.SynthesizerAttentionConfig,
    ],
)
def test_translation_cross_uses_unequal_lengths_and_observes_source(family):
    name = "transformer/linear"
    model = _model(name, decoder_cross_attn_option=family)
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is family().registry_owner()
        and m.cfg.source_sequence_length == 4
        and m.cfg.target_sequence_length == 3
    )
    calls = []

    def observe(module, args, result):
        calls.append(result[0])

    with layer.register_forward_hook(observe):
        logits, aux = execute(model, name)
        alternates = model(
            torch.tensor([[2, 7, 3, 0], [2, 9, 10, 3]]),
            torch.tensor([[2, 11, 3], [2, 12, 3]]),
        )[0]
    assert logits.shape == (2, 3, 32)
    assert len(calls) == 2 and calls[0].shape == (2, 3, 8)
    assert not torch.equal(logits[0], alternates[0])
    torch.testing.assert_close(logits[1], alternates[1])
    (grad,) = torch.autograd.grad(logits.square().sum() + aux, calls[0])
    assert grad.isfinite().all() and grad.count_nonzero()


def test_shared_choice_and_local_overrides_remain_distinct():
    model = _model(
        "transformer/linear",
        attn_option=A.LinearAttentionConfig,
        encoder_attn_option=A.GMLPMixerConfig,
        decoder_self_attn_query_model_config=LinearLayerConfig(bias_flag=False),
    )
    layers = [
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    ]
    assert len(layers) == 2
    for layer in layers:
        if layer.causal_attention_mask_flag:
            assert layer.cfg.query_model_config.bias_flag is False
        else:
            assert layer.cfg.query_model_config is None
    assert execute(model, "transformer/linear")[0].isfinite().all()


def test_translation_rejects_expert_kv_settings_on_a_replaced_self_path():
    with pytest.raises(ValueError, match="expert key/value"):
        _model(
            "transformer/expert_linear",
            expert_attention_use_kv_expert_models_flag=True,
            encoder_attn_option=A.LinearAttentionConfig,
        )


@pytest.mark.parametrize(
    "setting,family",
    [
        ("encoder_attn_option", A.RetentionConfig),
        ("decoder_self_attn_option", A.FourierMixerConfig),
        ("decoder_cross_attn_option", A.GMLPMixerConfig),
    ],
)
def test_incompatible_roles_never_fall_back_to_default(setting, family):
    with pytest.raises((ValueError, TypeError), match="attention|attn|[Aa]ttention"):
        _model("transformer/linear", **{setting: family})


@pytest.mark.parametrize(
    "choices,reason",
    [
        (
            {
                "decoder_cross_attn_variant_config": A.PerformerAttentionConfig(
                    feature_count=0
                )
            },
            "feature_count",
        ),
        (
            {
                "decoder_cross_attn_variant_config": A.SelfAttentionConfig(
                    window_radius=3
                )
            },
            "cross-attention",
        ),
        (
            {"encoder_attn_variant_config": A.DepthwiseMixerConfig(kernel_size=0)},
            "kernel_size",
        ),
        (
            {"decoder_self_attn_variant_config": A.MambaMixerConfig(state_dim=-1)},
            "state_dim",
        ),
    ],
)
def test_translation_preflights_all_paths_before_model_allocation(choices, reason):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        build_config(
            "transformer/linear", {"attn_source_memory_flag": False, **choices}
        )
    assert torch.equal(before, torch.random.get_rng_state())
