"""Exercise package controls through the same configuration paths users run."""

from copy import deepcopy

import pytest
import torch

import emperor.attention as A
from emperor.layers import LayerStack
from emperor.linears import LinearLayer, LinearLayerConfig
from models._projection_model import (
    default_adaptive_projection,
    projection_stack_config,
)
from models.gpt.linear.config_builder import GptLinearConfigBuilder
from models.gpt.linear.model import Model as GPT
from models.gpt.linear.runtime_defaults import runtime_from_flat as gpt_runtime
from models.vit.linear.config_builder import VitLinearConfigBuilder
from models.vit.linear.model import Model as ViT
from models.vit.linear.runtime_defaults import runtime_from_flat as vit_runtime


def _vit(**selection):
    runtime = vit_runtime(
        dict(
            batch_size=2,
            output_dim=5,
            image_patch_size=4,
            image_height=8,
            input_channels=3,
            hidden_dim=16,
            stack_num_layers=1,
            attn_num_heads=4,
            **selection,
        )
    )
    return ViT(VitLinearConfigBuilder(runtime=runtime).build())


def _gpt(**selection):
    runtime = gpt_runtime(
        dict(
            batch_size=2,
            input_dim=32,
            output_dim=32,
            sequence_length=5,
            hidden_dim=16,
            stack_num_layers=1,
            attn_num_heads=4,
            **selection,
        )
    )
    return GPT(GptLinearConfigBuilder(runtime=runtime).build())


def _active(model, kind):
    (layer,) = (
        m
        for m in model.modules()
        if type(getattr(m, "cfg", None)) is kind and type(m) is m.cfg.registry_owner()
    )
    assert layer.cfg.batch_first_flag is True
    assert layer.cfg.embedding_dim == 16
    return layer


def _surroundings(model, kind):
    child = _active(model, kind)
    prefix = next(name for name, m in model.named_modules() if m is child) + "."
    return {
        key: tensor
        for key, tensor in model.state_dict().items()
        if not key.startswith(prefix)
    }


def _match_surroundings(original, candidate, family):
    # Different projector sizes advance the RNG differently before later
    # blocks initialize. Match the rest of the model by name, including buffers.
    original_state = _surroundings(original, A.SelfAttentionConfig)
    switched_state = _surroundings(candidate, family)
    assert original_state and original_state.keys() == switched_state.keys()
    for key, value in switched_state.items():
        value.copy_(original_state[key])
    torch.testing.assert_close(
        _surroundings(candidate, family), original_state, atol=0, rtol=0
    )


def _exercise(model, inputs, kind):
    layer = _active(model, kind)
    seen = []

    def record(module, args, kwargs, result):
        seen.append((tuple(kwargs[key] for key in ("q", "k", "v")), result))

    with layer.register_forward_hook(record, with_kwargs=True):
        result = model(inputs)
    assert len(seen) == 1
    args, (tokens, _, loss) = seen[0]
    assert tokens.shape == (2, 5, 16)
    assert torch.isfinite(tokens).all()
    assert args[0] is args[1] is args[2]
    predictions, aux = result if isinstance(result, tuple) else (result, None)
    assert predictions.isfinite().all()
    objective = (
        predictions * torch.linspace(-1, 1, predictions.numel()).reshape_as(predictions)
    ).sum()
    if aux is not None:
        assert aux.isfinite().all()
        objective = objective + aux
    objective.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(g.isfinite().all() for g in gradients)
    if any(p.requires_grad for p in layer.parameters()):
        assert any(p.grad is not None and p.grad.any() for p in layer.parameters())
    return tokens.detach(), predictions.detach()


@pytest.mark.parametrize(
    ("family", "overrides"),
    [
        (A.SelfAttentionConfig, dict(attn_window_radius=2)),
        (
            A.SelfAttentionConfig,
            dict(attn_normalizer=A.AttentionNormalizerOptions.SPARSEMAX),
        ),
        (
            A.SelfAttentionConfig,
            dict(attn_normalizer=A.AttentionNormalizerOptions.ENTMAX),
        ),
        (A.SelfAttentionConfig, dict(attn_score_mode=A.AttentionScoreOptions.COSINE)),
        (A.SelfAttentionConfig, dict(attn_num_key_value_heads=1)),
        (A.SelfAttentionConfig, dict(attn_num_key_value_heads=2)),
        (A.SynthesizerAttentionConfig, {}),
        (
            A.SynthesizerAttentionConfig,
            dict(
                attn_variant_config=A.SynthesizerAttentionConfig(
                    mode=A.SynthesizerModeOptions.FROZEN_RANDOM
                )
            ),
        ),
        (
            A.SynthesizerAttentionConfig,
            dict(
                attn_variant_config=A.SynthesizerAttentionConfig(
                    mode=A.SynthesizerModeOptions.FACTORIZED, rank=2
                )
            ),
        ),
        (
            A.SynthesizerAttentionConfig,
            dict(
                attn_variant_config=A.SynthesizerAttentionConfig(
                    mode=A.SynthesizerModeOptions.QUERY_CONDITIONED
                )
            ),
        ),
        (A.LinearAttentionConfig, {}),
        (
            A.PerformerAttentionConfig,
            dict(
                attn_variant_config=A.PerformerAttentionConfig(
                    feature_seed=113, feature_count=12
                )
            ),
        ),
        (
            A.LinformerAttentionConfig,
            dict(attn_variant_config=A.LinformerAttentionConfig(rank=3)),
        ),
        (A.DifferentialAttentionConfig, {}),
        (A.MixerAttentionConfig, {}),
        (A.FourierMixerConfig, {}),
        (
            A.DepthwiseMixerConfig,
            dict(
                attn_variant_config=A.DepthwiseMixerConfig(
                    grid_shape=(2, 2), special_tokens=1, special_token_pool_flag=True
                )
            ),
        ),
        (A.GMLPMixerConfig, {}),
        (A.DynamicConvolutionConfig, {}),
    ],
)
def test_vit_switch_changes_actual_tokens_and_classifier(family, overrides):
    torch.manual_seed(235)
    x = torch.randn(2, 3, 8, 8, requires_grad=True)
    torch.manual_seed(910)
    original = _vit().eval()
    reference, expected = _exercise(original, x.detach(), A.SelfAttentionConfig)
    torch.manual_seed(910)
    model = _vit(attention_option=family, **overrides).eval()
    _match_surroundings(original, model, family)
    layer = _active(model, family)
    for name, value in overrides.items():
        if name == "attn_variant_config":
            for key, setting in vars(value).items():
                if setting is not None and not key.startswith("_"):
                    assert getattr(layer.cfg, key) == setting
        else:
            assert getattr(layer.cfg, name.removeprefix("attn_")) == value
    tokens, predictions = _exercise(model, x, family)
    assert not torch.equal(tokens, reference)
    assert not torch.equal(predictions, expected)
    assert x.grad is not None and x.grad.isfinite().all() and x.grad.any()
    restored = _vit(attention_option=family, **overrides).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        _exercise(restored, x.detach(), family), (tokens, predictions), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "family",
    [
        A.RetentionConfig,
        A.GatedDeltaNetConfig,
        A.MambaMixerConfig,
        A.HyenaMixerConfig,
        A.DepthwiseMixerConfig,
        A.DynamicConvolutionConfig,
        A.GMLPMixerConfig,
        A.PerformerAttentionConfig,
        A.LinearAttentionConfig,
        A.DifferentialAttentionConfig,
    ],
)
def test_gpt_switch_preserves_prefix_and_changes_values(family):
    x = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
    torch.manual_seed(911)
    original = _gpt().eval()
    reference, expected = _exercise(original, x, A.SelfAttentionConfig)
    torch.manual_seed(911)
    model = _gpt(attention_option=family).eval()
    _match_surroundings(original, model, family)
    tokens, logits = _exercise(model, x, family)
    assert not torch.equal(tokens, reference)
    assert not torch.equal(logits, expected)
    changed = x.clone()
    changed[1, -1] = 10
    other, _ = model(changed)
    torch.testing.assert_close(other[0], logits[0], rtol=0, atol=0)
    torch.testing.assert_close(other[1, :-1], logits[1, :-1], rtol=1e-5, atol=1e-6)
    assert not torch.equal(other[1, -1], logits[1, -1])
    restored = _gpt(attention_option=family).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        _exercise(restored, x, family), (tokens, logits), atol=0, rtol=0
    )


def test_mixed_projection_roles_in_vit_have_independent_parameters_and_gradients():
    adaptive = default_adaptive_projection(hidden_dim=7, num_layers=1)
    stack = projection_stack_config(
        LinearLayerConfig(bias_flag=False), num_layers=2, hidden_dim=10
    )
    values = projection_stack_config(adaptive, num_layers=2, hidden_dim=12)
    settings = dict(
        attn_query_model_config=adaptive,
        attn_key_model_config=stack,
        attn_value_model_config=values,
        attn_output_model_config=LinearLayerConfig(bias_flag=False),
    )
    saved = deepcopy(settings)
    torch.manual_seed(235)
    model = _vit(**settings).eval()
    layer = _active(model, A.SelfAttentionConfig)
    other = _active(_vit(**settings), A.SelfAttentionConfig)
    assert settings == saved
    assert not (
        {id(p) for p in layer.parameters()} & {id(p) for p in other.parameters()}
    )
    projector = layer.projector
    q, k, v, o = [
        getattr(projector, name + "_model")
        for name in ("query", "key", "value", "output")
    ]
    assert isinstance(q, adaptive.registry_owner())
    assert isinstance(k, LayerStack) and len(k) == 2
    assert isinstance(v, LayerStack) and len(v) == 2
    assert sum(isinstance(m, adaptive.registry_owner()) for m in v.modules()) == 2
    assert sum(type(m) is LinearLayer for m in k.modules()) == 2
    assert type(o) is LinearLayer
    assert k.cfg.hidden_dim == 10 and v.cfg.hidden_dim == 12
    live = []

    def record(module, args, result):
        live.append(module)

    handles = [child.register_forward_hook(record) for child in (q, k, v, o)]
    try:
        _exercise(model, torch.randn(2, 3, 8, 8), A.SelfAttentionConfig)
    finally:
        for handle in handles:
            handle.remove()
    assert live == [q, k, v, o]
    owned = set()
    for child in live:
        assert child.cfg.input_dim == child.cfg.output_dim == 16
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in child.parameters()
        )
        assert any(p.grad.any() for p in child.parameters())
        params = {id(p) for p in child.parameters()}
        assert not params & owned
        owned.update(params)


def test_weight_dropout_independent_of_vit_encoder_dropout():
    original = _vit(stack_dropout_probability=0.25)
    assert _active(original, A.SelfAttentionConfig).cfg.dropout_probability == 0.25
    model = _vit(
        stack_dropout_probability=0.25,
        attn_weight_dropout_probability=0.0,
        attention_option=A.LinearAttentionConfig,
    )
    assert _active(model, A.LinearAttentionConfig).cfg.dropout_probability == 0.0
    assert any(
        getattr(m.cfg, "dropout_probability", None) == 0.25
        for m in model.modules()
        if type(getattr(m, "cfg", None)).__name__ == "TransformerEncoderLayerConfig"
    )
    _exercise(model, torch.randn(2, 3, 8, 8), A.LinearAttentionConfig)


@pytest.mark.parametrize(
    "builder,settings,reason",
    [
        (
            _vit,
            dict(
                attention_option=A.FourierMixerConfig,
                attn_query_model_config=LinearLayerConfig(bias_flag=False),
            ),
            "query_model_config",
        ),
        (
            _vit,
            dict(
                attention_option=A.LinearAttentionConfig,
                attn_variant_config=A.FourierMixerConfig(),
            ),
            "variant_config",
        ),
        (
            _vit,
            dict(
                attn_projection_strategy=A.SelfAttentionProjectionStrategy.FUSED,
                attn_key_model_config=LinearLayerConfig(bias_flag=False),
            ),
            "key_model_config",
        ),
        (
            _vit,
            dict(
                attention_option=A.LinearAttentionConfig,
                attn_weight_dropout_probability=0.15,
            ),
            "dropout",
        ),
        (
            _vit,
            dict(
                attention_option=A.DepthwiseMixerConfig,
                attn_source_memory_flag=True,
                attn_source_memory_chunk_size=3,
            ),
            "memory",
        ),
        (
            _vit,
            dict(attn_variant_config=A.FourierMixerConfig(sequence_length=100)),
            "sequence_length",
        ),
        (
            _gpt,
            dict(attention_option=A.FourierMixerConfig),
            "causal|attention_option|ATTENTION_OPTION",
        ),
        (
            _gpt,
            dict(attention_option=A.MixerAttentionConfig),
            "causal|attention_option|ATTENTION_OPTION",
        ),
        (
            _vit,
            dict(attention_option=A.MambaMixerConfig),
            "causal|attention_option|ATTENTION_OPTION",
        ),
    ],
)
def test_incompatible_package_choices_fail_explicitly(builder, settings, reason):
    with pytest.raises((ValueError, TypeError), match=reason):
        builder(**settings)
