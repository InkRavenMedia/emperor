"""Cosine and grouped score references. Repeat source heads only in the oracle."""

import math
from dataclasses import replace

import pytest
import torch

from emperor import attention
from tests.support.attention import build_attention_config, make_projection_model_config


def configured(strategy="SEPARATE", groups=2, **options):
    cfg = build_attention_config(
        attention.SelfAttentionConfig,
        embedding_dim=24,
        batch_size=3,
        num_heads=6,
        target_sequence_length=7,
        source_sequence_length=7,
        query_key_projection_dim=12,
        value_projection_dim=18,
        self_attention_projection_strategy=attention.SelfAttentionProjectionStrategy[
            strategy
        ],
        batch_first_flag=True,
        return_attention_weights_flag=True,
    )
    cfg.projection_model_config = make_projection_model_config(bias_flag=False)
    return replace(cfg, num_key_value_heads=groups, **options)


def _weight(model):
    (weight,) = model.parameters()
    return weight


def repeated(layer, strategy, groups, q, source, padding, pair, cosine):
    projector = layer.projector
    b, t, _ = q.size()
    s = source.size(1)
    if strategy == "FUSED":
        full = q @ _weight(projector.qkv_model)
        assert full.size(-1) == 12 + groups * 5
        query = full[..., :12]
        key = full[..., 12 : 12 + 2 * groups]
        value = full[..., 12 + 2 * groups :]
    else:
        query = q @ _weight(projector.query_model)
        if strategy == "FUSED_KEY_VALUE":
            kv = source @ _weight(projector.key_value_model)
            assert kv.size(-1) == groups * 5
            key, value = kv[..., : groups * 2], kv[..., groups * 2 :]
        else:
            key = source @ _weight(projector.key_model)
            value = source @ _weight(projector.value_model)
    query = query.view(b, t, 6, 2)
    key = key.view(b, s, groups, 2).repeat_interleave(6 // groups, dim=2)
    value = value.view(b, s, groups, 3).repeat_interleave(6 // groups, dim=2)
    if cosine:
        dots = torch.einsum("bthd,bshd->bhts", query, key)
        q_norm = query.square().sum(-1).sqrt().transpose(1, 2).unsqueeze(3)
        k_norm = key.square().sum(-1).sqrt().transpose(1, 2).unsqueeze(2)
        scale = layer.processor.logit_scale.exp().clamp_max(100).view(1, 6, 1, 1)
        scores = dots * scale / (q_norm * k_norm)
    else:
        scores = torch.einsum("bthd,bshd->bhts", query, key) / math.sqrt(2)
    scores = (scores + pair.view(b, 6, t, s)).masked_fill(
        padding[:, None, None, :], -torch.inf
    )
    weights = scores.softmax(-1)
    heads = torch.einsum("bhts,bshv->bthv", weights, value)
    out = heads.reshape(b, t, 18) @ _weight(projector.output_model)
    return out, weights


@pytest.mark.parametrize("strategy", ["FUSED", "FUSED_KEY_VALUE", "SEPARATE"])
@pytest.mark.parametrize("groups", [1, 2, 6])
@pytest.mark.parametrize("cosine", [False, True])
def test_compact_shared_heads_match_repeated_oracle_including_all_vjps(
    strategy, groups, cosine
):
    torch.manual_seed(75)
    config = configured(strategy, groups)
    if cosine:
        config.score_mode = attention.AttentionScoreOptions.COSINE
        config.cosine_scale = 3.5
    layer = config.build().double()
    if cosine:
        with torch.no_grad():
            layer.processor.logit_scale.view(-1).copy_(torch.linspace(-1, 1, 6))
    q = torch.randn(2, 24, 3, dtype=torch.double).transpose(1, 2).requires_grad_()
    source = (
        q
        if strategy == "FUSED"
        else torch.randn(2, 5, 24, dtype=torch.double, requires_grad=True)
    )
    s = source.shape[1]
    padding = torch.zeros(2, s, dtype=torch.bool)
    padding[0, -1] = True
    padding[1, 0] = True
    pair = 0.3 * torch.randn(12, 3, s, dtype=torch.double)
    pair[:, 1, 1] = -torch.inf
    layer.validate_attention_masks(q, source, padding, pair)
    out, weights, aux = layer(q, source, source, padding, pair)
    assert aux is None
    expected = repeated(layer, strategy, groups, q, source, padding, pair, cosine)
    torch.testing.assert_close((out, weights), expected, rtol=3e-11, atol=2e-12)
    roots = (q,) if q is source else (q, source)
    inputs = (*roots, *layer.parameters())
    vjp = (torch.randn_like(out), torch.randn_like(weights))
    torch.testing.assert_close(
        torch.autograd.grad((out, weights), inputs, vjp),
        torch.autograd.grad(expected, inputs, vjp),
        rtol=2e-9,
        atol=5e-10,
    )


def test_cosine_scale_applied_once_bias_after_score_and_zero_vector_safe():
    cfg = configured(
        groups=6,
        score_mode=attention.AttentionScoreOptions.COSINE,
        query_key_projection_dim=24,
        value_projection_dim=24,
        cosine_scale=2.0,
    )
    layer = cfg.build().double()
    with torch.no_grad():
        for model in (
            layer.projector.query_model,
            layer.projector.key_model,
            layer.projector.value_model,
            layer.projector.output_model,
        ):
            _weight(model).copy_(torch.eye(24))
    q = (
        torch.tensor([[2.0, 0, 0, 0], [0.0, 0, 0, 0]], dtype=torch.double)
        .repeat(1, 6)
        .requires_grad_()
    )
    keys = (
        torch.tensor(
            [[1.0, 0, 0, 0], [-1.0, 0, 0, 0], [0.0, 1, 0, 0], [0.0, 0, 0, 0]],
            dtype=torch.double,
        )
        .repeat(1, 6)
        .requires_grad_()
    )
    additive = torch.tensor(
        [[0.3, 0.1, -0.2, 0], [0.1, 0, 0.4, -0.2]], dtype=torch.double
    )
    out, weights, _ = layer(q, keys, keys, attention_mask=additive)
    expected = (
        torch.tensor([[2.0, -2.0, 0, 0], [0.0, 0, 0, 0]], dtype=torch.double) + additive
    ).softmax(-1)
    torch.testing.assert_close(
        weights, expected.expand(6, -1, -1), rtol=3e-7, atol=1e-8
    )
    # One extreme key must not rescale another below the normalization floor.
    scaled_keys = keys * torch.tensor([[1.1], [0.5], [1e20], [2.0]])
    other = layer(q * 7, scaled_keys, scaled_keys, attention_mask=additive)[1]
    torch.testing.assert_close(weights, other, rtol=1e-12, atol=1e-12)
    grads = torch.autograd.grad(
        (out * torch.randn_like(out)).sum(), (q, keys, *layer.parameters())
    )
    assert all(grad.isfinite().all() for grad in grads)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_cosine_capped_and_stable_with_large_inputs_and_empty_support(dtype):
    layer = (
        configured(score_mode=attention.AttentionScoreOptions.COSINE)
        .build()
        .to(dtype=dtype)
    )
    with torch.no_grad():
        layer.processor.logit_scale.fill_(1000)
    q = torch.randn(2, 3, 24, dtype=dtype)
    q = q * (50 if dtype == torch.float16 else 1e20)
    mask = torch.tensor([[True, True, True], [False, False, False]])
    out, weights, _ = layer(q, q, q, mask)
    assert weights.isfinite().all() and out.isfinite().all()
    assert weights[0].count_nonzero() == out[0].count_nonzero() == 0
    torch.testing.assert_close(weights[1].sum(-1), torch.ones_like(weights[1, :, :, 0]))


@pytest.mark.parametrize(
    "groups,options,match",
    [
        (0, {}, "num_key_value_heads"),
        (True, {}, "num_key_value_heads"),
        (2.0, {}, "num_key_value_heads"),
        (4, {}, "num_key_value_heads"),
        (2, {"zero_attention_flag": True}, "num_key_value_heads"),
        (2, {"add_key_value_bias_flag": True}, "num_key_value_heads"),
        (2, {"score_mode": 1}, "score_mode"),
        (2, {"cosine_scale": 1.0}, "cosine_scale"),
    ],
)
def test_invalid_scoring_options_rejected_before_rng(groups, options, match):
    cfg = configured(groups=groups, **options)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=match):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("scale", [0.0, 1e-63, -2, 101.0, math.inf, math.nan, True])
def test_bad_initial_cosine_scale(scale):
    cfg = configured(
        score_mode=attention.AttentionScoreOptions.COSINE, cosine_scale=scale
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match="cosine_scale"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_grouped_rotary_uses_one_phase_grid_and_matches_complex_relative_scores():
    from torch.utils._python_dispatch import TorchDispatchMode

    class PhaseTrace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.grids = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.cos.default, torch.ops.aten.sin.default):
                self.grids.append((func, args[0].shape, args[0].dtype))
            return func(*args, **(kwargs or {}))

    torch.manual_seed(48)
    layer = (
        configured(groups=2, rotary_base=7.0, query_key_projection_dim=36)
        .build()
        .double()
    )
    tokens = torch.randn(2, 5, 24, dtype=torch.float64, requires_grad=True)
    with torch.device("meta"), PhaseTrace() as trace:
        _, weights, _ = layer(tokens, tokens, tokens)
    q_weight = _weight(layer.projector.query_model)
    k_weight = _weight(layer.projector.key_model)
    # Multiplying q by conjugate(k) uses only the relative angle, so this
    # oracle does not rotate either operand individually.
    q = torch.view_as_complex((tokens @ q_weight).view(2, 5, 6, 3, 2))
    k = torch.view_as_complex((tokens @ k_weight).view(2, 5, 2, 3, 2))
    positions = torch.arange(5, dtype=torch.float64)
    frequency = tokens.new_tensor([7.0 ** (-j / 3) for j in range(3)])
    relative = (positions[:, None] - positions)[..., None] * frequency
    phase = torch.exp(1j * relative)
    scores = torch.einsum(
        "bthc,bshc,tsc->bhts", q, k.conj().repeat_interleave(3, 2), phase
    )
    reference = (scores.real / math.sqrt(6)).softmax(-1)
    torch.testing.assert_close(weights, reference, atol=1e-13, rtol=1e-12)
    cotangent = torch.randn_like(reference)
    args = (tokens, q_weight, k_weight)
    torch.testing.assert_close(
        torch.autograd.grad(weights, args, cotangent),
        torch.autograd.grad(reference, args, cotangent),
        atol=1e-12,
        rtol=1e-11,
    )
    assert sorted(trace.grids, key=lambda event: str(event[0])) == [
        (torch.ops.aten.cos.default, (5, 3), tokens.dtype),
        (torch.ops.aten.sin.default, (5, 3), tokens.dtype),
    ]


def test_compact_heads_full_causal_rope_with_sparse_window_reject_static_kv():
    torch.manual_seed(192)
    layer = configured(
        "FUSED",
        1,
        rotary_base=10000.0,
        score_mode=attention.AttentionScoreOptions.COSINE,
        normalizer=attention.AttentionNormalizerOptions.ENTMAX,
        window_radius=1,
        causal_attention_mask_flag=True,
    ).build()
    x = torch.randn(2, 6, 24)
    prefix = x[:, :4]
    out, w, _ = layer(x, x, x)
    short, _, _ = layer(prefix, prefix, prefix)
    torch.testing.assert_close(out[:, :4], short)
    assert w.triu(1).count_nonzero() == w.tril(-2).count_nonzero() == 0
    with pytest.raises(ValueError, match="static"):
        layer(x, x, x, static_k=torch.zeros(2, 6, 2))


def test_configured_full_kv_heads_preserve_default_state_and_outputs_exactly():
    cfg = configured(
        "FUSED", groups=None, query_key_projection_dim=0, value_projection_dim=0
    )
    a = cfg.build()
    b = replace(
        cfg,
        num_key_value_heads=6,
        score_mode=attention.AttentionScoreOptions.DOT_PRODUCT,
    ).build()
    b.load_state_dict(a.state_dict(), strict=True)
    x = torch.randn(2, 5, 24)
    torch.testing.assert_close(a(x, x, x), b(x, x, x), atol=0, rtol=0)


def test_half_cosine_zero_query_keeps_orthogonal_source_gradients_finite():
    layer = configured(
        groups=6,
        query_key_projection_dim=24,
        value_projection_dim=24,
        score_mode=attention.AttentionScoreOptions.COSINE,
        target_dtype=torch.float16,
    ).build()
    with torch.no_grad():
        for role in ("query", "key", "value", "output"):
            torch.nn.init.eye_(_weight(getattr(layer.projector, role + "_model")))
    q = torch.zeros(1, 1, 24, dtype=torch.float16, requires_grad=True)
    source = torch.eye(4, dtype=q.dtype)[:2].repeat(1, 6).unsqueeze(0).requires_grad_()
    out, _, _ = layer(q, source, source)
    gradients = torch.autograd.grad(out[0, 0, 0], (q, source, *layer.parameters()))
    assert gradients[0].count_nonzero() and all(
        grad.isfinite().all() for grad in gradients
    )


def test_cosine_rejects_relative_logits_even_when_head_sizes_match():
    from emperor.embedding.relative import DynamicPositionalBiasConfig

    cfg = configured(
        score_mode=attention.AttentionScoreOptions.COSINE,
        relative_positional_embedding_config=DynamicPositionalBiasConfig(
            num_heads=6, embedding_dim=12
        ),
    )
    with pytest.raises(ValueError, match="relative"):
        cfg.build()


@pytest.mark.parametrize("scale,amplitude", [(100.0, 1.0), (10.0, 10.0), (100.0, 10.0)])
def test_half_cosine_opposite_sources_have_representable_zero_query_gradient(
    scale, amplitude
):
    layer = configured(
        groups=6,
        query_key_projection_dim=24,
        value_projection_dim=24,
        score_mode=attention.AttentionScoreOptions.COSINE,
        cosine_scale=scale,
        target_dtype=torch.float16,
    ).build()
    with torch.no_grad():
        for role in ("query", "key", "value", "output"):
            torch.nn.init.eye_(_weight(getattr(layer.projector, role + "_model")))
    q = torch.zeros(1, 1, 24, dtype=torch.float16, requires_grad=True)
    source = q.new_zeros(1, 2, 24)
    source[0, :, 0] = q.new_tensor([amplitude, -amplitude])
    source.requires_grad_()
    out, _, _ = layer(q, source, source)
    gradients = torch.autograd.grad(out[0, 0, 0], (q, source, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in gradients)
    # Opposite keys give a slope of scale * amplitude / norm_floor.
    assert gradients[0][0, 0, 0].item() == pytest.approx(
        scale * amplitude * 32, rel=0.005
    )
