"""Independent references for visibility, sparse simplex maps and their derivatives."""

import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from emperor import attention
from tests.support.attention import build_attention_config


def configured(**options):
    cfg = build_attention_config(
        attention.SelfAttentionConfig,
        embedding_dim=4,
        num_heads=2,
        batch_size=2,
        target_sequence_length=7,
        source_sequence_length=7,
        batch_first_flag=True,
        return_attention_weights_flag=True,
    )
    return replace(cfg, **options)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("per_head", [False, True])
def test_window_counts_each_visible_key_once_and_masks_before_normalization(
    causal, per_head
):
    layer = (
        configured(
            window_radius=2, global_positions=(1, 5), causal_attention_mask_flag=causal
        )
        .build()
        .double()
    )
    with torch.no_grad():
        # Force uniform content scores. Finite bias still affects the probability.
        for parameter in layer.projector.qkv_model.parameters():
            parameter.zero_()
    tokens = torch.randn(2, 7, 4, dtype=torch.double)
    padding = torch.tensor([[False] * 6 + [True], [False] * 5 + [True, True]])
    mask = torch.zeros(4 if per_head else 1, 7, 7, dtype=torch.double)
    mask[-1, :, 1] = -torch.inf
    mask[:, 0, 5] = math.log(3)
    mask[:, 4] = -torch.inf
    pair = mask if per_head else mask[0]
    layer.validate_attention_masks(tokens, tokens, padding, pair)
    _, weights, _ = layer(
        tokens, tokens, tokens, k_padding_mask=padding, attention_mask=pair
    )
    reference = torch.zeros_like(weights)
    for batch in range(2):
        for head in range(2):
            for i in range(7):
                row = reference[batch, head, i]
                for j in range(7):
                    bias = mask[batch * 2 + head if per_head else 0, i, j]
                    if padding[batch, j] or (causal and j > i):
                        continue
                    if i in (1, 5) or j in (1, 5) or abs(i - j) <= 2:
                        row[j] = math.exp(bias.item())
                if row.sum() > 0:
                    row /= row.sum()
    torch.testing.assert_close(weights, reference, atol=2e-15, rtol=2e-15)
    assert torch.isfinite(weights).all()
    assert not weights[:, :, 4].any()


def test_window_and_sparse_normalization_preserve_short_prefix_and_noncontiguous_layout():
    cfg = configured(
        window_radius=1,
        global_positions=(0, 6),
        causal_attention_mask_flag=True,
        normalizer=attention.AttentionNormalizerOptions.ENTMAX,
        batch_first_flag=False,
    )
    layer = cfg.build().double()
    x = torch.randn(2, 5, 4, dtype=torch.double).transpose(0, 1).requires_grad_()
    out, weights, _ = layer(x, x, x)
    assert out.shape == x.shape
    assert not weights.triu(1).any()
    assert not weights[:, :, 4, 1:3].any()
    altered = x.detach().clone()
    altered[3:] += 30
    torch.testing.assert_close(out[:3], layer(altered, altered, altered)[0][:3])
    gradient = torch.autograd.grad(out[:3].sum(), x)[0]
    assert not gradient[3:].any()
    assert gradient[:3].abs().sum() > 0


def solve_row(scores, alpha):
    finite = [s for s in scores if math.isfinite(s)]
    if not finite:
        return [0.0] * len(scores)
    centered = [x - max(finite) for x in scores]
    if alpha == 1:
        exps = [math.exp(x) for x in centered]
        return [v / sum(exps) for v in exps]
    scaled = [(alpha - 1) * s for s in centered]
    lo, hi = -1.0, 0.0
    for _ in range(96):
        threshold = (lo + hi) / 2
        total = sum(max(0.0, x - threshold) ** (1 / (alpha - 1)) for x in scaled)
        if total < 1:
            hi = threshold
        else:
            lo = threshold
    return [max(0.0, x - lo) ** (1 / (alpha - 1)) for x in scaled]


@pytest.mark.parametrize(
    "name,alpha",
    [
        ("SPARSEMAX", 2.0),
        ("ENTMAX", 2.0),
        ("ENTMAX", 1.5),
        ("ENTMAX", 1.3),
        ("ENTMAX", 1.0),
        ("SOFTMAX", 1.0),
    ],
)
def test_simplex_and_vjp_match_scalar_threshold_oracle(name, alpha):
    cfg = configured(
        normalizer=getattr(attention.AttentionNormalizerOptions, name),
        entmax_alpha=alpha if name == "ENTMAX" else None,
    )
    layer = cfg.build().double()
    neg_inf = -math.inf
    scores = torch.tensor(
        [
            [1.0, 1.0, -8.0, neg_inf],
            [-0.2, 0.25, 0.3, 0.11],
            [neg_inf] * 4,
            [1e180, -1e180, neg_inf, 3.0],
            [neg_inf, 0.01, neg_inf, neg_inf],
        ],
        requires_grad=True,
        dtype=torch.double,
    )
    weights = layer.processor._compute_normalized_attention_weights(scores)
    expected = torch.tensor(
        [solve_row(row, alpha) for row in scores.tolist()], dtype=scores.dtype
    )
    torch.testing.assert_close(weights, expected, rtol=2e-12, atol=2e-12)
    assert not weights[scores.isneginf()].any()
    upstream = torch.linspace(-1, 1, scores.numel(), dtype=scores.dtype).reshape_as(
        scores
    )
    gradient = torch.autograd.grad(weights, scores, upstream)[0]
    slopes = torch.where(expected > 0, expected.pow(2 - alpha), 0.0)
    mean = (upstream * slopes).sum(-1, keepdim=True) / slopes.sum(
        -1, keepdim=True
    ).clamp_min(1.0)
    torch.testing.assert_close(
        gradient, (upstream - mean) * slopes, atol=3e-12, rtol=3e-12
    )


@pytest.mark.parametrize("alpha", [1.5, 1.42, 2.0])
def test_entmax_gradcheck_and_reduced_precision(alpha):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.ENTMAX, entmax_alpha=alpha
    ).build()
    normalize = layer.processor._compute_normalized_attention_weights
    scores = torch.tensor(
        [[0.23, 0.51, -1.7, -0.05], [0.86, 0.13, -0.68, 0.016]],
        dtype=torch.double,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        normalize, (scores,), eps=1e-6, atol=1e-5, rtol=1e-4
    )
    for dtype in (torch.float16, torch.bfloat16):
        actual = normalize(scores.detach().to(dtype))
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.double(), normalize(scores), atol=0.006, rtol=0.006
        )


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"window_radius": True}, "window_radius"),
        ({"window_radius": -1}, "window_radius"),
        ({"global_positions": (0,)}, "window_radius"),
        ({"window_radius": 1, "global_positions": (7,)}, "global_positions"),
        ({"window_radius": 1, "global_positions": (2, 2)}, "global_positions"),
        ({"window_radius": 1, "global_positions": [0]}, "global_positions"),
        ({"window_radius": 1, "zero_attention_flag": True}, "window"),
        ({"normalizer": "softmax"}, "normalizer"),
        ({"entmax_alpha": 1.5}, "entmax_alpha"),
    ],
)
def test_bad_policy_is_rejected_before_projection_rng(options, reason):
    cfg = configured(**options)
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=reason):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("alpha", [True, float("nan"), 0.9, 2.01])
def test_entmax_alpha_bounds(alpha):
    cfg = configured(
        normalizer=attention.AttentionNormalizerOptions.ENTMAX, entmax_alpha=alpha
    )
    with pytest.raises((TypeError, ValueError), match="entmax_alpha"):
        cfg.build()


def test_window_rejects_unrelated_or_static_inputs_in_preflight_and_execution():
    cfg = configured(
        window_radius=0,
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )
    layer = cfg.build()
    x = torch.randn(2, 5, 4)
    _, weights, _ = layer(x, x, x)
    torch.testing.assert_close(weights, torch.eye(5).expand(2, 2, 5, 5))
    other = x.clone()
    with pytest.raises(ValueError, match="window"):
        layer.validate_attention_masks(x, other, None, None)
    with pytest.raises(ValueError, match="window"):
        layer(x, other, other)
    with pytest.raises(ValueError, match="window"):
        layer(x, x, x, static_k=torch.randn(4, 5, 2))


@pytest.mark.parametrize("role", ["query", "key", "value", "output", "projection"])
def test_grouped_projection_cannot_bypass_a_local_window(role):
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    cfg = configured(
        window_radius=1,
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )
    setattr(cfg, role + "_model_config", grouped_projection_model_config())
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=role + "_model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("mask_name", ["pair", "padding"])
@pytest.mark.parametrize("window", [True, False])
def test_nonfinite_active_bias_is_rejected_by_both_entrypoints(bad, mask_name, window):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX,
        window_radius=1 if window else None,
    ).build()
    x = torch.randn(2, 5, 4)
    padding = torch.zeros(2, 5) if mask_name == "padding" else None
    pair = torch.zeros(5, 5) if mask_name == "pair" else None
    (padding if pair is None else pair)[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        layer.validate_attention_masks(x, x, padding, pair)
    with pytest.raises(ValueError, match="finite"):
        layer(x, x, x, padding, pair)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [1.5, 1.95, 2.0])
def test_long_masked_rows_have_exact_zeros_and_ties_preserve_mass(dtype, alpha):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.ENTMAX, entmax_alpha=alpha
    ).build()
    weights = layer.processor._compute_normalized_attention_weights
    scores = torch.zeros(2, 2048, dtype=dtype)
    scores[0, 1:] = -torch.inf
    scores[1, 1:] = -2.0
    scores.requires_grad_()
    actual = weights(scores)
    assert not actual[:, 1:].any()
    assert torch.equal(actual[:, 0], torch.ones_like(actual[:, 0]))
    assert not torch.autograd.grad(actual[:, 0].sum(), scores)[0].any()
    equal = weights(torch.zeros(1, 16384, dtype=dtype))
    torch.testing.assert_close(
        equal.sum(),
        equal.new_tensor(1.0),
        rtol=0,
        atol=5e-7 if dtype == torch.float32 else 1e-14,
    )


@pytest.mark.parametrize("heads", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_composed_finite_additive_bias_overflow_fails_preflight_before_projection(
    heads, sign
):
    layer = configured().build()
    x = torch.randn(2, 7, 4)
    bias = sign * torch.finfo(x.dtype).max
    padding = torch.zeros(2, 7)
    padding[1, -1] = bias
    pair = torch.zeros((4, 7, 7) if heads else (7, 7))
    pair[..., 0, -1] = bias
    reason = r"^Combined attention bias exceeds the query dtype range\.$"
    with pytest.raises(ValueError, match=reason):
        layer.validate_attention_masks(x, x, padding, pair)
    with pytest.raises(ValueError, match=reason):
        layer(x, x, x, k_padding_mask=padding, attention_mask=pair)
    # Large finite biases in different positions do not overflow.
    padding[1, -1] = 0
    padding[1, -2] = bias
    out = layer(x, x, x, k_padding_mask=padding, attention_mask=pair)[0]
    assert out.isfinite().all()


def test_bias_overflow_checks_distinguish_samples_and_broadcast_shared_masks():
    # A synthetic slot makes the one real key's bias observable.
    layer = configured(num_heads=1, zero_attention_flag=True).build()
    tokens = torch.randn(2, 1, 4)
    limit = torch.finfo(tokens.dtype).max
    # Each example independently receives a single extreme additive bias.
    padding = torch.tensor([[limit], [0.0]])
    pair = torch.tensor([[[0.0]], [[limit]]])
    for edges in (pair, pair[:1]):
        layer.validate_attention_masks(tokens, tokens, padding, edges)
        out, weights, _ = layer(tokens, tokens, tokens, padding, edges)
        assert out.isfinite().all()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        assert weights[0, 0, 0, 0] == 1
    with pytest.raises(ValueError, match="Combined attention bias"):
        layer.validate_attention_masks(tokens, tokens, padding, pair[1:])


@pytest.mark.parametrize(
    "family",
    [
        attention.IndependentAttentionConfig,
        attention.SelfAttentionConfig,
        attention.LinearAttentionConfig,
    ],
)
@pytest.mark.parametrize("cross", [False, True])
def test_hard_excluded_nonfinite_source_does_not_poison_reads_or_gradients(
    family, cross
):
    cfg = build_attention_config(
        family,
        batch_size=2,
        num_heads=2,
        embedding_dim=4,
        target_sequence_length=7,
        source_sequence_length=7,
        batch_first_flag=True,
        self_attention_projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )
    model = cfg.build()
    source = torch.randn(2, 7, 4)
    padding = torch.tensor(
        [[False, True, False, True, False, False, False], [True] * 7]
    )
    source[padding] = torch.tensor([torch.nan, torch.inf, -torch.inf, 0])
    source.requires_grad_(True)
    q = torch.randn(2, 4, 4) if cross else source
    out = model(q, source, source, k_padding_mask=padding)[0]
    assert out.isfinite().all()
    loss = out.square().sum() if cross else out[~padding].square().sum()
    gradients = torch.autograd.grad(loss, (source, *model.parameters()))
    assert not gradients[0][padding].any()
    assert all(gradient.isfinite().all() for gradient in gradients)


def test_overflow_during_padding_conversion_cannot_become_a_hard_exclusion():
    model = configured(target_dtype=torch.float16).build()
    x = torch.randn(2, 7, 4, dtype=torch.float16)
    padding = torch.full((2, 7), -1e18)
    expected = model(x, x, x)
    actual = model(x, x, x, k_padding_mask=padding)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    padding[0, 0] = 0
    with pytest.raises(ValueError, match="bias"):
        model.validate_attention_masks(x, x, padding, None)
    with pytest.raises(ValueError, match="bias"):
        model(x, x, x, k_padding_mask=padding)


@pytest.mark.parametrize("radius", [2**63, 2**64])
def test_oversized_window_radius_covers_entire_sequence(radius):
    layer = configured(window_radius=radius).build()
    baseline = configured().build()
    baseline.load_state_dict(layer.state_dict())
    x = torch.randn(2, 5, 4)
    torch.testing.assert_close(layer(x, x, x), baseline(x, x, x), atol=0, rtol=0)


@pytest.mark.parametrize(
    "normalizer",
    [
        None,
        attention.AttentionNormalizerOptions.SPARSEMAX,
        attention.AttentionNormalizerOptions.ENTMAX,
    ],
)
@pytest.mark.parametrize("autocast", [False, True])
def test_reduced_precision_high_scores_and_empty_rows_keep_finite_gradients(
    normalizer, autocast
):
    from emperor.linears import LinearLayerConfig

    cfg = configured(
        target_dtype=torch.float32 if autocast else torch.float16,
        window_radius=2,
        normalizer=normalizer,
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
        **{
            name + "_model_config": LinearLayerConfig(bias_flag=False)
            for name in ("query", "key", "value", "output")
        },
    )
    layer = cfg.build()
    with torch.no_grad():
        for parameter in layer.parameters():
            torch.nn.init.eye_(parameter)
    x = torch.full((2, 5, 4), 500.0, dtype=cfg.target_dtype, requires_grad=True)
    mask = torch.tensor([[False, True, False, True, False], [True] * 5])
    with torch.autocast("cpu", dtype=torch.float16, enabled=autocast):
        out, w, _ = layer(x, x, x, k_padding_mask=mask)
    assert w.isfinite().all() and out.isfinite().all()
    assert not out[1].any() and not w[1].any()
    assert torch.all(out[0] == 500)
    gradients = torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in gradients)


@pytest.mark.parametrize(
    "family",
    [
        attention.SelfAttentionConfig,
        attention.LinearAttentionConfig,
        attention.DifferentialAttentionConfig,
    ],
)
@pytest.mark.parametrize(
    ("dtype", "masked_value"),
    [
        (torch.float16, torch.finfo(torch.float16).max),
        (torch.float32, torch.finfo(torch.float32).max),
        (torch.float32, 1e38),
    ],
)
def test_maximum_finite_padding_cannot_overflow_live_reads(family, dtype, masked_value):
    from emperor.linears import LinearLayerConfig

    cfg = build_attention_config(
        family,
        batch_size=2,
        num_heads=2,
        embedding_dim=4,
        batch_first_flag=True,
        target_sequence_length=5,
        source_sequence_length=5,
        self_attention_projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )
    model = replace(
        cfg,
        target_dtype=dtype,
        **{
            name + "_model_config": LinearLayerConfig(bias_flag=False)
            for name in ("query", "key", "value", "output")
        },
    ).build()
    with torch.no_grad():
        for name in ("query", "key", "value"):
            getattr(model.projector, name + "_model").weight_params.copy_(
                torch.eye(4) * 3
            )
    x = torch.randn(2, 5, 4, dtype=dtype)
    padding = torch.tensor([[False, True, False, False, False]] * 2)
    expected = model(x, x, x, k_padding_mask=padding)[0]
    changed = x.masked_fill(padding[..., None], masked_value).requires_grad_()
    out = model(changed, changed, changed, k_padding_mask=padding)[0]
    torch.testing.assert_close(out[~padding], expected[~padding], rtol=0, atol=0)
    gradients = torch.autograd.grad(out[~padding].sum(), (changed, *model.parameters()))
    assert all(g.isfinite().all() for g in gradients)


def test_relative_logits_keep_float_accumulation_for_half_precision_attention():
    from emperor.embedding.relative import DynamicPositionalBiasConfig
    from emperor.linears import LinearLayerConfig

    cfg = configured(
        target_dtype=torch.float16,
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
        **{
            name + "_model_config": LinearLayerConfig(bias_flag=False)
            for name in ("query", "key", "value", "output")
        },
        relative_positional_embedding_config=DynamicPositionalBiasConfig(
            num_heads=2, embedding_dim=4, max_positions=7
        ),
    )
    layer = cfg.build()
    with torch.no_grad():
        for name in ("query", "key", "value", "output"):
            torch.nn.init.eye_(getattr(layer.projector, name + "_model").weight_params)
        layer.processor.relative_positional_embedding.relative_positional_embeddings.zero_()
    x = torch.full((2, 5, 4), 500.0, dtype=torch.float16, requires_grad=True)
    out, weights, _ = layer(x, x, x)
    assert weights.isfinite().all() and out.isfinite().all()
    assert torch.all(out == 500)
    gradients = torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in gradients)


def test_uniform_large_negative_bias_is_null_in_outputs_and_gradients():
    torch.manual_seed(283)
    layer = configured().build()
    x = torch.randn(2, 7, 4, requires_grad=True)
    bias = torch.full((2, 7), -1e100, dtype=torch.float64)
    layer.validate_attention_masks(x, x, bias, None)
    out, weights, _ = layer(x, x, x, bias)
    plain, probabilities, _ = layer(x, x, x)
    vjp = (torch.randn_like(plain), torch.randn_like(probabilities))
    inputs = (x, *layer.parameters())
    torch.testing.assert_close((out, weights), (plain, probabilities), rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad((out, weights), inputs, vjp),
        torch.autograd.grad((plain, probabilities), inputs, vjp),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "family",
    [
        attention.SelfAttentionConfig,
        attention.DifferentialAttentionConfig,
        attention.IndependentAttentionConfig,
        attention.SynthesizerAttentionConfig,
    ],
)
@pytest.mark.parametrize("per_head", [False, True])
def test_globally_excluded_pair_columns_are_not_read_as_live_sources(family, per_head):
    torch.manual_seed(329)
    config = build_attention_config(
        family,
        embedding_dim=4,
        num_heads=2,
        batch_size=2,
        target_sequence_length=3,
        source_sequence_length=5,
        batch_first_flag=True,
        self_attention_projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )
    layer = config.build()
    q = torch.randn(2, 3, 4)
    source = torch.randn(2, 5, 4)
    mask = torch.zeros(3, 5, dtype=torch.bool)
    mask[:, 1] = True
    if per_head:
        mask = mask.repeat(4, 1, 1)
        mask[2:, :, 3] = True
        mask[3, 0, 3] = False  # This token remains live for one query in one head.
    reference = layer(q, source, source, attention_mask=mask)[0]
    source[:, 1] = torch.tensor([torch.nan, torch.inf, -torch.inf, 0])
    source.requires_grad_()
    out = layer(q, source, source, attention_mask=mask)[0]
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
    grads = torch.autograd.grad(
        (out * torch.randn_like(out)).sum(), (source, *layer.parameters())
    )
    assert all(g.isfinite().all() for g in grads)
    assert not grads[0][:, 1].count_nonzero()
    if per_head:
        assert grads[0][1, 3].count_nonzero()


@pytest.mark.parametrize("mode", ["ordinary", "cosine", "grouped", "table"])
@pytest.mark.parametrize("pairwise", [True, False])
def test_large_representable_row_bias_preserves_relative_scores_and_finite_bias_gradients(
    mode, pairwise
):
    torch.manual_seed(452)
    cfg = configured()
    if mode == "cosine":
        cfg.score_mode = attention.AttentionScoreOptions.COSINE
    if mode == "grouped":
        cfg.num_key_value_heads = 1
    if mode == "table":
        cfg = build_attention_config(
            attention.SynthesizerAttentionConfig,
            embedding_dim=4,
            num_heads=2,
            batch_size=2,
            target_sequence_length=7,
            source_sequence_length=7,
            batch_first_flag=True,
        )
        cfg.return_attention_weights_flag = True
    layer = cfg.build()
    x = torch.randn(2, 5, 4, requires_grad=True)
    shape = (5, 5) if pairwise else (2, 5)
    hard = torch.zeros(shape, dtype=torch.bool)
    hard[..., 0] = True
    shifted = torch.full(shape, -1e20).masked_fill(hard, -torch.inf).requires_grad_()
    centered = torch.zeros(shape).masked_fill(hard, -torch.inf).requires_grad_()
    key = "attention_mask" if pairwise else "k_padding_mask"
    result = layer(x, x, x, **{key: shifted})[:2]
    reference = layer(x, x, x, **{key: centered})[:2]
    torch.testing.assert_close(result, reference, atol=0, rtol=0)
    vjp = tuple(torch.randn_like(item) for item in result)
    torch.testing.assert_close(
        torch.autograd.grad(result, (x, shifted), vjp),
        torch.autograd.grad(reference, (x, centered), vjp),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("static", ["k", "v", "kv"])
@pytest.mark.parametrize("pair", [False, True])
def test_padded_static_heads_and_dynamic_complement_do_not_read_excluded_values(
    static, pair
):
    torch.manual_seed(174)
    layer = configured(
        projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE
    ).build()
    q = torch.randn(2, 3, 4, requires_grad=True)
    s = 5
    context = torch.randn(2, s if static != "kv" else 4, 4)
    pad = torch.zeros(2, s, dtype=torch.bool)
    pad[0, -1] = True
    pad[1, 2:4] = True
    invalid = pad.repeat_interleave(2, dim=0).unsqueeze(-1)
    if static != "kv":
        context[pad] = torch.nan
    inputs = {
        "static_" + k: torch.randn(4, s, 2)
        .masked_fill(invalid, torch.nan)
        .requires_grad_()
        for k in static
    }
    if pair:
        inputs["attention_mask"] = invalid.transpose(-1, -2).expand(4, 3, s)
    else:
        inputs["k_padding_mask"] = pad
    context.requires_grad_()
    out, weights, _ = layer(q, context, context, **inputs)
    assert out.isfinite().all() and weights.isfinite().all()
    inputs_to_check = (q, *(inputs["static_" + k] for k in static))
    if static != "kv":
        inputs_to_check = (*inputs_to_check, context)
    gradients = torch.autograd.grad(
        (out * torch.randn_like(out)).sum(), inputs_to_check
    )
    assert all(grad.isfinite().all() for grad in gradients)
    assert all(
        not grad[invalid.squeeze(-1)].count_nonzero()
        for grad in gradients[1 : 1 + len(static)]
    )
    if static != "kv":
        assert not gradients[-1][pad].count_nonzero()


@pytest.mark.parametrize("alpha", [1.3, 1.5, 2.0])
@pytest.mark.parametrize("source_length", [1, 7])
def test_rectangular_and_singleton_probabilities_normalize_only_over_keys(
    alpha, source_length
):
    """Distinguish query rows, keys and flattened heads, including empty support."""
    layer = (
        configured(
            normalizer=attention.AttentionNormalizerOptions.ENTMAX, entmax_alpha=alpha
        )
        .build()
        .double()
    )
    raw = torch.arange(4 * 2 * source_length, dtype=torch.float64)
    logits = (0.25 * raw.cos()).reshape(4, 2, source_length)
    logits[1, 0] = -torch.inf
    logits[2, 1, 1::2] = -torch.inf
    logits.requires_grad_()
    actual = layer.processor._compute_normalized_attention_weights(logits)
    reference = torch.tensor(
        [[solve_row(row, alpha) for row in head] for head in logits.tolist()],
        dtype=raw.dtype,
    )
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-12)
    sensitivity = raw.sin().reshape_as(logits)
    slopes = torch.where(reference > 0, reference.pow(2 - alpha), 0)
    mean = (sensitivity * slopes).sum(-1, keepdim=True) / slopes.sum(
        -1, keepdim=True
    ).clamp_min(1.0)
    vjp = torch.autograd.grad(actual, logits, sensitivity)[0]
    torch.testing.assert_close(
        vjp, (sensitivity - mean) * slopes, rtol=3e-12, atol=3e-12
    )


@pytest.mark.parametrize(
    "alpha,dtype,iterations",
    [
        (1.5, torch.float32, 0),
        (2.0, torch.float32, 0),
        (1.23, torch.float32, 26),
        (1.23, torch.float64, 55),
    ],
)
def test_normalization_key_scans_and_device_follow_the_requested_algorithm(
    alpha, dtype, iterations
):
    from torch.utils._python_dispatch import TorchDispatchMode

    class ScanTrace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.scans = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.log1p.default, torch.ops.aten.sort.default):
                self.scans.append(func)
            return func(*args, **(kwargs or {}))

    layer = (
        configured(
            normalizer=attention.AttentionNormalizerOptions.ENTMAX,
            entmax_alpha=alpha,
            window_radius=1,
            global_positions=(0,),
        )
        .build()
        .to(dtype=dtype)
    )
    tokens = torch.randn(2, 5, 4, dtype=dtype)
    # Runtime allocations must follow existing tensors even if the default changes.
    with torch.device("meta"), ScanTrace() as trace:
        output, probabilities, _ = layer(tokens, tokens, tokens)
    if iterations:
        # Bisection also evaluates the probabilities at the final threshold.
        assert trace.scans == [torch.ops.aten.log1p.default] * (iterations + 1)
    else:
        assert trace.scans == [torch.ops.aten.sort.default]
    assert output.device == probabilities.device == tokens.device
    torch.testing.assert_close(probabilities.sum(-1), tokens.new_ones(2, 2, 5))


@pytest.mark.parametrize("top,tail", [(9, 2), (5, 11), (7, 35), (3, 1)])
def test_sparsemax_roundoff_cannot_give_excluded_ties_a_full_derivative(top, tail):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    # These float32 tails round below the exact threshold -1/top.
    boundary = torch.tensor(-1 / top)
    assert boundary.item() <= -1 / top
    logits = torch.cat((torch.zeros(top), boundary.expand(tail))).requires_grad_()
    weights = layer.processor._compute_normalized_attention_weights(
        logits.unsqueeze(0)
    )[0]
    torch.testing.assert_close(weights[:top], torch.full((top,), 1 / top))
    assert not weights[top:].any()
    assert not torch.autograd.grad(weights[top:].sum(), logits)[0].any()


def test_sparsemax_reduced_precision_backward_accumulates_the_support_mean_in_float():
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    logits = torch.zeros(1, 2, dtype=torch.float16, requires_grad=True)
    weights = layer.processor._compute_normalized_attention_weights(logits)
    cotangent = logits.new_tensor([[60000.0, 20000.0]])
    gradient = torch.autograd.grad(weights, logits, cotangent)[0]
    torch.testing.assert_close(
        gradient, logits.new_tensor([[20000.0, -20000.0]]), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "margin,active,inactive", [(2**-22, 1, 11), (6 * 2**-23, 3, 1)]
)
def test_entmax_nearby_support_is_independent_of_long_inactive_tails(
    margin, active, inactive
):
    layer = configured(normalizer=attention.AttentionNormalizerOptions.ENTMAX).build()
    logits = torch.tensor(
        [0.0] + [-2.0 + margin] * active + [-4.0] * inactive, requires_grad=True
    )
    weights = layer.processor._compute_normalized_attention_weights(
        logits.unsqueeze(0)
    )[0]
    assert weights[1 : active + 1].gt(0).all() and not weights[-inactive:].any()
    gradient = torch.autograd.grad(weights[1:].sum(), logits)[0]
    assert gradient[1 : active + 1].gt(0).all() and not gradient[-inactive:].any()


@pytest.mark.parametrize("top, tail", [(4, 11), (1, 255), (1, 1023), (25, 15), (9, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("side", [-1, 0, 1])
def test_sparsemax_detects_one_ulp_across_the_support_boundary(top, tail, dtype, side):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    # With top equal maxima, -1/top is the exact boundary. The near-tie
    # probability above it is the excess divided among all active entries.
    boundary = torch.tensor(-1 / top, dtype=dtype)
    near = boundary
    if side:
        near = torch.nextafter(
            boundary, torch.tensor(float(side) * torch.inf, dtype=dtype)
        )
    x = torch.cat((torch.zeros(top, dtype=dtype), near.expand(tail))).requires_grad_()
    weights = layer.processor._compute_normalized_attention_weights(x.unsqueeze(0))[0]
    grad = torch.autograd.grad(weights[top:].sum(), x)[0]
    gap = Fraction.from_float(near.item()) + Fraction(1, top)
    expected = float(max(0, gap) * top / (top + tail))
    torch.testing.assert_close(
        weights[top:], torch.full_like(weights[top:], expected), atol=0, rtol=2e-6
    )
    if gap <= 0:
        assert not grad.any()
    else:
        torch.testing.assert_close(
            grad[:top], torch.full_like(grad[:top], -tail / (top + tail))
        )
        torch.testing.assert_close(
            grad[top:], torch.full_like(grad[top:], top / (top + tail))
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("top", [1, 2])
@pytest.mark.parametrize("offset", [0.125, -0.125])
def test_shifted_sparsemax_preserves_active_bias_and_its_gradient(dtype, top, offset):
    model = (
        configured(normalizer=attention.AttentionNormalizerOptions.SPARSEMAX)
        .build()
        .to(dtype=dtype)
    )
    with torch.no_grad():
        for parameter in model.projector.qkv_model.parameters():
            parameter.zero_()
    # Subtracting the row maximum in this dtype can round the last
    # difference to exactly -1/top, even though its probability is positive.
    threshold = torch.tensor(offset, dtype=dtype)
    active = torch.nextafter(threshold, threshold.new_tensor(torch.inf))
    logits = [offset + 1 / top] * top + [active.item()]
    bias = torch.tensor([logits] * (top + 1), dtype=dtype, requires_grad=True)
    x = torch.zeros(1, top + 1, 4, dtype=dtype)
    _, weights, _ = model(x, x, x, attention_mask=bias)
    prob = weights[0, 0, 0, -1]
    expected = (active - threshold) * top / (top + 1)
    torch.testing.assert_close(prob, expected, rtol=1e-6, atol=0)
    gradient = torch.autograd.grad(prob, bias)[0]
    torch.testing.assert_close(
        gradient[0], x.new_tensor([-1 / (top + 1)] * top + [top / (top + 1)])
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparsemax_keeps_the_small_residual_after_subtracting_one_third(dtype):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    top = torch.tensor(1 / 3, dtype=dtype)
    cutoff = Fraction(top.item()) - Fraction(1, 3)
    tail = top.new_tensor(float(cutoff))
    if Fraction(tail.item()) <= cutoff:
        tail = torch.nextafter(tail, top)
    # The exact gap at the rounded one-third is itself about eps squared.
    logits = torch.cat((top.expand(3), tail.expand(11))).requires_grad_()
    weights = layer.processor._compute_normalized_attention_weights(logits[None])[0]
    expected = float((Fraction(tail.item()) - cutoff) * 3 / 14)
    torch.testing.assert_close(
        weights[3:], tail.new_full((11,), expected), atol=0, rtol=2e-6
    )
    gradient = torch.autograd.grad(weights[3:].sum(), logits)[0]
    torch.testing.assert_close(gradient, top.new_tensor([-11 / 14] * 3 + [3 / 14] * 11))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparsemax_uses_strict_support_for_unequal_scores_and_tied_tails(dtype):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    # The leading scores sum to 3.5. Subtracting 0.625 from each gives unit mass.
    logits = torch.tensor(
        [1.125, 0.875, 0.75, 0.75] + [0.625] * 11 + [-torch.inf],
        dtype=dtype,
        requires_grad=True,
    )
    weights = layer.processor._compute_normalized_attention_weights(logits[None])[0]
    expected = logits.new_tensor([0.5, 0.25, 0.125, 0.125] + [0.0] * 12)
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
    assert not torch.autograd.grad(weights[4:].sum(), logits)[0].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparsemax_resolves_tiny_positive_margins_independently_per_query(dtype):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    # Three equal maxima put the first cutoff at -5/4 - 1/3. In the last
    # query the first two scores sum to one, so its initial cutoff is zero.
    cutoff = Fraction(-5, 4) - Fraction(1, 3)
    near = torch.tensor(float(cutoff), dtype=dtype)
    if Fraction(near.item()) <= cutoff:
        near = torch.nextafter(near, near.new_zeros(()))
    tiny = torch.finfo(dtype).eps ** 2
    logits = torch.tensor(
        [
            [
                [-1.25] * 3 + [near.item()] * 8,
                [0.0] * 11,
                [0.75, 0.25, tiny] + [-torch.inf] * 8,
            ]
        ],
        dtype=dtype,
        requires_grad=True,
    )
    weights = layer.processor._compute_normalized_attention_weights(logits)[0]
    margin = Fraction(near.item()) - cutoff
    expected = logits.new_tensor([float(3 * margin / 11), 2 * tiny / 3])
    tails = torch.stack((weights[0, -1], weights[2, 2]))
    torch.testing.assert_close(tails, expected, atol=0, rtol=2e-6)
    gradient = torch.autograd.grad(tails.sum(), logits)[0]
    torch.testing.assert_close(
        gradient[0],
        logits.new_tensor(
            [
                [-1 / 11] * 10 + [10 / 11],
                [0.0] * 11,
                [-1 / 3, -1 / 3, 2 / 3] + [0.0] * 8,
            ]
        ),
    )


@pytest.mark.parametrize(
    "dtype,count",
    [
        (torch.float32, 59),
        (torch.float32, 257),
        (torch.float32, 5187),
        (torch.float64, 28323),
    ],
)
def test_sparsemax_keeps_the_derivative_above_a_rounded_reciprocal(dtype, count):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.SPARSEMAX
    ).build()
    top = torch.tensor(1 / count, dtype=dtype)
    cutoff = Fraction(top.item()) - Fraction(1, count)
    near = top.new_tensor(float(cutoff))
    if Fraction(near.item()) <= cutoff:
        near = torch.nextafter(near, top)
    logits = torch.cat((top.expand(count), near.expand(9))).requires_grad_()
    weights = layer.processor._compute_normalized_attention_weights(logits[None])[0]
    # The gap is tiny but the derivative of the positive tail is nearly one.
    expected = float((Fraction(near.item()) - cutoff) * count / (count + 9))
    torch.testing.assert_close(
        weights[count:], near.new_full((9,), expected), atol=0, rtol=2e-6
    )
    gradient = torch.autograd.grad(weights[count:].sum(), logits)[0]
    torch.testing.assert_close(
        gradient,
        top.new_tensor([-9 / (count + 9)] * count + [count / (count + 9)] * 9),
        atol=0,
        rtol=2e-6,
    )


@pytest.mark.parametrize(
    "alpha,leading,tail,cutoff",
    [(1.25, 16, 1, -2.0), (1.5, 4, 9, -1.0), (1.5, 4, 61, -1.0)],
)
def test_entmax_distinguishes_exact_cutoff_from_adjacent_scores(
    alpha, leading, tail, cutoff
):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions.ENTMAX, entmax_alpha=alpha
    ).build()
    # At the cutoff, the leading probabilities alone have mass one.
    assert leading * (-(alpha - 1) * cutoff) ** (1 / (alpha - 1)) == 1
    tied = torch.tensor(cutoff, dtype=torch.float32)
    nearby = torch.nextafter(tied, tied.new_tensor([-torch.inf, cutoff, torch.inf]))
    logits = torch.cat(
        (tied.new_zeros(3, leading), nearby[:, None].expand(-1, tail)), dim=-1
    ).requires_grad_()
    weights = layer.processor._compute_normalized_attention_weights(logits)
    gradient = torch.autograd.grad(weights[:, leading:].sum(), logits)[0]
    assert not weights[:2, leading:].any() and not gradient[:2].any()
    assert weights[2, leading:].gt(0).all() and gradient[2, leading:].gt(0).all()


@pytest.mark.parametrize("depth, extra_power", [(53, 48), (67, 55)])
def test_sparsemax_distinguishes_small_scores_that_tie_after_max_shift(
    depth, extra_power
):
    processor = (
        configured(normalizer=attention.AttentionNormalizerOptions.SPARSEMAX)
        .build()
        .processor
    )
    # The dyadic series including the repeated last term sums to one.
    # Adding five terms moves the threshold between consecutive powers.
    x = torch.tensor(
        [2.0**-i for i in range(1, depth + 1)]
        + [2.0**-depth]
        + [2.0**-extra_power] * 5,
        dtype=torch.float32,
        requires_grad=True,
    )
    last = extra_power + 3
    cutoff = (5 * 2.0**-extra_power - 2.0**-last) / (last + 5)
    assert 2.0 ** (-last - 1) < cutoff < 2.0**-last
    p = processor._compute_normalized_attention_weights(x[None])[0]
    torch.testing.assert_close(
        p, (x.double() - cutoff).clamp_min(0).float(), rtol=2e-6, atol=0
    )
    inactive = p[last : depth + 1].sum()
    assert not torch.autograd.grad(inactive, x, retain_graph=True)[0].any()
    (grad,) = torch.autograd.grad(p[last - 1], x)
    expected = (x.double() > cutoff).float() * (-1 / (last + 5))
    expected[last - 1] += 1
    torch.testing.assert_close(grad, expected, rtol=2e-6, atol=0)


@pytest.mark.parametrize("dtype,bits", [(torch.float32, 24), (torch.float64, 53)])
@pytest.mark.parametrize("policy", ["SPARSEMAX", "ENTMAX"])
def test_sparse_support_preserves_one_missing_bit_of_unit_mass(dtype, bits, policy):
    layer = configured(
        normalizer=attention.AttentionNormalizerOptions[policy],
        entmax_alpha=2.0 if policy == "ENTMAX" else None,
    ).build()
    # The exact sum is one minus 2**(-2*bits). Each of the four positions
    # gains one quarter of that missing mass in the simplex projection.
    unit = 2.0 ** (-bits)
    x = torch.tensor(
        [[1 - 2 * unit, unit, unit - unit * unit, 0]],
        dtype=dtype,
        requires_grad=True,
    )
    p = layer.processor._compute_normalized_attention_weights(x)
    assert p[0, -1].item() == unit * unit / 4
    (gradient,) = torch.autograd.grad(p[0, -1], x)
    torch.testing.assert_close(
        gradient, x.new_tensor([[-0.25, -0.25, -0.25, 0.75]]), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("policy", ["SPARSEMAX", "ENTMAX"])
@pytest.mark.parametrize("causal", [True, False])
def test_sparse_support_never_centers_on_an_excluded_key(dtype, policy, causal):
    layer = (
        configured(
            causal_attention_mask_flag=causal,
            normalizer=attention.AttentionNormalizerOptions[policy],
            entmax_alpha=2.0 if policy == "ENTMAX" else None,
        )
        .build()
        .to(dtype=dtype)
    )
    with torch.no_grad():
        for parameter in layer.projector.qkv_model.parameters():
            parameter.zero_()
    tokens = torch.randn(1, 2, 4, dtype=dtype, requires_grad=True)
    mask = tokens.new_tensor([[-0.9, 0.0 if causal else -torch.inf], [0.0, 0.0]])
    output, weights, _ = layer(tokens, tokens, tokens, attention_mask=mask)
    reference = mask.new_tensor([[1.0, 0.0], [0.5, 0.5]]).expand_as(weights)
    torch.testing.assert_close(weights, reference, rtol=0, atol=0)
    assert output.isfinite().all()
    (gradient,) = torch.autograd.grad(output.sum() + weights[..., 0].sum(), tokens)
    assert gradient.isfinite().all()
