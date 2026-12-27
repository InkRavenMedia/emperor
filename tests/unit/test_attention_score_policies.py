"""Independent references for visibility, sparse simplex maps and their derivatives."""

import math
from dataclasses import replace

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
