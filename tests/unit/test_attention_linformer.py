"""Linformer with explicit feature-first, head-specific source compression."""

import math
from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.support.attention import build_attention_config


def configured(**options):
    linear = LinearLayerConfig(bias_flag=True)
    cfg = build_attention_config(
        attention.LinformerAttentionConfig,
        embedding_dim=4,
        num_heads=2,
        batch_size=3,
        target_sequence_length=7,
        source_sequence_length=9,
        query_key_projection_dim=6,
        value_projection_dim=8,
        batch_first_flag=True,
    )
    cfg.target_dtype = torch.float64
    cfg.projection_model_config = None
    cfg.query_model_config = cfg.key_model_config = linear
    cfg.value_model_config = cfg.output_model_config = linear
    cfg.rank = 3
    return replace(cfg, **options)


def _affine(x, layer):
    return x @ layer.weight_params + layer.bias_params


def _reference(layer, q, k, v, padding):
    projector = layer.projector
    b, t, _ = q.shape
    s = k.size(1)
    query = _affine(q, projector.query_model).reshape(b, t, 2, 3)
    key = _affine(k, projector.key_model).reshape(b, s, 2, 3)
    value = _affine(v, projector.value_model).reshape(b, s, 2, 4)
    output = []
    for h in range(2):
        i = 0 if layer.cfg.share_heads_flag else h
        key_matrix = layer.processor.key_compression[i, :, :s]
        value_matrix = layer.processor.value_compression[i, :, :s]
        valid = (~padding).unsqueeze(-1)
        compact_k = key_matrix @ (key[:, :, h] * valid)
        compact_v = value_matrix @ (value[:, :, h] * valid)
        logits = query[:, :, h] @ compact_k.transpose(1, 2) / math.sqrt(3)
        output.append(logits.softmax(-1) @ compact_v)
    return _affine(torch.cat(output, -1), projector.output_model)


@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize("source", [1, 2, 6, 9])
@pytest.mark.parametrize("batch_first", [False, True])
def test_linformer_independent_time_matrices_capacity_padding_and_vjp(
    share, source, batch_first
):
    torch.manual_seed(726)
    layer = configured(share_heads_flag=share, batch_first_flag=batch_first).build()
    q = torch.randn(2, 4, 5, dtype=torch.double).transpose(1, 2).requires_grad_()
    k = torch.randn(2, source, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    padding = torch.zeros(2, source, dtype=torch.bool)
    padding[0, 1::2] = True
    padding[1] = True
    assert layer.processor.key_compression.shape == (1 if share else 2, 3, 9)
    assert layer.processor.key_compression is not layer.processor.value_compression
    with torch.no_grad():
        for p in (layer.projector.value_model, layer.projector.key_model):
            p.bias_params.fill_(1.0)
    args = (q, k, v) if batch_first else tuple(x.transpose(0, 1) for x in (q, k, v))
    layer.validate_attention_masks(args[0], args[1], padding, None)
    out, weights, loss = layer(*args, padding)
    assert weights is loss is None
    if not batch_first:
        out = out.transpose(0, 1)
    expected = _reference(layer, q, k, v, padding)
    torch.testing.assert_close(out, expected, rtol=2e-11, atol=2e-12)
    roots = (q, k, v, *layer.parameters())
    vjp = torch.randn_like(out)
    actual = torch.autograd.grad(out, roots, vjp)
    torch.testing.assert_close(
        actual, torch.autograd.grad(expected, roots, vjp), rtol=3e-10, atol=2e-11
    )
    assert not actual[1][padding].count_nonzero()
    assert not actual[2][padding].count_nonzero()
    for matrix in (layer.processor.key_compression, layer.processor.value_compression):
        gradient = next(g for x, g in zip(roots, actual, strict=True) if x is matrix)
        assert not gradient[:, :, source:].count_nonzero()


def test_feature_projection_before_compression_preserves_bias_and_padded_index():
    layer = configured(
        rank=1,
        embedding_dim=1,
        num_heads=1,
        query_key_projection_dim=0,
        value_projection_dim=0,
    ).build()
    with torch.no_grad():
        layer.projector.output_model.weight_params.fill_(1)
        layer.projector.output_model.bias_params.zero_()
        layer.projector.value_model.weight_params.fill_(1)
        layer.projector.value_model.bias_params.fill_(2)
        layer.processor.value_compression[0, 0, :3] = torch.tensor([1.0, 40.0, 3.0])
    x = torch.tensor(
        [[-2.0], [torch.nan], [1.0]], dtype=torch.double, requires_grad=True
    )
    pad = torch.tensor([0.0, -torch.inf, 0.0], dtype=x.dtype)
    result = layer(x, x, x, pad)[0]
    # 1*(-2+2) + 3*(1+2) = 9. Compressing first and adding bias gives 3.
    torch.testing.assert_close(result, torch.full_like(x, 9.0))
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), x)[0],
        torch.tensor([[3.0], [0.0], [9.0]], dtype=x.dtype),
    )


@pytest.mark.parametrize("rank,expected", [(None, 64), (73, 73)])
def test_long_source_rank_cap_and_headwise_xavier_scale(rank, expected):
    torch.manual_seed(841)
    model = configured(source_sequence_length=73, rank=rank).build()
    assert model.processor.reshaper is model.reshaper
    limit = math.sqrt(6 / (73 + expected))
    for matrix in (model.processor.key_compression, model.processor.value_compression):
        assert matrix.shape == (2, expected, 73)
        # Both endpoints of the per-head uniform interval should be populated.
        for head in matrix.detach():
            assert -limit <= head.min().item() < -0.99 * limit
            assert 0.99 * limit < head.max().item() <= limit


def test_half_precision_compression_can_exceed_half_range_before_the_read():
    model = configured(
        rank=2,
        target_dtype=torch.float16,
        embedding_dim=1,
        num_heads=1,
        query_key_projection_dim=0,
        value_projection_dim=0,
    ).build()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.projector.value_model.weight_params.fill_(1)
        model.projector.output_model.weight_params.fill_(1)
        model.processor.value_compression[0, :, :2] = torch.tensor([[1, 1], [-1, 0]])
    query = torch.zeros(1, 1, dtype=torch.float16)
    source = torch.full((2, 1), 40000.0, dtype=query.dtype, requires_grad=True)
    result = model(query, source, source)[0]
    # Uniform slot probabilities average 80,000 and -40,000 into a finite read.
    torch.testing.assert_close(result, torch.full_like(query, 20000.0), atol=0, rtol=0)
    (gradient,) = torch.autograd.grad(result.sum(), source)
    torch.testing.assert_close(
        gradient, source.new_tensor([[0.0], [0.5]]), atol=0, rtol=0
    )


_RANK_ERROR = "rank must be a positive integer within the configured source capacity."
_EXTRA_SOURCES = "Summary attention does not support source memory, zero attention or key/value bias."


@pytest.mark.parametrize(
    "name,value,error,message",
    [
        ("rank", 0, ValueError, _RANK_ERROR),
        ("rank", 10, ValueError, _RANK_ERROR),
        ("rank", 1.5, ValueError, _RANK_ERROR),
        ("rank", True, ValueError, _RANK_ERROR),
        (
            "share_heads_flag",
            1,
            TypeError,
            "share_heads_flag must be a bool when supplied.",
        ),
        (
            "causal_attention_mask_flag",
            True,
            ValueError,
            "Global source compression cannot enforce causal visibility.",
        ),
        ("zero_attention_flag", True, ValueError, _EXTRA_SOURCES),
        ("add_key_value_bias_flag", True, ValueError, _EXTRA_SOURCES),
    ],
)
def test_linformer_invalid_early(name, value, error, message):
    before = torch.random.get_rng_state()
    with pytest.raises(error) as raised:
        configured(**{name: value}).build()
    assert str(raised.value) == message
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("which", ["pair", "bias", "static", "capacity"])
def test_linformer_unsupported_inputs(which):
    layer = configured().build()
    q, k = torch.ones(3, 4, dtype=torch.double), torch.ones(5, 4, dtype=torch.double)
    padding = pair = None
    if which == "static":
        with pytest.raises(ValueError, match="static"):
            layer(q, k, k, static_v=torch.ones(2, 5, 4, dtype=q.dtype))
        return
    if which == "pair":
        pair = torch.zeros(3, 5, dtype=torch.bool)
    elif which == "bias":
        padding = torch.ones(5, dtype=torch.double)
    else:
        k = torch.ones(10, 4, dtype=torch.double)
    with pytest.raises((ValueError, RuntimeError)):
        layer.validate_attention_masks(q, k, padding, pair)
    with pytest.raises((ValueError, RuntimeError)):
        layer(q, k, k, padding, pair)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_linformer_default_rank_restore_and_slot_dropout(dtype):
    torch.manual_seed(856)
    config = configured(target_dtype=dtype, rank=None, dropout_probability=1.0)
    layer = config.build()
    assert layer.processor.key_compression.shape == (2, 9, 9)
    x = torch.randn(2, 6, 4, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        layer.projector.output_model.bias_params.zero_()
    assert layer(x, x, x)[0].count_nonzero() == 0
    layer.eval()
    out, _, _ = layer(x, x, x)
    assert out.dtype == dtype and out.count_nonzero()
    other = config.build().eval()
    other.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(other(x, x, x)[0], out, rtol=0, atol=0)
    assert all(
        g.isfinite().all()
        for g in torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    )
