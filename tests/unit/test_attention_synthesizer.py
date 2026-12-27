"""Paper equations 2, 3 and 7 with independent cropped score references."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.support.attention import build_attention_config

MODES = ("FROZEN_RANDOM", "LEARNED", "FACTORIZED", "QUERY_CONDITIONED")


def synthesizer(mode="LEARNED", **options):
    linear = LinearLayerConfig(bias_flag=False)
    conditional = mode == "QUERY_CONDITIONED"
    cfg = build_attention_config(
        attention.SynthesizerAttentionConfig,
        embedding_dim=4,
        num_heads=2,
        target_sequence_length=7,
        source_sequence_length=6,
        batch_size=2,
        value_projection_dim=6,
        query_key_projection_dim=8 if conditional else 0,
        batch_first_flag=True,
    )
    cfg.mode = attention.SynthesizerModeOptions[mode]
    cfg.projection_model_config = None
    cfg.value_model_config = linear
    cfg.output_model_config = linear
    cfg.return_attention_weights_flag = True
    if conditional:
        cfg.query_model_config = linear
        cfg.score_model_config = linear
    if mode == "FACTORIZED":
        cfg.rank = 2
    return replace(cfg, **options)


def _matrix(model):
    (weight,) = model.parameters()
    return weight


def _reference(layer, mode, q, v, pair, pad, causal):
    b, t, _ = q.shape
    s = v.shape[1]
    h = 2
    offset = 2
    processor = layer.processor
    projector = layer.projector
    if mode == "QUERY_CONDITIONED":
        features = (q @ _matrix(projector.query_model)).clamp_min(0)
        scores = (
            (features @ _matrix(projector.score_model))
            .view(b, t, h, 6)
            .transpose(1, 2)[..., :s]
        )
    else:
        if mode == "FACTORIZED":
            full = torch.einsum(
                "htr,hsr->hts", processor.target_factor, processor.source_factor
            )
        else:
            full = processor.table
        scores = full[:, offset : offset + t, :s].expand(b, -1, -1, -1)
    scores = scores + pair[None, None] + pad[:, None, None, :]
    if causal:
        scores = scores.masked_fill(
            torch.arange(s) > offset + torch.arange(t)[:, None], -torch.inf
        )
    values = (v @ _matrix(projector.value_model)).view(b, s, h, 3)
    weights = scores.softmax(-1)
    heads = torch.einsum("bhts,bshv->bthv", weights, values)
    out = heads.reshape(b, t, -1) @ _matrix(projector.output_model)
    return out, weights


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("causal", [False, True])
def test_capacity_cropping_rectangular_offset_and_full_gradient_oracle(mode, causal):
    torch.manual_seed(38)
    offset = 2 if causal or mode != "QUERY_CONDITIONED" else 0
    layer = (
        synthesizer(mode, query_offset=offset, causal_attention_mask_flag=causal)
        .build()
        .double()
    )
    q, k, v = [
        torch.randn(2, n, 4, dtype=torch.double, requires_grad=True) for n in (2, 4, 4)
    ]
    pair = torch.randn(2, 4, dtype=torch.double, requires_grad=True)
    pad = torch.tensor(
        [[0, -torch.inf, 0, 0], [0.5, 0, 0, -torch.inf]],
        dtype=torch.double,
        requires_grad=True,
    )
    if mode in ("LEARNED", "FROZEN_RANDOM"):
        with torch.no_grad():
            layer.processor.table[..., 4:] = 1e4
    result, weights, loss = layer(q, k, v, k_padding_mask=pad, attention_mask=pair)
    assert loss is None and weights.shape == (2, 2, 2, 4)
    reference = _reference(layer, mode, q, v, pair, pad, causal)
    torch.testing.assert_close((result, weights), reference, atol=2e-13, rtol=2e-13)
    changed = layer(q if mode == "QUERY_CONDITIONED" else -q, k * 13, v, pad, pair)
    torch.testing.assert_close((result, weights), changed[:2], atol=0, rtol=0)
    leaves = [v, pair, pad, *layer.parameters()]
    if mode == "QUERY_CONDITIONED":
        leaves.append(q)
    else:
        assert (
            torch.autograd.grad(result.sum(), q, retain_graph=True, allow_unused=True)[
                0
            ]
            is None
        )
    assert (
        torch.autograd.grad(result.sum(), k, retain_graph=True, allow_unused=True)[0]
        is None
    )
    cotangents = (torch.randn_like(result), torch.randn_like(weights))
    actual = torch.autograd.grad((result, weights), leaves, cotangents)
    expected = torch.autograd.grad(reference, leaves, cotangents)
    torch.testing.assert_close(actual, expected, rtol=3e-12, atol=3e-12)


@pytest.mark.parametrize("mode", MODES)
def test_projection_and_checkpoint_ownership_and_empty_rows(mode):
    torch.manual_seed(43)
    cfg = synthesizer(mode, average_attention_weights_flag=True)
    model = cfg.build()
    assert not hasattr(model.projector, "key_model")
    expected = {"value_model", "output_model"}
    if mode == "QUERY_CONDITIONED":
        expected |= {"query_model", "score_model"}
    assert set(dict(model.projector.named_children())) == expected
    state = model.state_dict()
    if mode == "FROZEN_RANDOM":
        assert "processor.table" in dict(model.named_buffers())
        assert not model.processor.table.requires_grad
    if mode == "LEARNED":
        assert "processor.table" in dict(model.named_parameters())
    if mode == "FACTORIZED":
        assert model.processor.target_factor.shape == (2, 7, 2)
        assert model.processor.source_factor.shape == (2, 6, 2)
    torch.manual_seed(44)
    other = cfg.build()
    other.load_state_dict(state, strict=True)
    q = torch.randn(2, 4)
    kv = torch.randn(3, 4)
    mask = torch.tensor([[True, True, True], [True, False, False]])
    out, weights, loss = model(q, kv, kv, attention_mask=mask)
    assert out.shape == q.shape and weights.shape == (2, 3) and loss is None
    assert not out[0].any() and not weights[0].any()
    assert weights[1, 0] == 0 and weights[1, 1:].sum().allclose(torch.ones(()))
    torch.testing.assert_close(
        (out, weights), other(q, kv, kv, attention_mask=mask)[:2], atol=0, rtol=0
    )
    assert all(
        g.isfinite().all()
        for g in torch.autograd.grad(out.square().sum(), tuple(model.parameters()))
    )


@pytest.mark.parametrize(
    "settings",
    [
        dict(mode=-1),
        dict(rank=2),
        dict(query_offset=-1),
        dict(query_offset=7),
        dict(query_offset=True),
        dict(add_key_value_bias_flag=True),
        dict(zero_attention_flag=True),
        dict(query_key_projection_dim=6),
        dict(average_attention_weights_flag=0),
        dict(return_attention_weights_flag="yes"),
        dict(query_model_config=LinearLayerConfig(bias_flag=True)),
        dict(key_model_config=LinearLayerConfig(bias_flag=True)),
        dict(score_model_config=LinearLayerConfig(bias_flag=True)),
    ],
)
def test_unused_and_invalid_settings_fail_without_advancing_rng(settings):
    cfg = replace(synthesizer(), **settings)
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError)):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_rank_offset_static_source_and_preflight_contracts():
    for rank in [True, 0, -1, 1.5, 7]:
        with pytest.raises(ValueError, match="rank"):
            synthesizer("FACTORIZED", rank=rank).build()
    model = synthesizer("FROZEN_RANDOM", query_offset=6).build()
    x = torch.randn(2, 3, 4)
    with pytest.raises(ValueError, match="offset"):
        model.validate_attention_masks(x, x, None, None)
    with pytest.raises(ValueError, match="offset"):
        model(x, x, x)
    with pytest.raises(ValueError, match="static"):
        synthesizer().build()(x, x, x, static_k=x)
    with pytest.raises(ValueError, match="offset"):
        synthesizer("QUERY_CONDITIONED", query_offset=1).build()


@pytest.mark.parametrize("factor_dtype", [torch.float16, torch.float32])
def test_large_finite_half_factors_do_not_overflow_before_masking(factor_dtype):
    cfg = synthesizer("FACTORIZED", rank=5, target_dtype=factor_dtype)
    layer = cfg.build()
    with torch.no_grad():
        layer.processor.target_factor.fill_(250)
        layer.processor.source_factor.fill_(250)
    x = torch.randn(2, 5, 4, dtype=factor_dtype, requires_grad=True)
    mask = torch.zeros(5, 5, dtype=torch.bool)
    mask[:, 0] = True
    mask[0] = True
    with torch.autocast(
        "cpu", dtype=torch.float16, enabled=factor_dtype == torch.float32
    ):
        out, weights, _ = layer(x, x, x, attention_mask=mask)
    assert out.isfinite().all() and weights.isfinite().all()
    assert not weights[:, :, 0].count_nonzero() and not weights[..., 0].count_nonzero()
    assert (weights[:, :, 1:, 1:] == 0.25).all()
    grads = torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    assert all(g.isfinite().all() for g in grads)


@pytest.mark.parametrize("mode", MODES)
def test_shifted_causal_self_attention_fails_before_reading_future_values(mode):
    model = synthesizer(mode, query_offset=1, causal_attention_mask_flag=True).build()
    x = torch.randn(2, 4, 4)
    with pytest.raises(ValueError, match="query_offset"):
        model.validate_attention_masks(x, x, None, None)
    with pytest.raises(ValueError, match="query_offset"):
        model(x, x, x)
    with pytest.raises(ValueError, match="query_offset"):
        model(x, x.clone(), x)
    # Distinct query and source timelines still support offset rows.
    output, weights, _ = model(x[:, 1:], x, x)
    assert output.shape == (2, 3, 4)
    assert (
        weights[:, :, 0, 1].count_nonzero() and not weights[:, :, 0, 2:].count_nonzero()
    )


def test_probability_averaging_requires_probability_return():
    with pytest.raises(ValueError, match="average_attention_weights_flag"):
        synthesizer(
            return_attention_weights_flag=False, average_attention_weights_flag=True
        ).build()
