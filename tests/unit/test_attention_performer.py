"""Sampled FAVOR+ equivalence and redraw contracts, separate from softmax error."""

from copy import deepcopy
from dataclasses import replace
from math import exp, sqrt

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.support.attention import build_attention_config


def _config(config_class=attention.PerformerAttentionConfig, **options):
    linear = LinearLayerConfig(bias_flag=True)
    config = build_attention_config(
        config_class,
        batch_size=3,
        num_heads=2,
        embedding_dim=6,
        query_key_projection_dim=8,
        value_projection_dim=10,
        target_sequence_length=70,
        source_sequence_length=70,
        batch_first_flag=True,
    )
    config = replace(
        config,
        target_dtype=torch.float64,
        projection_model_config=None,
        query_model_config=linear,
        key_model_config=linear,
        value_model_config=linear,
        output_model_config=linear,
        chunk_size=3,
    )
    return replace(config, **options)


def _literal_features(tokens, matrix, floor):
    # Evaluate each sampled coordinate independently of the factored path.
    width = tokens.size(-1)
    directions = matrix.unbind()
    scaled = tokens / sqrt(sqrt(width))
    norm = scaled.square().sum(-1) / 2
    entries = [((scaled * omega).sum(-1) - norm).exp() + floor for omega in directions]
    return torch.stack(entries, dim=-1) / sqrt(len(entries))


def _sampled_reference(layer, q, k, v, padding, *, causal, floor, epsilon):
    batch, target, _ = q.shape
    source = k.size(1)
    projector = layer.projector
    matrix = layer.processor.feature_map.projection_matrix

    def project(x, model, length):
        result = x @ model.weight_params + model.bias_params
        return result.reshape(batch, length, 2, -1)

    query = project(q, projector.query_model, target)
    key = project(k, projector.key_model, source)
    value = project(v, projector.value_model, source)
    q_features = _literal_features(query, matrix, floor)
    k_features = _literal_features(key, matrix, floor)
    similarities = torch.einsum("bthf,bshf->bhts", q_features, k_features)
    similarities = similarities.masked_fill(padding[:, None, None, :], 0)
    if causal:
        similarities = similarities.tril()
    coefficients = similarities / (similarities.sum(dim=-1, keepdim=True) + epsilon)
    output = torch.einsum("bhts,bshv->bthv", coefficients, value).flatten(2)
    return (
        output @ projector.output_model.weight_params
        + projector.output_model.bias_params
    )


@pytest.mark.parametrize("mode", ["self", "cross", "causal"])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("floor", [0.0, 0.035])
def test_sampled_dense_reference_and_all_vjps(mode, batch_first, floor):
    torch.manual_seed(138)
    causal = mode == "causal"
    epsilon = 0.17
    layer = _config(
        feature_count=9,
        feature_seed=56,
        feature_epsilon=floor,
        epsilon=epsilon,
        causal_attention_mask_flag=causal,
        batch_first_flag=batch_first,
    ).build()
    q, k, v = [
        torch.randn(2, n, 12, dtype=torch.float64)[..., ::2].requires_grad_()
        for n in (7, 5, 5)
    ]
    assert not q.is_contiguous()
    if mode != "cross":
        k = v = q
    padding = torch.tensor([[True, True, False, True, False, False, False], [True] * 7])
    padding = padding[:, : k.size(1)]
    if batch_first:
        args = (q, k, v)
        mask = padding
    else:
        mask = torch.zeros_like(padding, dtype=q.dtype).masked_fill(padding, -torch.inf)
        if mode == "cross":
            args = tuple(x.transpose(0, 1) for x in (q, k, v))
        else:
            args = (q.transpose(0, 1),) * 3
    layer.validate_attention_masks(args[0], args[1], mask, None)
    actual, weights, loss = layer(*args, k_padding_mask=mask)
    assert weights is loss is None
    if not batch_first:
        actual = actual.transpose(0, 1)
    expected = _sampled_reference(
        layer, q, k, v, padding, causal=causal, floor=floor, epsilon=epsilon
    )
    torch.testing.assert_close(actual, expected, rtol=4e-12, atol=4e-12)
    inputs = (q, k, v) if mode == "cross" else (q,)
    wrt = (*inputs, *layer.parameters())
    cotangent = torch.randn_like(actual)
    actual_vjp = torch.autograd.grad(actual, wrt, cotangent)
    expected_vjp = torch.autograd.grad(expected, wrt, cotangent)
    torch.testing.assert_close(actual_vjp, expected_vjp, atol=5e-11, rtol=5e-11)
    assert all(g.isfinite().all() for g in actual_vjp)


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_redraw_restores_random_stream_and_preserves_pending_gradients(device):
    cfg = _config(feature_count=11, feature_seed=1326)
    layer = cfg.build().to(device)
    other = cfg.build(attention.PerformerAttentionConfig(feature_seed=23)).to(device)
    fmap = layer.processor.feature_map
    first = fmap.projection_matrix.clone()
    assert not torch.equal(other.processor.feature_map.projection_matrix, first)
    x = torch.randn(2, 5, 6, dtype=torch.float64, device=device, requires_grad=True)
    state = torch.random.get_rng_state()
    expected = layer(x, x, x)[0]
    initial_gradient = torch.autograd.grad(expected.square().sum(), x)[0]
    pending = layer(x, x, x)[0]
    layer.redraw_features()
    assert fmap.generator_state.device == fmap.projection_matrix.device == x.device
    assert fmap.redraw_count.item() == 1
    assert not torch.equal(fmap.projection_matrix, first)
    assert not torch.equal(layer(x, x, x)[0], expected)
    torch.testing.assert_close(
        torch.autograd.grad(pending.square().sum(), x)[0], initial_gradient
    )
    checkpoint = deepcopy(layer.state_dict())
    other.load_state_dict(checkpoint, strict=True)
    for count in (1, 2, 3):
        torch.testing.assert_close(other(x, x, x), layer(x, x, x), atol=0, rtol=0)
        restored = other.processor.feature_map
        assert restored.redraw_count.item() == fmap.redraw_count.item() == count
        assert torch.equal(restored.projection_matrix, fmap.projection_matrix)
        other.redraw_features()
        layer.redraw_features()
    assert torch.equal(state, torch.random.get_rng_state())


_INVALID_SETTINGS = {
    "feature_count": "feature_count must be a positive integer.",
    "feature_seed": "feature_seed must be an unsigned 32-bit integer.",
    "feature_epsilon": "feature_epsilon must be zero or a positive normal FP32 number at most exp(40).",
    "chunk_size": "chunk_size must be a positive integer.",
    "epsilon": "epsilon must be a positive normal finite number in torch.float64.",
}


@pytest.mark.parametrize(
    "name,bad",
    [
        ("feature_count", True),
        ("feature_count", 0),
        ("feature_count", -1),
        ("feature_count", 2.5),
        ("feature_seed", False),
        ("feature_seed", 0.1),
        ("feature_seed", -1),
        ("feature_seed", 2**32),
        ("feature_epsilon", "0"),
        ("feature_epsilon", True),
        ("feature_epsilon", -0.5),
        ("feature_epsilon", float("nan")),
        ("feature_epsilon", float("inf")),
        ("feature_epsilon", 1e-50),
        ("feature_epsilon", exp(40.5)),
        ("feature_epsilon", 1e20),
        ("chunk_size", False),
        ("epsilon", 0.0),
    ],
)
def test_invalid_settings_rejected_before_projection_rng(name, bad):
    cfg = _config(**{name: bad})
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError) as raised:
        cfg.build()
    assert str(raised.value) == _INVALID_SETTINGS[name]
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("floor", [torch.finfo(torch.float32).tiny, exp(40)])
def test_feature_floor_includes_both_positive_endpoints(floor):
    model = _config(feature_count=1, feature_epsilon=floor).build()
    # A vanishing exponential isolates the additive floor.
    actual = model.processor.feature_map(torch.full((1, 4), 1e5, dtype=torch.float64))
    assert actual.item() == floor


def test_one_complete_block_draws_cpu_double_radii_under_a_meta_default():
    cfg = _config(feature_seed=42, feature_count=4)
    with torch.device("meta"):
        layer = cfg.build()
    features = layer.processor.feature_map
    assert all(buf.device.type == "cpu" for buf in features.buffers())
    stream = torch.Generator(device="cpu").manual_seed(42)
    # A single square Gaussian block supplies directions, then independent radii.
    torch.randn(4, 4, dtype=torch.float64, generator=stream)
    radii = torch.randn(4, 4, dtype=torch.float64, generator=stream).norm(dim=1)
    torch.testing.assert_close(features.projection_matrix.norm(dim=1), radii)
    assert torch.equal(features.generator_state, stream.get_state())


@pytest.mark.parametrize("count", [1, 3, 4, 9, None])
def test_gaussian_orthogonal_blocks_are_persistent_and_private(count):
    cfg = _config(feature_count=count)
    torch.manual_seed(72)
    layer = cfg.build()
    after = torch.random.get_rng_state()
    torch.manual_seed(72)
    # A pure ELU feature map consumes no RNG beyond the common projections.
    linear = _config(attention.LinearAttentionConfig).build()
    assert torch.equal(after, torch.random.get_rng_state())
    torch.testing.assert_close(tuple(linear.parameters()), tuple(layer.parameters()))
    fmap = layer.processor.feature_map
    buffers = dict(fmap.named_buffers())
    assert {"projection_matrix", "generator_state", "redraw_count"} <= set(buffers)
    matrix = buffers["projection_matrix"]
    assert matrix.shape == (count or 64, 4)
    assert not matrix.requires_grad and not tuple(fmap.parameters())
    assert fmap.redraw_count.item() == 0
    assert torch.equal(
        matrix,
        _config(feature_count=count or 64, feature_seed=0)
        .build()
        .processor.feature_map.projection_matrix,
    )
    for block in matrix.split(4):
        normalized = block / block.norm(dim=1, keepdim=True)
        target = torch.eye(len(block), dtype=matrix.dtype)
        torch.testing.assert_close(
            normalized @ normalized.T, target, atol=1e-12, rtol=1e-12
        )
    if count is None:
        # Fixed-norm ORFs and the biased signs of raw QR both fail here.
        assert matrix.norm(dim=1).std() > 0.25
        first = matrix[::4, 0]
        assert first.amin() < 0 and first.amax() > 0


@pytest.mark.parametrize("training", [True, False])
def test_prefix_padding_and_sample_isolation_and_no_implicit_redraw(training):
    torch.manual_seed(715)
    model = (
        _config(
            feature_count=7,
            feature_epsilon=0.01,
            causal_attention_mask_flag=True,
        )
        .build()
        .train(training)
    )
    x = torch.randn(2, 8, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, 1:3] = True
    state = deepcopy(model.state_dict())
    output, _, _ = model(x, x, x, k_padding_mask=mask)
    changed = x.detach().clone()
    changed[0, 1:3] *= 1e4
    changed[0, 5:] *= -1e5
    changed[1] *= 1e6
    next_output, _, _ = model(changed, changed, changed, k_padding_mask=mask)
    torch.testing.assert_close(
        next_output[0, [0, 3, 4]], output[0, [0, 3, 4]], atol=0, rtol=0
    )
    assert not torch.equal(next_output[0, 5], output[0, 5])
    grad = torch.autograd.grad(output[0, 4].sum(), x)[0]
    assert grad[0, 0].abs().sum() > 0
    assert not grad[1].any() and not grad[0, 5:].any() and not grad[0, 1:3].any()
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)


def _identity(width, **options):
    layer = _config(
        num_heads=1,
        embedding_dim=width,
        query_key_projection_dim=0,
        value_projection_dim=0,
        **options,
    ).build()
    with torch.no_grad():
        for role in ("query", "key", "value", "output"):
            model = getattr(layer.projector, f"{role}_model")
            model.weight_params.copy_(torch.eye(width, dtype=model.weight_params.dtype))
            model.bias_params.zero_()
    return layer


def test_softmax_approximation_on_moderate_inputs_is_separate_from_sampled_equivalence():
    layer = _identity(2, feature_count=4096, feature_seed=713, epsilon=1e-10)
    q = torch.tensor([[0.5, 0.1], [-0.5, -0.3]], dtype=torch.float64)
    k = q.new_tensor([[0.1, 0.6], [0.2, 0.4], [-0.4, -0.7]])
    v = q.new_tensor([[1.0, -0.5], [0.2, 0.1], [-0.1, 0.9]])
    actual, weights, loss = layer(q, k, v)
    assert weights is loss is None
    exact = torch.softmax(q @ k.T / sqrt(2), dim=1) @ v
    # Fixed-seed, small-norm diagnostic only. This is not a uniform accuracy bound.
    assert 1e-8 < (actual - exact).abs().max() < 0.04


@pytest.mark.parametrize("dtype,maximum", [(torch.float32, 40), (torch.float64, 320)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_extreme_feature_arguments_are_bounded_per_coordinate(dtype, maximum, sign):
    layer = _identity(1, feature_count=1, target_dtype=dtype)
    feature_map = layer.processor.feature_map
    feature_map.projection_matrix.fill_(sign * 60)
    inputs = torch.tensor(
        [[60.0], [torch.finfo(dtype).max], [-1.0]], dtype=dtype, requires_grad=True
    )
    actual = feature_map(sign * inputs)
    expected = inputs.new_tensor([[exp(maximum)], [0.0], [exp(-60.5)]])
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=0)
    gradient = torch.autograd.grad(actual.sum(), inputs)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[-1].item() == pytest.approx(61 * exp(-60.5), rel=2e-6, abs=0)
    assert not gradient[:-1].any()


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("causal", [False, True])
def test_redraw_during_inference_and_low_precision_accumulation(dtype, causal):
    layer = _identity(
        1, feature_count=3, target_dtype=dtype, causal_attention_mask_flag=causal
    )
    x = torch.tensor([[1.0], [2.0], [0.0]], dtype=dtype, requires_grad=True)
    with torch.inference_mode():
        layer.redraw_features()
        before = layer(x, x, x)[0]
    y = layer(x, x, x)[0]
    torch.testing.assert_close(y, before, atol=0, rtol=0)
    assert y.dtype == dtype
    grad = torch.autograd.grad(y.sum(), x)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0
    fmap = layer.processor.feature_map
    assert fmap.projection_matrix.dtype == dtype
    assert fmap.generator_state.dtype == torch.uint8
    assert fmap.redraw_count.dtype == torch.int64 and fmap.redraw_count.item() == 1


@pytest.mark.parametrize(
    "setting,error",
    [
        ("pair", "pair attention masks"),
        ("bias", "key_padding_mask"),
        ("causal_cross", "requires self-attention"),
    ],
)
def test_unsupported_visibility_preflight_does_not_invoke_projections(setting, error):
    layer = _config(causal_attention_mask_flag=setting == "causal_cross").build()
    q = torch.randn(2, 4, 6, dtype=torch.float64)
    k = q.clone() if setting == "causal_cross" else q
    pairs = torch.zeros(4, 4, dtype=torch.bool) if setting == "pair" else None
    mask = torch.zeros(2, 4)
    if setting == "bias":
        mask[:, 2] = -0.5
    calls = []

    def record(*args):
        calls.append(1)

    with layer.projector.query_model.register_forward_pre_hook(record):
        with pytest.raises(ValueError, match=error):
            layer.validate_attention_masks(q, k, mask, pairs)
        with pytest.raises(ValueError, match=error):
            layer(q, k, k, k_padding_mask=mask, attention_mask=pairs)
    assert not calls


def test_expert_contributions_and_redraw_use_independent_state():
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(548)
    template = make_mixture_of_experts_model_config(
        6, 6, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    expert = template.stack_config.layer_config.layer_model_config
    expert.weighted_parameters_flag = True
    expert.sampler_config.switch_loss_weight = 0.25
    layer = _config(
        query_key_projection_dim=0,
        value_projection_dim=0,
        query_model_config=template,
        value_model_config=template,
        target_dtype=torch.float32,
        feature_count=7,
        feature_seed=2**32 - 1,
    ).build()
    x = torch.randn(2, 5, 6, requires_grad=True)
    observed = []

    def record(model, args, state):
        observed.append(state.loss)

    with (
        layer.projector.query_model.register_forward_hook(record),
        layer.projector.value_model.register_forward_hook(record),
    ):
        result, weights, loss = layer(x, x, x)
    assert len(observed) == 2 and weights is None
    torch.testing.assert_close(loss, observed[0] + observed[1])
    layer.redraw_features()
    changed, _, after_loss = layer(x, x, x)
    torch.testing.assert_close(after_loss, loss)
    assert not torch.equal(result, changed)
    gradient = torch.autograd.grad(loss, x)[0]
    assert gradient.isfinite().all() and gradient.abs().sum() > 0


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("log_mass", [-88.0, -108.0])
def test_tiny_epsilon_sampled_features_after_cast(causal, log_mass):
    from math import log

    epsilon = torch.finfo(torch.float32).tiny
    layer = _identity(
        1, feature_count=1, epsilon=epsilon, causal_attention_mask_flag=causal
    ).float()
    # With one zero direction the two feature exponents sum to -x².
    layer.processor.feature_map.projection_matrix.zero_()
    x = torch.tensor([[sqrt(-log_mass)]], requires_grad=True)
    actual = layer(x, x, x)[0]
    expected = (x.double() * torch.sigmoid(-x.double().square() - log(epsilon))).float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=3e-6)
    actual_grad = torch.autograd.grad(8 * actual.sum(), x)[0]
    expected_grad = torch.autograd.grad(8 * expected.sum(), x)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=3e-6)


def test_rank_deficient_thin_qr_still_produces_orthonormal_directions():
    from emperor.attention._variants.performer.feature_map import FavorFeatureMap

    # A finite draw can have a zero column. A zero diagonal of R must
    # preserve the corresponding unit vector from Q.
    blocks = torch.tensor(
        [
            [[-2.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 2.0], [0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    rows = FavorFeatureMap.orthogonal_rows(blocks)
    torch.testing.assert_close(
        rows @ rows.mT, torch.eye(2, dtype=blocks.dtype).expand(2, 2, 2)
    )
    assert rows[0, 0, 0] == -1 and rows[1, 1, 1] == 1
