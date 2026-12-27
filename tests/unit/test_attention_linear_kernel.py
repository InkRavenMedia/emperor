"""Cross-check linear attention with direct, dense kernel sums on tiny inputs."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.support.attention import build_attention_config


def _config(**options):
    linear = LinearLayerConfig(bias_flag=True)
    config = build_attention_config(
        attention.LinearAttentionConfig,
        batch_size=3,
        num_heads=2,
        embedding_dim=4,
        query_key_projection_dim=6,
        value_projection_dim=8,
        target_sequence_length=135,
        source_sequence_length=135,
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
    )
    return replace(config, **options)


def _identity(
    *, width=1, causal=False, epsilon=None, chunk_size=None, target_dtype=torch.float64
):
    cfg = _config(
        embedding_dim=width,
        num_heads=1,
        query_key_projection_dim=0,
        value_projection_dim=0,
        epsilon=epsilon,
        chunk_size=chunk_size,
        target_dtype=target_dtype,
        causal_attention_mask_flag=causal,
    )
    layer = cfg.build()
    with torch.no_grad():
        for role in ("query", "key", "value", "output"):
            model = getattr(layer.projector, f"{role}_model")
            torch.nn.init.eye_(model.weight_params)
            model.bias_params.zero_()
    return layer


def _affine(x, layer):
    return x @ layer.weight_params + layer.bias_params


def _dense_reference(layer, q, k, v, padding, *, causal, epsilon):
    batch, length, _ = q.shape
    source = k.shape[1]
    heads = layer.cfg.num_heads
    project = layer.projector
    query = _affine(q, project.query_model).reshape(batch, length, heads, -1)
    key = _affine(k, project.key_model).reshape(batch, source, heads, -1)
    value = _affine(v, project.value_model).reshape(batch, source, heads, -1)
    phi_query = torch.where(query >= 0, query + 1, query.exp())
    phi_key = torch.where(key >= 0, key + 1, key.exp())
    scores = torch.einsum("bthc,bshc->bhts", phi_query, phi_key)
    if padding is not None:
        scores = scores.masked_fill(padding[:, None, None, :], 0)
    if causal:
        scores = scores.tril()
    coefficients = scores / (scores.sum(dim=-1, keepdim=True) + epsilon)
    output = torch.einsum("bhts,bshv->bthv", coefficients, value)
    return _affine(output.flatten(2), project.output_model)


def test_padded_zero_key_contributes_no_normalization_mass():
    layer = _identity()
    q = torch.zeros(1, 1, dtype=torch.float64)
    k = torch.zeros(2, 1, dtype=q.dtype)
    v = torch.tensor([[2.0], [0.0]], dtype=q.dtype)
    excluded = torch.tensor([False, True])
    y, weights, loss = layer(q, k, v, k_padding_mask=excluded)
    assert weights is loss is None
    assert y.item() == pytest.approx(2 / (1 + 1e-6), abs=1e-14, rel=0)
    v[1] = 1e5
    k[1] = 1e5
    torch.testing.assert_close(layer(q, k, v, k_padding_mask=excluded)[0], y)


def test_zero_query_takes_the_linear_elu_branch_for_higher_derivatives():
    layer = _identity(epsilon=1.0)
    query = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    key = torch.zeros_like(query)
    output = layer(query, key, torch.full_like(query, 2.0))[0]
    # At zero the nonnegative branch gives 2(q + 1)/(q + 2).
    first = torch.autograd.grad(output, query, create_graph=True)[0]
    second = torch.autograd.grad(first, query)[0]
    assert first.item() == 0.5
    assert second.item() == -0.5


@pytest.mark.parametrize("epsilon", [0.25, 1e-10])
def test_additive_epsilon_at_the_kernel_mass_and_empty_support(epsilon):
    layer = _identity(epsilon=epsilon)
    q = torch.zeros(1, 1, dtype=torch.float64)
    k = torch.full_like(q, epsilon).log()
    v = torch.full_like(q, 2.0)
    y, _, _ = layer(q, k, v)
    torch.testing.assert_close(y, torch.ones_like(q), rtol=2e-12, atol=2e-12)
    with torch.no_grad():
        layer.projector.output_model.bias_params.fill_(3.25)
    empty, _, _ = layer(q, k, v, k_padding_mask=torch.tensor([-torch.inf]))
    assert empty.item() == 3.25


@pytest.mark.parametrize("mode", ["cross", "self", "causal"])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("additive", [True, False])
def test_kernel_values_and_all_gradients_match_dense_formula(
    mode, batch_first, additive
):
    torch.manual_seed(127)
    causal = mode == "causal"
    epsilon = 0.03
    layer = _config(
        batch_first_flag=batch_first,
        causal_attention_mask_flag=causal,
        epsilon=epsilon,
        chunk_size=3,
    ).build()
    q, k, v = [
        torch.randn(2, n, 8, dtype=torch.float64)[..., ::2].requires_grad_()
        for n in (7, 5, 5)
    ]
    assert not q.is_contiguous()
    if mode != "cross":
        k = v = q
    padding = torch.tensor(
        [
            [True, True, False, True, False, False, True],
            [True, True, True, True, True, True, True],
        ]
    )[:, : k.size(1)]
    mask = (
        torch.zeros_like(padding, dtype=q.dtype).masked_fill(padding, -torch.inf)
        if additive
        else padding
    )
    if batch_first:
        args = (q, k, v)
    elif mode == "cross":
        args = tuple(x.transpose(0, 1) for x in (q, k, v))
    else:
        args = (q.transpose(0, 1),) * 3
    layer.validate_attention_masks(args[0], args[1], mask, None)
    actual, weights, loss = layer(*args, k_padding_mask=mask)
    assert weights is loss is None
    if not batch_first:
        actual = actual.transpose(0, 1)
    expected = _dense_reference(layer, q, k, v, padding, causal=causal, epsilon=epsilon)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    inputs = (q, k, v) if mode == "cross" else (q,)
    wrt = (*inputs, *layer.parameters())
    upstream = torch.randn_like(actual)
    actual_vjp = torch.autograd.grad(actual, wrt, upstream)
    expected_vjp = torch.autograd.grad(expected, wrt, upstream)
    torch.testing.assert_close(actual_vjp, expected_vjp, atol=4e-11, rtol=4e-11)
    assert all(g.isfinite().all() for g in actual_vjp)


@pytest.mark.parametrize("length", [1, 63, 64, 65, 129])
def test_chunk_boundaries_reset_and_checkpoint(length):
    torch.manual_seed(221)
    cfg = _config(causal_attention_mask_flag=True)
    model = cfg.build()
    assert model.processor.reshaper is model.reshaper
    alternate = cfg.build(attention.LinearAttentionConfig(chunk_size=7))
    alternate.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, length, 4, dtype=torch.float64)
    reference = _dense_reference(model, x, x, x, None, causal=True, epsilon=1e-6)
    for layer in (model, alternate, model):
        out, _, _ = layer(x, x, x)
        torch.testing.assert_close(out, reference, rtol=2e-12, atol=2e-12)
        unrelated = x * -3
        layer(unrelated, unrelated, unrelated)


@pytest.mark.parametrize("training", [True, False])
def test_causal_prefix_batch_and_padding_isolation(training):
    torch.manual_seed(351)
    layer = (
        _config(causal_attention_mask_flag=True, chunk_size=3).build().train(training)
    )
    x = torch.randn(2, 8, 4, dtype=torch.float64, requires_grad=True)
    pad = torch.zeros(2, 8, dtype=torch.bool)
    pad[0, 1:3] = True
    y, _, _ = layer(x, x, x, k_padding_mask=pad)
    changed = x.detach().clone()
    changed[1] += 5
    changed[0, 1:3] -= 8
    changed[0, 5:] *= -7
    z, _, _ = layer(changed, changed, changed, k_padding_mask=pad)
    torch.testing.assert_close(z[0, [0, 3, 4]], y[0, [0, 3, 4]], atol=0, rtol=0)
    assert (z[0, 5:] - y[0, 5:]).abs().max() > 1e-7
    grad = torch.autograd.grad(y[0, 4].sum(), x)[0]
    assert grad[0, 0].abs().sum() > 0
    assert not grad[1].any() and not grad[0, 5:].any() and not grad[0, 1:3].any()


@pytest.mark.parametrize(
    "name,bad",
    [
        ("chunk_size", 0),
        ("chunk_size", True),
        ("chunk_size", 2.5),
        ("epsilon", True),
        ("epsilon", 0.0),
        ("epsilon", -1.0),
        ("epsilon", float("nan")),
        ("epsilon", float("inf")),
        ("epsilon", "1e-6"),
        ("zero_attention_flag", True),
        ("add_key_value_bias_flag", True),
        ("dropout_probability", 0.1),
    ],
)
def test_invalid_config_fails_before_random_initialization(name, bad):
    config = _config(**{name: bad})
    before = torch.random.get_rng_state()
    reason = {
        "zero_attention_flag": "zero attention",
        "add_key_value_bias_flag": "key/value bias",
    }.get(name, name)
    with pytest.raises(ValueError, match=reason):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "bad",
    [
        "static_k",
        "static_v",
        "causal_cross",
        "pair_mask",
        "finite_bias",
        "nan",
        "positive_inf",
    ],
)
def test_unsupported_inputs_fail_before_projection_in_both_entry_points(bad):
    model = _config(causal_attention_mask_flag=bad == "causal_cross").build()
    x = torch.ones(2, 5, 4, dtype=torch.float64)
    y = x.clone() if bad == "causal_cross" else x
    pair = torch.zeros(5, 5, dtype=torch.bool) if bad == "pair_mask" else None
    padding = torch.zeros(2, 5)
    if bad in {"finite_bias", "nan", "positive_inf"}:
        padding[0, 1] = {
            "finite_bias": -0.5,
            "nan": torch.nan,
            "positive_inf": torch.inf,
        }[bad]
    static = {bad: torch.ones(4, 5, 3)} if bad.startswith("static_") else {}
    reason = {
        "static_k": "static keys",
        "static_v": "static keys",
        "causal_cross": "requires self-attention",
        "pair_mask": "pair attention masks",
    }.get(bad, "key_padding_mask")
    calls = []

    def record(*_):
        calls.append(1)

    with model.projector.query_model.register_forward_pre_hook(record):
        if not static:
            with pytest.raises(ValueError, match=reason):
                model.validate_attention_masks(x, y, padding, pair)
        with pytest.raises(ValueError, match=reason):
            model(x, y, y, k_padding_mask=padding, attention_mask=pair, **static)
    assert not calls


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_accumulate_at_least_float32_and_restore_dtype(causal, dtype):
    layer = _identity(causal=causal).to(dtype=dtype)
    values = torch.tensor(
        [[[300.0], [240.0], [210.0]]], dtype=dtype, requires_grad=True
    )
    mask = torch.tensor([[False, True, False]])
    out, _, _ = layer(values, values, values, k_padding_mask=mask)
    assert out.dtype == dtype and out.device == values.device
    valid = [300.0, 210.0]
    expected = sum((x + 1) * x for x in valid) / sum(x + 1 for x in valid)
    if causal:
        assert out[0, 0].item() == pytest.approx(300.0, abs=0.5)
    torch.testing.assert_close(
        out[0, -1, 0], torch.tensor(expected, dtype=dtype), rtol=0, atol=0
    )
    gradient = torch.autograd.grad(out.sum(), values)[0]
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("epsilon", [1e-80, 1e75, 10**330])
def test_epsilon_must_fit_the_accumulation_precision(epsilon):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="epsilon"):
        _config(target_dtype=torch.float32, epsilon=epsilon).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_negative_feature_avoids_cancellation_and_positive_feature_avoids_overflow():
    layer = _identity(epsilon=1e-10).float()
    q = torch.tensor([[0.0]], requires_grad=True)
    k = torch.tensor([[1e-10]]).log().requires_grad_()
    v = torch.tensor([[2.0]], requires_grad=True)
    y = layer(q, k, v)[0]
    torch.testing.assert_close(y, torch.ones_like(q), atol=2e-6, rtol=2e-6)
    gradient = torch.autograd.grad(y, (q, k, v))
    for component in gradient:
        torch.testing.assert_close(
            component, torch.full_like(q, 0.5), atol=2e-6, rtol=2e-6
        )


def test_registered_roles_and_actual_child_losses_survive_reentry():
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(894)
    template = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    expert = template.stack_config.layer_config.layer_model_config
    expert.weighted_parameters_flag = True
    expert.sampler_config.switch_loss_weight = 0.2
    layer = _config(
        query_key_projection_dim=0,
        value_projection_dim=0,
        query_model_config=template,
        value_model_config=template,
        causal_attention_mask_flag=True,
        target_dtype=torch.float32,
    ).build()
    outer = torch.randn(2, 5, 4, requires_grad=True)
    inner = torch.randn(2, 3, 4, requires_grad=True)
    expected = layer(outer, outer, outer)
    nested = []
    contributions = []

    def on_key(*args):
        hook.remove()
        nested.append(layer(inner, inner, inner))

    def record(model, args, state):
        contributions.append(state.loss)

    with (
        layer.projector.key_model.register_forward_pre_hook(on_key) as hook,
        layer.projector.query_model.register_forward_hook(record),
        layer.projector.value_model.register_forward_hook(record),
    ):
        actual = layer(outer, outer, outer)
    torch.testing.assert_close(actual, expected)
    assert len(contributions) == 4
    torch.testing.assert_close(actual[2], contributions[0] + contributions[3])
    torch.testing.assert_close(nested[0][2], contributions[1] + contributions[2])
    grad_outer, grad_inner = torch.autograd.grad(
        actual[2], (outer, inner), allow_unused=True
    )
    assert grad_outer.abs().sum() > 0 and grad_inner is None


def test_causal_numerator_custom_adjoint_and_saved_storage():
    from emperor.attention._variants.linear_attention.processing import _CausalProduct

    torch.manual_seed(71)
    vectors = tuple(
        torch.randn(1, 5, d, dtype=torch.float64, requires_grad=True) for d in (2, 2, 3)
    )

    def product(q, k, v):
        return _CausalProduct.apply(q, k, v, 2)

    assert torch.autograd.gradcheck(
        product, vectors, eps=1e-6, atol=1e-6, rtol=1e-5, fast_mode=True
    )
    assert torch.autograd.gradgradcheck(
        product, vectors, eps=1e-6, atol=1e-6, rtol=1e-5, fast_mode=True
    )
    retained = []

    def capture(x):
        retained.append(x.data_ptr())
        return x

    def restore(x):
        return x

    with torch.autograd.graph.saved_tensors_hooks(capture, restore):
        actual = product(*vectors)
    actual.sum().backward()
    assert retained == [x.data_ptr() for x in vectors]


@pytest.mark.parametrize(
    "length,chunk_size,largest_tile",
    [(73, 11, 11), (73, 127, 37), (72, 72, 36), (73, None, 64)],
)
def test_causal_execution_avoids_dense_masks_and_full_matrix_history(
    length, chunk_size, largest_tile
):
    from torch.utils._python_dispatch import TorchDispatchMode

    class AllocationTrace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.shapes = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                self.shapes.add(tuple(result.shape))
            return result

    model = _config(causal_attention_mask_flag=True, chunk_size=chunk_size).build()
    tokens = torch.randn(2, length, 4, dtype=torch.float64, requires_grad=True)
    padding = torch.zeros(2, length, dtype=torch.bool)
    with AllocationTrace() as trace:
        out, _, _ = model(tokens, tokens, tokens, k_padding_mask=padding)
        out.sum().backward()
    assert not any(shape.count(length) > 1 for shape in trace.shapes)
    assert (4, length, 3, 4) not in trace.shapes
    assert (4, length, 4, 3) not in trace.shapes
    sizes = [
        shape[1]
        for shape in trace.shapes
        if len(shape) == 4 and shape[0] == 4 and shape[-2:] == (3, 4)
    ]
    assert max(sizes) == largest_tile


@pytest.mark.parametrize("epsilon", [1e-80, 10**100])
def test_double_precision_epsilon_survives_module_cast(epsilon):
    layer = _identity(epsilon=epsilon)
    x = torch.ones(1, 1, dtype=torch.float64)
    expected = torch.full_like(x, 4 / (4 + float(epsilon)))
    torch.testing.assert_close(layer(x, x, x)[0], expected, atol=0, rtol=2e-15)
    layer.float()
    single = x.float().requires_grad_()
    padding = torch.tensor([True])
    y = layer(single, single, single, k_padding_mask=padding)[0]
    assert y.item() == 0
    assert torch.autograd.grad(y.sum(), single)[0].item() == 0


def test_adaptive_query_and_value_stacks_preserve_causal_isolation():
    from copy import deepcopy

    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )

    torch.manual_seed(814)
    adaptive = default_adaptive_projection(hidden_dim=6, num_layers=1)
    cfg = _config(
        query_model_config=adaptive,
        key_model_config=projection_stack_config(
            LinearLayerConfig(bias_flag=False), num_layers=2, hidden_dim=5
        ),
        value_model_config=projection_stack_config(
            adaptive, num_layers=2, hidden_dim=7
        ),
        target_dtype=torch.float32,
        causal_attention_mask_flag=True,
        chunk_size=2,
    )
    before = deepcopy(cfg)
    layer = cfg.build()
    other = cfg.build()
    assert cfg == before
    projector = layer.projector
    assert len(projector.key_model.layers) == len(projector.value_model.layers) == 2
    for block in projector.value_model.layers:
        assert type(block.model) is type(projector.query_model)
        assert block.model.adaptive_behaviour.bias_model is not None
    assert not {p.data_ptr() for p in layer.parameters()}.intersection(
        p.data_ptr() for p in other.parameters()
    )
    x = torch.randn(2, 7, 4, requires_grad=True)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, 1] = True
    y, weights, loss = layer(x, x, x, k_padding_mask=mask)
    assert weights is loss is None
    changed = x.detach().clone()
    changed[0, 1] += 3
    changed[0, 4:] *= -5
    changed[1] += 4
    z = layer(changed, changed, changed, k_padding_mask=mask)[0]
    torch.testing.assert_close(z[0, 3], y[0, 3], atol=0, rtol=0)
    assert not torch.equal(z[0, 5], y[0, 5])
    gradients = torch.autograd.grad(y, (x, *layer.parameters()), torch.randn_like(y))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients)


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_causal_reads_carry_a_nonempty_prefix_across_chunks(chunk_size):
    import math

    layer = _identity(causal=True, epsilon=0.25, chunk_size=chunk_size)
    # The first two tokens write total mass 5 and a weighted value sum of 8.
    values = [1.0, 2.0, -2.0, -1.0, 0.25]
    tokens = torch.tensor(values, dtype=torch.float64).unsqueeze(1)
    padding = torch.tensor([False, False, True, False, False])
    out, _, _ = layer(tokens, tokens, tokens, k_padding_mask=padding)
    mass, numerator = 5.0, 8.0
    expected = []
    for index in range(2, len(values)):
        value = values[index]
        feature = value + 1 if value >= 0 else math.exp(value)
        if not padding[index]:
            mass += feature
            numerator += feature * value
        expected.append(feature * numerator / (feature * mass + 0.25))
    torch.testing.assert_close(
        out[2:, 0], tokens.new_tensor(expected), rtol=2e-15, atol=2e-15
    )


@pytest.mark.parametrize(
    "dtype,epsilon",
    [
        (torch.float32, torch.finfo(torch.float32).tiny ** 0.5),
        (torch.float32, torch.finfo(torch.float32).max),
        (torch.float64, torch.finfo(torch.float64).max),
    ],
)
def test_accumulation_precision_includes_representable_epsilon_endpoints(
    dtype, epsilon
):
    layer = _identity(epsilon=epsilon, target_dtype=dtype)
    x = torch.ones(1, 1, dtype=dtype)
    observed = []
    with layer.processor.feature_map.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].dtype)
    ):
        actual = layer(x, x, x)[0]
    assert observed and set(observed) == {dtype}
    expected = torch.full_like(x, 4 / (4 + epsilon))
    torch.testing.assert_close(actual, expected, atol=0, rtol=2e-7)


@pytest.mark.parametrize(
    "epsilon,query",
    [
        (torch.finfo(torch.float64).tiny, -400.0),
        (torch.finfo(torch.float64).tiny ** 0.5, -100.0),
    ],
)
def test_small_query_features_keep_a_two_channel_mass_representable(epsilon, query):
    layer = _identity(width=2, epsilon=epsilon)
    q = torch.full((1, 2), query, dtype=torch.float64)
    # Each channel is finite. Summing the keys before weighting would overflow.
    k = torch.full_like(q, torch.finfo(q.dtype).max * 0.75)
    v = torch.ones_like(q)
    actual = layer(q, k, v)[0]
    torch.testing.assert_close(actual, v, rtol=2e-15, atol=0)


def test_unit_query_keeps_large_value_gradients_in_float32_range():
    layer = _identity(epsilon=0.125, target_dtype=torch.float32)
    query = torch.zeros(1, 1, dtype=torch.float32, requires_grad=True)
    key = torch.full_like(query, 0.25).log().requires_grad_()
    value = torch.full_like(query, 1.1e38, requires_grad=True)
    output = layer(query, key, value)[0]
    # With kernel mass 1/4 and epsilon 1/8 the weight is 2/3.
    dq, dk, dv = torch.autograd.grad(output, (query, key, value))
    for grad in (dq, dk):
        torch.testing.assert_close(grad, value * (2 / 9), rtol=1e-6, atol=0)
    torch.testing.assert_close(dv, torch.full_like(value, 2 / 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("causal", [False, True])
def test_minimum_epsilon_keeps_empty_support_backward_finite(dtype, causal):
    layer = _identity(causal=causal, epsilon=torch.finfo(dtype).tiny).to(dtype=dtype)
    x = torch.ones(2, 5, 1, dtype=dtype, requires_grad=True)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    out = layer(x, x, x, k_padding_mask=mask)[0]
    assert not out[1].any()
    if causal:
        assert not out[0, :2].any()
    gradients = torch.autograd.grad(out.sum() * 10, (x, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in gradients)


@pytest.mark.parametrize("causal", [True, False])
def test_normalized_reads_with_large_finite_query_and_summary(causal):
    layer = _identity(causal=causal).float()
    x = torch.full((2, 5, 1), 1e13, requires_grad=True)
    out = layer(x, x, x)[0]
    torch.testing.assert_close(out, x, rtol=3e-7, atol=0)
    assert all(
        g.isfinite().all()
        for g in torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "target_dtype,dtype,query,key,value",
    [
        (torch.float32, torch.float32, -44.0, -44.0, 32.0),
        (torch.float32, torch.float32, -1.0, -89.0, 128.0),
        (torch.float64, torch.float32, -54.0, -54.0, 1e6),
        (torch.float64, torch.float64, -355.0, -355.0, 32.0),
        (torch.float64, torch.float64, -375.0, -375.0, 1e20),
    ],
)
def test_tiny_epsilon_nonempty_reads_and_all_gradients(
    causal, target_dtype, dtype, query, key, value
):
    from math import log

    epsilon = torch.finfo(dtype).tiny
    model = (
        _config(
            embedding_dim=1,
            num_heads=1,
            query_key_projection_dim=0,
            value_projection_dim=0,
            epsilon=epsilon,
            causal_attention_mask_flag=causal,
            target_dtype=target_dtype,
        )
        .build()
        .to(dtype=dtype)
    )
    projector = model.projector
    with torch.no_grad():
        for role, scalar in (
            ("query", query),
            ("key", key),
            ("value", value),
            ("output", 1.0),
        ):
            child = getattr(projector, f"{role}_model")
            child.weight_params.fill_(scalar)
            child.bias_params.zero_()
    x = torch.ones(1, 1, 1, dtype=dtype, requires_grad=True)
    actual = model(x, x, x)[0]
    # One visible negative Q/K pair has log mass q + k. The logistic
    # formula never multiplies two near-underflow feature values.
    q = _affine(x, projector.query_model).double()
    k = _affine(x, projector.key_model).double()
    v = _affine(x, projector.value_model).double()
    probability = torch.sigmoid(q + k - log(epsilon))
    expected = _affine((probability * v).to(dtype), projector.output_model)
    rtol = 3e-6 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=0)
    wrt = (x, *model.parameters())
    actual_gradients = torch.autograd.grad(actual.sum(), wrt)
    expected_gradients = torch.autograd.grad(expected.sum(), wrt)
    torch.testing.assert_close(actual_gradients, expected_gradients, rtol=rtol, atol=0)
