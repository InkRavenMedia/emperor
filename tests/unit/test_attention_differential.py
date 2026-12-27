"""Direct tests of differential attention, with signed reads observed before head normalization."""

import sys
from dataclasses import replace
from math import exp, log, sqrt

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.support.attention import build_attention_config


@pytest.fixture(autouse=True)
def isolate_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7414)
        yield


def _config(**options):
    linear = LinearLayerConfig(bias_flag=True)
    config = build_attention_config(
        attention.DifferentialAttentionConfig,
        batch_size=3,
        num_heads=2,
        embedding_dim=4,
        query_key_projection_dim=8,
        value_projection_dim=6,
        target_sequence_length=7,
        source_sequence_length=9,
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


def _identity(projection):
    with torch.no_grad():
        torch.nn.init.eye_(projection.weight_params)
        projection.bias_params.zero_()


def test_default_coefficient_initialization_and_head_normalization():
    layer = _config(query_key_projection_dim=4096).build()
    processor = layer.processor
    assert processor.reshaper is layer.reshaper
    for factors in (processor.lambda_query, processor.lambda_key):
        assert factors.shape == (2, 1024)
        assert factors.detach().std().item() == pytest.approx(0.1, abs=0.01)
    assert processor.head_norm.eps == 1e-5
    assert processor.head_norm.elementwise_affine is False


@pytest.mark.parametrize(
    "epsilon", [torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).max]
)
def test_valid_endpoints_for_depth_and_normalization(epsilon):
    layer = _config(layer_index=sys.maxsize, rms_epsilon=epsilon).build()
    assert layer.processor.lambda_init == pytest.approx(0.8)
    assert layer.processor.head_norm.eps == epsilon


def test_half_precision_head_scale_is_applied_before_rounding_the_two_stream_read():
    layer = _config(
        num_heads=1,
        embedding_dim=8,
        query_key_projection_dim=6,
        value_projection_dim=0,
        target_dtype=torch.float16,
    ).build()
    _identity(layer.projector.value_model)
    _identity(layer.projector.output_model)
    values = torch.arange(1, 9, dtype=torch.float16).unsqueeze(0)
    with torch.no_grad():
        layer.processor.lambda_query.zero_()
        layer.processor.head_scale.copy_(values[0])
    # One source gives both streams mass one and a coefficient of 0.2.
    actual = layer(values, values, values)[0]
    read = values.float() * 0.8
    normalized = read / (read.square().mean() + 1e-5).sqrt()
    expected = normalized * (values.float() * 0.8)
    torch.testing.assert_close(actual, expected.half(), atol=0, rtol=0)


@pytest.mark.parametrize("coefficient", [0.0, 1.0, 1.7])
def test_uniform_branches_have_signed_row_mass_before_normalization(coefficient):
    layer = _config(query_key_projection_dim=0, value_projection_dim=0).build()
    _identity(layer.projector.value_model)
    _identity(layer.projector.output_model)
    processor = layer.processor
    with torch.no_grad():
        processor.lambda_query.fill_(1)
        processor.lambda_key.zero_()
        processor.lambda_key[0, 0] = log(1 + coefficient - 0.2)
    reads = []
    handle = processor.head_norm.register_forward_pre_hook(
        lambda module, inputs: reads.append(inputs[0].detach())
    )
    q = torch.zeros(2, 4, dtype=torch.float64)
    k = torch.zeros(3, 4, dtype=q.dtype)
    v = torch.tensor([[3, 2, 1, 0], [1, 1, 1, 1], [1, 0, 5, 6]], dtype=q.dtype)
    mask = torch.tensor([[False, True, False], [True, True, True]])
    output, weights, loss = layer(q, k, v, attention_mask=mask)
    handle.remove()
    assert weights is loss is None
    assert len(reads) == 1
    expected = torch.stack(
        [(1 - coefficient) * (v[0] + v[2]) / 2, torch.zeros_like(v[0])]
    )
    torch.testing.assert_close(
        reads[0].transpose(0, 1).reshape_as(q), expected, atol=1e-14, rtol=0
    )
    if coefficient == 1:
        torch.testing.assert_close(output, torch.zeros_like(output), atol=1e-12, rtol=0)


def test_basis_values_reveal_two_different_row_distributions_and_signed_mass():
    layer = _config(
        num_heads=1, query_key_projection_dim=0, value_projection_dim=0
    ).build()
    for model in (
        layer.projector.query_model,
        layer.projector.key_model,
        layer.projector.value_model,
    ):
        _identity(model)
    with torch.no_grad():
        layer.processor.lambda_key.zero_()
    q = torch.tensor([[2.0, 0.0, 0.0, 3.0]], dtype=torch.float64)
    k = torch.tensor(
        [[3, 0, 0, 0], [0, 0, 0, 3], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=q.dtype
    )
    values = torch.eye(4, dtype=q.dtype)
    reads = []
    handle = layer.processor.head_norm.register_forward_pre_hook(
        lambda module, inputs: reads.append(inputs[0].detach())
    )
    layer(q, k, values, attention_mask=torch.tensor([[False, False, False, True]]))
    handle.remove()
    a, b = exp(6 / sqrt(2)), exp(9 / sqrt(2))
    expected = q.new_tensor([a, 1, 1, 0]) / (a + 2) - 0.2 * q.new_tensor(
        [1, b, 1, 0]
    ) / (b + 2)
    torch.testing.assert_close(reads[0].flatten(), expected, rtol=0, atol=1e-14)
    assert reads[0].sum().item() == pytest.approx(0.8, rel=0, abs=1e-14)
    assert reads[0][0, 0, 1] < 0


def _affine(inputs, child):
    return inputs @ child.weight_params + child.bias_params


def _explicit_signed_oracle(layer, q, k, v, pair, padding):
    """Enumerate eligible source positions. Compute a signed matrix before multiplying V."""
    project = layer.projector
    process = layer.processor
    initial = 0.8 - 0.6 * exp(-0.3 * 3)
    factors = [
        torch.dot(process.lambda_query[i], process.lambda_key[i]).exp()
        for i in range(2)
    ]
    coefficient = factors[0] - factors[1] + initial
    query = _affine(q, project.query_model).reshape(2, 3, 2, 2, 2)
    key = _affine(k, project.key_model).reshape(2, 5, 2, 2, 2)
    value = _affine(v, project.value_model).reshape(2, 5, 2, 3)
    reads = []
    for batch in range(2):
        for head in range(2):
            rows = []
            for t in range(3):
                bias = pair[2 * batch + head, t] + padding[batch]
                valid = bias.isfinite()
                if layer.cfg.causal_attention_mask_flag:
                    valid &= torch.arange(5) <= t
                if not valid.any():
                    rows.append(value.new_zeros(3))
                    continue
                probabilities = []
                for stream in range(2):
                    scores = (
                        key[batch, valid, head, stream] @ query[batch, t, head, stream]
                    )
                    logits = scores / sqrt(2) + bias[valid]
                    unnormalized = (logits - logits.max()).exp()
                    probabilities.append(unnormalized / unnormalized.sum())
                signed = probabilities[0] - coefficient * probabilities[1]
                rows.append(signed @ value[batch, valid, head])
            reads.append(torch.stack(rows))
    reads = torch.stack(reads)
    scaled = reads / (reads.square().mean(dim=-1, keepdim=True) + 0.03).sqrt()
    normalized = scaled * process.head_scale * (1 - initial)
    merged = normalized.view(2, 2, 3, 3).transpose(1, 2).reshape(2, 3, 6)
    return reads, _affine(merged, project.output_model)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch_first", [True, False])
def test_rectangular_masked_reads_and_all_gradients_match_direct_signed_matrix(
    causal, batch_first
):
    cfg = _config(
        layer_index=3,
        rms_epsilon=0.03,
        causal_attention_mask_flag=causal,
        batch_first_flag=batch_first,
    )
    layer = cfg.build().eval()
    with torch.no_grad():
        layer.processor.head_scale.copy_(torch.tensor([0.75, -1.0, 1.5]))
        layer.projector.output_model.bias_params.fill_(0.25)
    q, k, v = [
        torch.randn(2, 4, n, dtype=torch.float64).transpose(1, 2).requires_grad_()
        for n in (3, 5, 5)
    ]
    pair = torch.randn(4, 3, 5, dtype=q.dtype)
    pair[0, 0, :] = -torch.inf
    pair[1, 0, :] = -torch.inf
    pair[3, 2, 1] = -torch.inf
    pair.requires_grad_()
    padding = torch.tensor(
        [[-0.7, 0, 0, -torch.inf, 0], [-torch.inf, 0.2, 0, 0, -torch.inf]],
        dtype=q.dtype,
        requires_grad=True,
    )
    reads = []
    handle = layer.processor.head_norm.register_forward_pre_hook(
        lambda module, inputs: reads.append(inputs[0].detach())
    )
    inputs = (q, k, v) if batch_first else tuple(x.transpose(0, 1) for x in (q, k, v))
    layer.validate_attention_masks(inputs[0], inputs[1], padding, pair)
    out, weights, loss = layer(*inputs, k_padding_mask=padding, attention_mask=pair)
    handle.remove()
    actual = out if batch_first else out.transpose(0, 1)
    expected_read, expected = _explicit_signed_oracle(layer, q, k, v, pair, padding)
    assert weights is loss is None
    torch.testing.assert_close(reads[0], expected_read, atol=2e-13, rtol=2e-13)
    torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-13)
    torch.testing.assert_close(
        actual[0, 0], layer.projector.output_model.bias_params, atol=0, rtol=0
    )
    cotangent = torch.randn_like(actual)
    parameters = (q, k, v, pair, padding, *layer.parameters())
    actual_grads = torch.autograd.grad(actual, parameters, cotangent)
    expected_grads = torch.autograd.grad(expected, parameters, cotangent)
    for tensor, observed, reference in zip(
        parameters, actual_grads, expected_grads, strict=True
    ):
        torch.testing.assert_close(observed, reference, atol=2e-11, rtol=2e-11)
        if (
            tensor is layer.processor.lambda_query
            or tensor is layer.processor.lambda_key
        ):
            assert observed.abs().sum(-1).gt(0).all()
    assert not actual_grads[1][padding.isneginf()].any()
    assert not actual_grads[2][padding.isneginf()].any()


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("causal", [True, False])
def test_first_query_sees_only_permitted_patches_and_its_own_example(training, causal):
    layer = (
        _config(causal_attention_mask_flag=causal, value_projection_dim=0)
        .build()
        .train(training)
    )
    with torch.no_grad():
        for model in (layer.projector.query_model, layer.projector.key_model):
            model.weight_params.zero_()
            model.bias_params.zero_()
        layer.processor.lambda_query.zero_()
    _identity(layer.projector.value_model)
    _identity(layer.projector.output_model)
    tokens = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1).requires_grad_()
    excluded = torch.tensor([[False, True, False, False], [False, False, False, False]])
    original = layer(tokens, tokens, tokens, k_padding_mask=excluded)[0]
    changed = tokens.detach().clone()
    changed[0, 1] += 100
    changed[1] -= 50
    same = layer(changed, changed, changed, k_padding_mask=excluded)[0]
    torch.testing.assert_close(original[0], same[0], atol=0, rtol=0)
    changed[0, 3] += 1
    late = layer(changed, changed, changed, k_padding_mask=excluded)[0]
    assert torch.equal(original[0, 0], late[0, 0]) is causal
    assert not torch.equal(original[0, -1], late[0, -1])
    (grad,) = torch.autograd.grad(original[0, 0, 0], tokens)
    assert not grad[1].any()
    assert not grad[0, 1].any()
    assert bool(grad[0, -1].any()) is not causal
    assert grad[0, 0].any()


_LAYER_INDEX = "layer_index must be a nonnegative platform index."
_RMS_EPSILON = "rms_epsilon must be positive, normal and finite in float32."
_EXTRA_SOURCES = "Differential attention does not support source memory, key/value bias or zero attention."


@pytest.mark.parametrize(
    "setting, invalid, message",
    [
        (
            "query_key_projection_dim",
            6,
            "Differential attention requires even query/key width per head.",
        ),
        ("layer_index", -1, _LAYER_INDEX),
        ("layer_index", True, _LAYER_INDEX),
        ("layer_index", 1.0, _LAYER_INDEX),
        ("rms_epsilon", False, _RMS_EPSILON),
        ("rms_epsilon", 0, _RMS_EPSILON),
        ("rms_epsilon", -0.5, _RMS_EPSILON),
        ("rms_epsilon", 1e-50, _RMS_EPSILON),
        ("rms_epsilon", float("inf"), _RMS_EPSILON),
        ("rms_epsilon", float("nan"), _RMS_EPSILON),
        (
            "dropout_probability",
            0.1,
            "Differential attention requires zero dropout_probability.",
        ),
        ("zero_attention_flag", True, _EXTRA_SOURCES),
        ("add_key_value_bias_flag", True, _EXTRA_SOURCES),
    ],
)
def test_invalid_settings_rejected_before_projection_initialization(
    setting, invalid, message
):
    config = _config(**{setting: invalid})
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError) as raised:
        config.build()
    assert str(raised.value) == message
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("memory", [False, True])
def test_unsupported_source_or_position_terms_are_rejected_before_initialization(
    memory,
):
    from emperor.augmentations.adaptive_parameters import SumGroupingConfig
    from emperor.embedding.relative import DynamicPositionalBiasConfig

    cfg = _config(query_key_projection_dim=0, value_projection_dim=0)
    if memory:
        cfg.source_memory_flag = True
        cfg.source_memory_config = attention.AttentionSourceMemoryConfig(
            embedding_dim=4, grouping_config=SumGroupingConfig(chunk_size=2)
        )
    else:
        cfg.relative_positional_embedding_config = DynamicPositionalBiasConfig(
            num_heads=2, embedding_dim=4, max_positions=8
        )
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError) as raised:
        cfg.build()
    assert str(raised.value) == (
        _EXTRA_SOURCES
        if memory
        else "Differential attention does not support relative positional logits."
    )
    assert torch.equal(state, torch.random.get_rng_state())


def test_invalid_forward_calls_stop_before_any_projection():
    layer = _config().build()
    x = torch.randn(2, 4, 4, dtype=torch.float64)
    calls = []
    with layer.projector.query_model.register_forward_pre_hook(
        lambda module, args: calls.append(1)
    ):
        for name in ("static_k", "static_v"):
            with pytest.raises(ValueError) as raised:
                layer(x, x, x, **{name: x})
            assert (
                str(raised.value)
                == "Differential attention does not support static keys or values."
            )
        with pytest.raises(RuntimeError, match="key shape"):
            layer(x, x, x[:, :-1])
        for bad in (torch.ones(3, 4), torch.full((4, 4), torch.inf)):
            with pytest.raises((ValueError, RuntimeError)):
                layer.validate_attention_masks(x, x, None, bad)
            with pytest.raises((ValueError, RuntimeError)):
                layer(x, x, x, attention_mask=bad)
    assert not calls


def test_overrides_and_strict_restore_preserve_coefficient_geometry_and_affine_scale():
    torch.manual_seed(211)
    template = _config(layer_index=5, causal_attention_mask_flag=True, rms_epsilon=0.1)
    overrides = attention.DifferentialAttentionConfig(
        layer_index=0, causal_attention_mask_flag=False
    )
    layer = template.build(overrides)
    assert template.layer_index == 5 and template.causal_attention_mask_flag
    assert layer.processor.lambda_init == pytest.approx(0.2)
    assert layer.processor.head_norm.eps == 0.1
    assert not layer.causal_attention_mask_flag
    assert (
        layer.processor.lambda_query.shape == layer.processor.lambda_key.shape == (2, 2)
    )
    assert layer.processor.head_scale.shape == (3,)
    assert not torch.equal(layer.processor.lambda_query, layer.processor.lambda_key)
    with torch.no_grad():
        layer.processor.head_scale[1] = -1.75
    replica = template.build(overrides)
    replica.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(1, 3, 4, dtype=torch.float64)
    torch.testing.assert_close(layer(x, x, x)[0], replica(x, x, x)[0], atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("empty", [False, True])
def test_singleton_reads_are_finite_for_large_coefficients_and_nontrivial_scores(
    dtype, empty
):
    layer = _config(
        target_dtype=dtype, query_key_projection_dim=0, value_projection_dim=0
    ).build()
    for model in (
        layer.projector.query_model,
        layer.projector.key_model,
        layer.projector.value_model,
        layer.projector.output_model,
    ):
        _identity(model)
    with torch.no_grad():
        layer.processor.lambda_query.fill_(20)
        layer.processor.lambda_key[0].fill_(100)
        layer.processor.lambda_key[1].fill_(99)
    q = torch.tensor([[[500, -1000, -250, 1500]]], dtype=dtype, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.ones_like(q, requires_grad=True)
    mask = torch.tensor([[empty]])
    out, weights, loss = layer(q, k, v, k_padding_mask=mask)
    assert weights is loss is None
    assert out.dtype == dtype and out.shape == q.shape and out.device == q.device
    expected = torch.full_like(q, 0 if empty else -0.8)
    torch.testing.assert_close(out, expected)
    for grad in torch.autograd.grad(out.sum(), (q, k, v, *layer.parameters())):
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("source_mask", ["none", "shared", "per_head"])
def test_autocast_and_lower_precision_match_unrounded_control(source_mask):
    torch.manual_seed(463)
    cfg = _config(target_dtype=torch.float32)
    layer = cfg.build()
    x = torch.randn(2, 5, 4, requires_grad=True)
    mask = None
    if source_mask != "none":
        size = 1 if source_mask == "shared" else 4
        mask = torch.randn(size, 5, 5)
        mask[:, 2, :] = -torch.inf
    expected = layer(x, x, x, attention_mask=mask)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, x, x, attention_mask=mask)[0]
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, expected, atol=0.035, rtol=0.025)
    (grad,) = torch.autograd.grad(out.square().sum(), x)
    assert torch.isfinite(grad).all()


def test_expert_children_run_once_and_contribute_both_differentiable_losses():
    from tests.support.attention import make_mixture_of_experts_model_config

    expert = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = expert.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    layer = _config(
        query_key_projection_dim=0,
        value_projection_dim=0,
        query_model_config=expert,
        output_model_config=expert,
    ).build()
    x = torch.randn(2, 4, 4, dtype=torch.float64, requires_grad=True)
    losses = []

    def record(module, inputs, result):
        losses.append(result.loss)

    with (
        layer.projector.query_model.register_forward_hook(record),
        layer.projector.output_model.register_forward_hook(record),
    ):
        out, weights, loss = layer(x, x, x)
    assert torch.isfinite(out).all() and weights is None
    assert len(losses) == 2 and all(value.requires_grad for value in losses)
    actual = losses[0] + losses[1]
    torch.testing.assert_close(loss, actual)
    torch.testing.assert_close(
        torch.autograd.grad(loss, x, retain_graph=True), torch.autograd.grad(actual, x)
    )


def test_monitor_does_not_infer_a_probability_map_from_the_signed_read():
    from tests.support.monitor import CaptureLightningModule, TrainerStub

    model = _config().build()
    trainer = TrainerStub()
    wrapper = CaptureLightningModule(layer=model)
    monitor = attention.AttentionMonitorCallback(log_every_n_steps=1)
    tokens = torch.randn(2, 5, 4, dtype=torch.float64)
    monitor.on_fit_start(trainer, wrapper)
    try:
        model(tokens, tokens, tokens)
        assert "layer/attention/output_norm" in wrapper.logged_tags
        assert not any(
            "entropy" in name or "approximate" in name or "max_probability" in name
            for name in wrapper.logged_tags
        )
    finally:
        monitor.on_fit_end(trainer, wrapper)
    assert monitor._tracker_manager.module_names == ()


def test_extreme_coefficient_preserves_dominant_branch_after_exponent_guard():
    layer = _config(
        num_heads=1,
        query_key_projection_dim=0,
        value_projection_dim=0,
        target_dtype=torch.float32,
    ).build()
    for model in (
        layer.projector.query_model,
        layer.projector.key_model,
        layer.projector.value_model,
        layer.projector.output_model,
    ):
        _identity(model)
    with torch.no_grad():
        layer.processor.lambda_query.fill_(1e12)
        layer.processor.lambda_key[0].fill_(1e12)
        layer.processor.lambda_key[1].fill_(1e11)
    query = torch.tensor([[10.0, 0, 0, 10.0]])
    key = torch.tensor([[10.0, 0, 0, 0], [0, 0, 0, 10.0]])
    value = torch.tensor([[10.0, 10.0, 10.0, 10.0], [1.0, 1.0, 1.0, 1.0]])
    out = layer(query, key, value)[0]
    torch.testing.assert_close(out, torch.full_like(query, -0.8))


def test_representable_exponent_does_not_shrink_a_small_signed_read():
    layer = _config(
        query_key_projection_dim=0, value_projection_dim=0, target_dtype=torch.float32
    ).build()
    _identity(layer.projector.value_model)
    _identity(layer.projector.output_model)
    with torch.no_grad():
        layer.processor.lambda_query.fill_(1)
        layer.processor.lambda_key[0].fill_(20)
        layer.processor.lambda_key[1].zero_()
    value = torch.full((1, 4), 1e-10)
    actual = layer(value, value, value)[0]
    read = (1 - (exp(20) - 1 + 0.2)) * 1e-10
    expected = 0.8 * read / sqrt(read**2 + 1e-5)
    torch.testing.assert_close(actual, torch.full_like(value, expected))


def test_unrepresentable_layer_index_fails_before_initialization():
    cfg = _config(layer_index=10**400)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="layer_index"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())
