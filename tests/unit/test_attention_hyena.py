"""Direct causal Hyena recurrence and lag filters without FFTs or convolutions."""

import math

import pytest
import torch

from emperor.linears import LinearLayerConfig


def config(**updates):
    from emperor.attention import HyenaMixerConfig

    base = dict(
        embedding_dim=3,
        sequence_length=9,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    )
    return HyenaMixerConfig(**(base | updates))


def explicit_short(layer, x, mask):
    projected = x @ layer.input_model.weight_params + layer.input_model.bias_params
    projected = projected.masked_fill(mask[..., None], 0)
    weights = layer.short_filter.weight[:, 0]
    rows = []
    for t in range(x.size(1)):
        total = layer.short_filter.bias
        for lag in range(min(t + 1, weights.size(1))):
            total = total + projected[:, t - lag] * weights[:, -lag - 1]
        rows.append(total)
    return torch.stack(rows, dim=1).masked_fill(mask[..., None], 0)


def explicit_kernel(layer, x, order):
    rows = []
    for lag in range(x.size(1)):
        position = lag / 8
        phase = 2 * math.pi * lag / 9
        encoding = x.new_tensor([position, math.cos(phase), math.sin(phase)])
        affine = encoding @ layer.lag_embedding.weight.T + layer.lag_embedding.bias
        features = (affine * layer.frequency).sin()
        raw = (
            features @ layer.filter_model.weight_params + layer.filter_model.bias_params
        )
        window = (-position * layer.decay_rates.abs()).exp()
        rows.append(raw.view(order - 1, 2) * window)
    return torch.stack(rows)


def explicit_recurrence(layer, x, mask, order):
    gates = explicit_short(layer, x, mask).split(2, dim=-1)
    filters = explicit_kernel(layer, x, order)
    state = gates[order]
    for stage in range(order - 1):
        inputs = state * gates[order - stage - 1]
        sequence = []
        for t in range(x.size(1)):
            total = inputs[:, t] * layer.diagonal[stage]
            for lag in range(t + 1):
                total = total + inputs[:, t - lag] * filters[lag, stage]
            sequence.append(total)
        state = torch.stack(sequence, dim=1)
    read = (state * gates[0]) @ layer.output_model.weight_params
    return (read + layer.output_model.bias_params).masked_fill(mask[..., None], 0)


@pytest.mark.parametrize("order,kernel", [(2, 1), (3, 4), (4, 7)])
@pytest.mark.parametrize("batch_first", [False, True])
def test_multistage_filter_gate_and_diagonal_match_direct_values_and_gradients(
    order, kernel, batch_first
):
    torch.manual_seed(138)
    layer = (
        config(
            order=order,
            hidden_dim=2,
            kernel_size=kernel,
            filter_dim=5,
            batch_first_flag=batch_first,
        )
        .build()
        .double()
    )
    values = torch.randn(2, 5, 6, dtype=torch.float64)[..., ::2].requires_grad_()
    tokens = values if batch_first else values.transpose(0, 1)
    padding = torch.tensor([[False, True, False, False, False], [True] * 5])
    mask = torch.zeros_like(padding, dtype=values.dtype).masked_fill(
        padding, -torch.inf
    )
    out, weights, loss = layer(tokens, tokens, tokens, mask)
    assert weights is None and loss is None
    actual = out if batch_first else out.transpose(0, 1)
    expected = explicit_recurrence(layer, values, padding, order)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    leaves = (values, *layer.parameters())
    seed = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, leaves, seed)
    reference = torch.autograd.grad(expected, leaves, seed)
    torch.testing.assert_close(gradients, reference, rtol=2e-11, atol=2e-11)
    assert not gradients[0][padding].any() and not actual[padding].any()
    assert all(g.any() for g in gradients)


@pytest.mark.parametrize("training", [True, False])
def test_multistage_prefix_padding_and_batch_isolation(training):
    torch.manual_seed(7171)
    layer = config(order=3, hidden_dim=4).build().double().train(training)
    x = torch.randn(2, 9, 3, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor(
        [[False, True, False, False, False, False, False, False, False], [False] * 9]
    )
    y = layer(x, x, x, mask)[0]
    dirty = x.detach().masked_fill(mask[..., None], torch.nan)
    dirty[1] += 3
    torch.testing.assert_close(
        layer(dirty, dirty, dirty, mask)[0][0], y[0], atol=0, rtol=0
    )
    dirty[0, 4:] += 1
    other = layer(dirty, dirty, dirty, mask)[0]
    torch.testing.assert_close(other[0, :4], y[0, :4], atol=2e-12, rtol=2e-12)
    prefix = x[0, :4]
    torch.testing.assert_close(
        layer(prefix, prefix, prefix, mask[0, :4])[0], y[0, :4], atol=2e-12, rtol=2e-12
    )
    assert not torch.allclose(other[0, 4:], y[0, 4:])
    gradient = torch.autograd.grad(y[0, 3].sum(), x)[0]
    torch.testing.assert_close(
        gradient[0, 4:], torch.zeros_like(gradient[0, 4:]), rtol=0, atol=2e-12
    )
    assert gradient[0, 0].abs().max() > 1e-10
    assert not gradient[1].any() and not gradient[mask].any()


def unit_gate_layer(sequence_length=9):
    layer = (
        config(embedding_dim=1, kernel_size=1, sequence_length=sequence_length)
        .build()
        .double()
    )
    with torch.no_grad():
        layer.input_model.weight_params.copy_(torch.tensor([[0.0, 0.0, 1.0]]))
        layer.input_model.bias_params.copy_(torch.tensor([1.0, 1.0, 0.0]))
        layer.short_filter.weight.fill_(1)
        layer.short_filter.bias.zero_()
        layer.filter_model.weight_params.zero_()
        layer.filter_model.bias_params.fill_(1)
        layer.diagonal.zero_()
        layer.output_model.weight_params.fill_(1)
        layer.output_model.bias_params.zero_()
    return layer


def test_two_token_impulse_reaches_full_lag_without_oversized_saved_spectra():
    layer = unit_gate_layer(sequence_length=2)
    impulse = torch.tensor([[1.0], [0.0]], dtype=torch.float64, requires_grad=True)
    bins = []

    def save(tensor):
        if tensor.is_complex():
            bins.append(tensor.size(-1))
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        out = layer(impulse, impulse, impulse)[0]
    expected = impulse.new_tensor([[1.0], [100 ** (-1 / 1.5)]])
    torch.testing.assert_close(out, expected, rtol=2e-7, atol=1e-14)
    # Padding T positions to 2T needs at most T+1 one-sided frequency bins.
    assert bins and max(bins) <= len(impulse) + 1
    torch.testing.assert_close(
        torch.autograd.grad(out[-1].sum(), impulse)[0],
        expected.flip(0),
        rtol=2e-7,
        atol=1e-14,
    )


def test_late_impulse_cannot_wrap_and_zero_kernel_preserves_only_diagonal():
    layer = unit_gate_layer()
    first = torch.zeros(7, 1, dtype=torch.float64)
    first[0] = 1
    last = first.flip(0)
    expected = (
        -torch.arange(7, dtype=first.dtype) * layer.decay_rates.item() / 8
    ).exp()
    torch.testing.assert_close(
        layer(first, first, first)[0][:, 0], expected, atol=2e-13, rtol=2e-13
    )
    torch.testing.assert_close(layer(last, last, last)[0], last, atol=2e-13, rtol=2e-13)
    with torch.no_grad():
        layer.filter_model.bias_params.zero_()
        layer.diagonal.fill_(-0.75)
    x = torch.randn(7, 1, dtype=torch.float64)
    torch.testing.assert_close(layer(x, x, x)[0], -0.75 * x, atol=0, rtol=0)


@pytest.mark.parametrize("rate", [-1e6, 1e6])
def test_steep_decay_keeps_lag_zero_and_finite_gradients(rate):
    layer = unit_gate_layer()
    layer.decay_rates.fill_(rate)
    x = torch.randn(7, 1, dtype=torch.float64, requires_grad=True)
    y = layer(x, x, x)[0]
    torch.testing.assert_close(y, x, atol=2e-13, rtol=2e-13)
    gradients = torch.autograd.grad(y.square().sum(), (x, *layer.parameters()))
    assert all(g.isfinite().all() for g in gradients)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("hidden_dim", 0),
        ("hidden_dim", True),
        ("filter_dim", 1.0),
        ("filter_dim", -1),
        ("kernel_size", 0),
        ("kernel_size", False),
        ("order", 1),
        ("order", 2.0),
        ("order", True),
        ("causal_attention_mask_flag", False),
        ("causal_attention_mask_flag", None),
        ("filter_model_config", object()),
    ],
)
def test_invalid_hyena_geometry_or_templates_fail_before_rng(field, invalid):
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field) as error:
        config(**{field: invalid}).build()
    if field in ("hidden_dim", "filter_dim", "kernel_size"):
        assert str(error.value) == f"{field} must be a positive integer."
    elif field == "order":
        assert str(error.value) == "order must be an integer of at least two."
    elif field == "causal_attention_mask_flag":
        assert str(error.value) == "Hyena requires causal_attention_mask_flag=True."
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("length", [1, 5])
def test_default_filter_shapes_singleton_dtypes_strict_reload_and_overflow(
    dtype, length
):
    torch.manual_seed(701)
    cfg = config(sequence_length=length, target_dtype=dtype)
    layer = cfg.build()
    assert layer.short_filter.groups == 9 and layer.short_filter.kernel_size == (3,)
    assert layer.diagonal.shape == layer.decay_rates.shape == (1, 3)
    assert layer.filter_model.weight_params.shape == (16, 3)
    assert layer.frequency.eq(1).all()
    tolerance = 0.005 if dtype in (torch.float16, torch.bfloat16) else 2e-7
    assert layer.decay_rates[0, 0].item() == pytest.approx(
        math.log(100) / 1.5, rel=tolerance
    )
    assert layer.decay_rates[0, -1].item() == pytest.approx(
        math.log(100) / 0.3, rel=tolerance
    )
    x = torch.rand(length, 3, dtype=dtype, requires_grad=True)
    actual = layer(x, x, x)[0]
    assert actual.dtype == dtype and actual.shape == x.shape
    fresh = cfg.build()
    fresh.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(fresh(x, x, x)[0], actual, atol=0, rtol=0)
    actual.float().square().sum().backward()
    assert all(p.grad.isfinite().all() for p in (x, *layer.parameters()))
    large = torch.zeros(length + 1, 3, dtype=dtype)
    with pytest.raises(ValueError, match="sequence_length"):
        layer(large, large, large)


def test_hyena_meta_shape_inference_and_cpu_autocast():
    layer = config(hidden_dim=4, order=3).build()
    x = torch.rand(2, 5, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, x, x)[0]
    assert out.dtype == x.dtype and out.isfinite().all()
    value = x.to("meta")
    y = layer.to("meta")(value, value, value)[0]
    assert y.device == value.device and y.shape == value.shape


def expert_template():
    from tests.support.attention import make_mixture_of_experts_model_config

    model = make_mixture_of_experts_model_config(
        3, 3, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = model.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.3
    return model


def test_hyena_valid_token_losses_and_shared_lag_loss_each_count_once():
    torch.manual_seed(31)
    layer = config(filter_dim=4, projection_model_config=expert_template()).build()
    x = torch.rand(2, 5, 3, requires_grad=True)
    mask = torch.tensor(
        [[False, True, False, False, False], [True, False, False, False, True]]
    )
    seen = []

    def observe(module, args, result):
        seen.append((module, result.hidden.size(0), result.loss))

    with (
        layer.input_model.register_forward_hook(observe),
        layer.output_model.register_forward_hook(observe),
        layer.filter_model.register_forward_hook(observe),
    ):
        out, _, loss = layer(x, x, x, mask)
    assert [(m, size) for m, size, _ in seen] == [
        (layer.input_model, 7),
        (layer.filter_model, 5),
        (layer.output_model, 7),
    ]
    assert len({id(m) for m, _, _ in seen}) == 3
    expected = sum(item for _, _, item in seen)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    leaves = (x, layer.lag_embedding.weight)
    gradients = torch.autograd.grad(loss, leaves, retain_graph=True)
    torch.testing.assert_close(gradients, torch.autograd.grad(expected, leaves))
    assert not gradients[0][mask].any() and gradients[0][~mask].any()
    assert gradients[1].any()
    dirty = x.detach().masked_fill(mask[..., None], torch.nan)
    changed, _, other_loss = layer(dirty, dirty, dirty, mask)
    torch.testing.assert_close((out, loss), (changed, other_loss), atol=0, rtol=0)
    empty, _, lag_loss = layer(x, x, x, torch.ones_like(mask))
    assert not empty.any() and not torch.autograd.grad(lag_loss, x)[0].any()
    torch.testing.assert_close(lag_loss, seen[1][2], rtol=0, atol=0)


def test_lag_generator_with_penalties_is_independent_of_batches_and_masks():
    torch.manual_seed(32)
    layer = config(filter_dim=5, order=3, filter_model_config=expert_template()).build()
    x = torch.rand(2, 5, 3)
    y, _, loss = layer(x, x, x)
    mask = torch.tensor([[False] * 5, [True, True, False, False, False]])
    x[1] += 5
    changed, _, other_loss = layer(x, x, x, mask)
    torch.testing.assert_close((changed[0], other_loss), (y[0], loss), rtol=0, atol=0)
    prefix = x[0, :3]
    torch.testing.assert_close(
        layer(prefix, prefix, prefix)[0], y[0, :3], rtol=1e-5, atol=1e-6
    )


def test_stateful_lag_balancing_rejected_before_projection_initialization():
    from emperor.sampler import SignBalanceConfig

    template = expert_template()
    sampler = template.stack_config.layer_config.layer_model_config.sampler_config
    sampler.switch_loss_weight = 0.0
    sampler.balancing_config = SignBalanceConfig(gain=0.1)
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match=r"^HyenaMixerConfig\.filter_model_config.*stateless"
    ):
        config(filter_model_config=template).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["input", "filter", "output"])
def test_hyena_grouped_descendant_rejected_with_owning_role(role):
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    field = role + "_model_config"
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=field):
        config(**{field: grouped_projection_model_config()}).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_independent_lag_readout_override_uses_a_real_adaptive_stack():
    from emperor.attention import HyenaMixerConfig
    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )

    template = projection_stack_config(
        default_adaptive_projection(hidden_dim=6, num_layers=1),
        num_layers=2,
        hidden_dim=7,
    )
    cfg = config(filter_dim=5, hidden_dim=4)
    layer = cfg.build(HyenaMixerConfig(order=3, filter_model_config=template))
    assert (
        layer.filter_model.cfg.input_dim == 5 and layer.filter_model.cfg.output_dim == 8
    )
    assert len(layer.filter_model.layers) == 2
    assert layer.input_model.weight_params.shape == (3, 16)
    assert layer.output_model.weight_params.shape == (4, 3)
    assert cfg.order is None and cfg.filter_model_config is None
    assert template.input_dim is None and template.output_dim is None
    x = torch.rand(2, 4, 3, requires_grad=True)
    out, _, loss = layer(x, x, x)
    (out.square().mean() + (0 if loss is None else loss)).backward()
    assert all(p.grad.isfinite().all() for p in (x, *layer.parameters()))
