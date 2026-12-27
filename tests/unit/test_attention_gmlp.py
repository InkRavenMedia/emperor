"""Spatial gate reference calculations and boundary conditions for gMLP."""

from dataclasses import replace
from math import sqrt

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig


def config(**updates):
    return replace(
        attention.GMLPMixerConfig(
            sequence_length=7,
            embedding_dim=3,
            hidden_dim=5,
            batch_first_flag=True,
            input_model_config=LinearLayerConfig(bias_flag=True),
            output_model_config=LinearLayerConfig(bias_flag=True),
        ),
        **updates,
    )


def test_zero_gate_weights_and_unit_bias_preserve_the_first_half():
    torch.manual_seed(93)
    layer = config(gate_init_std=0.0).build().double()
    values = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
    out, weights, loss = layer(values, values, values)
    assert weights is None and loss is None
    content = torch.nn.functional.gelu(
        values @ layer.input_model.weight_params[:, :5]
        + layer.input_model.bias_params[:5]
    )
    expected = (
        content @ layer.output_model.weight_params + layer.output_model.bias_params
    )
    torch.testing.assert_close(out, expected, rtol=2e-13, atol=2e-13)
    out.sum().backward()
    assert not layer.input_model.weight_params.grad[:, 5:].any()
    assert layer.input_model.weight_params.grad[:, :5].any()


def _explicit_gate(layer, values, padding, causal):
    # Independent reference, direct token sums and population variance.
    pre = values @ layer.input_model.weight_params + layer.input_model.bias_params
    activation = pre * 0.5 * (1.0 + torch.erf(pre / 2.0**0.5))
    content, gate = activation[..., :5], activation[..., 5:]
    centered = gate - gate.mean(-1, keepdim=True)
    normalized = centered / (centered.square().mean(-1, keepdim=True) + 0.012).sqrt()
    affine = normalized * layer.gate_norm.weight + layer.gate_norm.bias
    result = []
    for t in range(values.size(1)):
        source_count = t + 1 if causal else values.size(1)
        mix = layer.gate_bias[t] + sum(
            layer.gate_weight[t, s] * affine[:, s] * (~padding[:, s, None])
            for s in range(source_count)
        )
        projected = (content[:, t] * mix) @ layer.output_model.weight_params
        result.append(
            (projected + layer.output_model.bias_params) * (~padding[:, t, None])
        )
    return torch.stack(result, dim=1)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch_first", [False, True])
def test_asymmetric_gate_matches_explicit_forward_and_all_gradients(
    causal, batch_first
):
    torch.manual_seed(902)
    layer = (
        config(
            batch_first_flag=batch_first,
            causal_attention_mask_flag=causal,
            norm_epsilon=0.012,
        )
        .build()
        .double()
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(-0.9, 0.9)
    x = torch.randn(2, 4, 6, dtype=torch.float64)[..., ::2].requires_grad_()
    padding = torch.tensor([[False, True, False, False], [True, True, True, True]])
    mask = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, -torch.inf)
    tokens = x if batch_first else x.transpose(0, 1)
    assert not tokens.is_contiguous()
    out, weights, loss = layer(tokens, tokens, tokens, k_padding_mask=mask)
    assert weights is None and loss is None
    actual = out if batch_first else out.transpose(0, 1)
    expected = _explicit_gate(layer, x, padding, causal)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    leaves = (x, *layer.parameters())
    seed = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, leaves, seed)
    reference = torch.autograd.grad(expected, leaves, seed)
    torch.testing.assert_close(gradients, reference, rtol=2e-11, atol=2e-11)
    assert not gradients[0][padding].any()
    assert not actual[padding].any()
    assert all(gradient.any() for gradient in gradients)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("training", [True, False])
def test_future_padding_and_batch_isolation_with_positive_controls(causal, training):
    torch.manual_seed(314)
    layer = (
        config(causal_attention_mask_flag=causal, gate_init_std=0.32)
        .build()
        .double()
        .train(training)
    )
    x = torch.randn(2, 7, 3, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor(
        [[False, True, False, False, False, False, False], [False] * 7]
    )
    original = layer(x, x, x, padding)[0]
    changed = x.detach().clone()
    changed[0, 1] = torch.nan
    changed[1] += 8.0
    torch.testing.assert_close(
        layer(changed, changed, changed, padding)[0][0], original[0], rtol=0, atol=0
    )
    changed[0, -1] -= 6.0
    different = layer(changed, changed, changed, padding)[0]
    prefix = original[0, :3]
    assert not torch.allclose(original[0, -1], different[0, -1])
    weight_gradient, dx = torch.autograd.grad(
        prefix.square().sum(), (layer.gate_weight, x)
    )
    assert weight_gradient.tril().any() and dx[0, 0].any()
    assert not dx[1].any() and not dx[padding].any()
    if causal:
        torch.testing.assert_close(different[0, :3], prefix, rtol=0, atol=0)
        short = x[0, :3]
        torch.testing.assert_close(
            layer(short, short, short, padding[0, :3])[0], prefix
        )
        assert not weight_gradient.triu(1).any() and not dx[0, 3:].any()
    else:
        assert not torch.allclose(different[0, :3], prefix)
        assert weight_gradient.triu(1).any() and dx[0, -1].any()


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("hidden_dim", 0),
        ("hidden_dim", -1),
        ("hidden_dim", True),
        ("hidden_dim", 2.0),
        ("norm_epsilon", 0),
        ("norm_epsilon", -0.1),
        ("norm_epsilon", float("nan")),
        ("norm_epsilon", float("inf")),
        ("norm_epsilon", True),
        ("norm_epsilon", 1e-50),
        ("gate_init_std", float("inf")),
        ("gate_init_std", -1.0),
        ("gate_init_std", float("nan")),
        ("gate_init_std", False),
        ("gate_init_std", "0"),
    ],
)
def test_invalid_settings_rejected_before_projection_initialization(field, invalid):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=field) as error:
        config(**{field: invalid}).build()
    assert (
        str(error.value)
        == {
            "hidden_dim": "hidden_dim must be a positive integer.",
            "gate_init_std": "gate_init_std must be nonnegative with representable initial variance.",
            "norm_epsilon": "norm_epsilon must be positive and finite with representable inverse deviation.",
        }[field]
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_default_initialization_singleton_and_strict_reload(dtype):
    torch.manual_seed(132)
    cfg = config(hidden_dim=None, target_dtype=dtype)
    layer = cfg.build()
    assert layer.gate_norm.normalized_shape == (3,) and layer.gate_norm.eps == 1e-5
    assert layer.gate_bias.eq(1).all()
    assert 5e-7 <= layer.gate_weight.float().std() <= 1.5e-6
    value = torch.tensor([[0.7, -0.9, 1.3]], dtype=dtype, requires_grad=True)
    output = layer(value, value, value)[0]
    assert output.shape == value.shape and output.dtype == value.dtype
    assert torch.isfinite(output).all()
    restored = cfg.build()
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(value, value, value)[0], output, atol=0, rtol=0)
    output.float().square().sum().backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in (value, *layer.parameters())
    )


def test_explicit_zero_false_and_replacement_leave_caller_templates_intact():
    from tests.support.attention import make_projection_model_config

    original = config(
        gate_init_std=0.2,
        causal_attention_mask_flag=True,
        output_model_config=make_projection_model_config(num_layers=2),
    )
    child = LinearLayerConfig(bias_flag=False)
    options = attention.GMLPMixerConfig(
        gate_init_std=0, causal_attention_mask_flag=False, output_model_config=child
    )
    layer = original.build(options)
    assert not layer.causal_attention_mask_flag and not layer.gate_weight.any()
    assert layer.output_model.bias_params is None
    assert original.causal_attention_mask_flag and original.gate_init_std == 0.2
    assert child.input_dim is None and child.output_dim is None
    assert len(original.build().output_model.layers) == 2


def test_real_adaptive_stack_and_plain_output_keep_hooks_and_gradients():
    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )

    template = projection_stack_config(
        default_adaptive_projection(hidden_dim=6, num_layers=1),
        num_layers=2,
        hidden_dim=9,
    )
    cfg = config(input_model_config=None, projection_model_config=template)
    layer = cfg.build()
    assert len(layer.input_model.layers) == 2
    assert (
        layer.input_model.cfg.output_dim == 10 and layer.output_model.cfg.input_dim == 5
    )
    seen = []

    def record(module, inputs, result):
        seen.append(module)

    x = torch.randn(2, 4, 3, requires_grad=True)
    with (
        layer.input_model.register_forward_hook(record),
        layer.output_model.register_forward_hook(record),
        layer.gate_norm.register_forward_hook(record),
    ):
        out, _, loss = layer(x, x, x)
    assert seen == [layer.input_model, layer.gate_norm, layer.output_model]
    (out.square().mean() + (0 if loss is None else loss)).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in layer.parameters()
    )


@pytest.mark.parametrize("role", ["input", "output"])
def test_causal_gating_rejects_projection_grouping_that_would_mix_future_rows(role):
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    field = role + "_model_config"
    cfg = config(
        causal_attention_mask_flag=True, **{field: grouped_projection_model_config()}
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError,
        match=rf"^GMLPMixerConfig\.{field} requires ungrouped token projections\.$",
    ):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["input", "output"])
def test_invalid_shared_default_fails_before_initializing_sibling_role(role):
    cfg = config(projection_model_config=object(), **{role + "_model_config": None})
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="projection_model_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_independent_expert_channel_models_dispatch_valid_rows_and_add_penalties_once():
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(10)
    template = make_mixture_of_experts_model_config(
        3, 3, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = template.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    layer = config(
        input_model_config=None,
        output_model_config=None,
        projection_model_config=template,
    ).build()
    assert layer.input_model is not layer.output_model
    x = torch.rand(2, 4, 3, requires_grad=True)
    mask = torch.tensor([[False, True, False, True], [True, True, False, False]])
    losses = []

    def observe(module, args, result):
        assert result.hidden.size(0) == 4
        losses.append(result.loss)

    with (
        layer.input_model.register_forward_hook(observe),
        layer.output_model.register_forward_hook(observe),
    ):
        out, _, loss = layer(x, x, x, mask)
    assert len(losses) == 2 and all(value.requires_grad for value in losses)
    expected = sum(losses)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    gradient = torch.autograd.grad(loss, x, retain_graph=True)[0]
    torch.testing.assert_close(gradient, torch.autograd.grad(expected, x)[0])
    assert not gradient[mask].any() and gradient[~mask].any()
    perturbed = x.detach().masked_fill(mask[..., None], torch.nan)
    changed, _, other_loss = layer(perturbed, perturbed, perturbed, mask)
    torch.testing.assert_close((out, loss), (changed, other_loss), rtol=0, atol=0)
    empty, _, zero = layer(x, x, x, torch.ones_like(mask))
    assert not empty.any() and zero.item() == 0
    assert not torch.autograd.grad(zero, x)[0].any()


@pytest.mark.parametrize(
    "dtype,field,invalid",
    [
        (torch.float16, "norm_epsilon", 1e-12),
        (torch.float16, "gate_init_std", 1e5),
        (torch.float16, "gate_init_std", 6e4),
        (torch.bfloat16, "gate_init_std", 1e38),
        (torch.float32, "gate_init_std", 1e38),
    ],
)
def test_unrepresentable_initial_variance_or_inverse_deviation_fails_before_allocation(
    dtype, field, invalid
):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=field):
        config(target_dtype=dtype, **{field: invalid}).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "epsilon",
    [(1 / torch.finfo(torch.float16).max) ** 2, torch.finfo(torch.float32).max],
)
def test_half_precision_accepts_representable_gate_limits_and_single_channel(epsilon):
    layer = config(
        target_dtype=torch.float16,
        hidden_dim=1,
        norm_epsilon=epsilon,
        gate_init_std=sqrt(torch.finfo(torch.float16).max),
    ).build()
    assert layer.gate_weight.isfinite().all()
    assert layer.gate_norm.eps == epsilon
    gate = torch.ones(2, 1, dtype=torch.float16)
    torch.testing.assert_close(layer.gate_norm(gate), torch.zeros_like(gate))


def test_half_precision_gate_normalization_respects_custom_epsilon():
    layer = config(target_dtype=torch.float16, norm_epsilon=0.25).build()
    gate = torch.tensor([[0.5, 0.75, 1, 1.25, 1.5]], dtype=torch.float16)
    # Mean 1 and population variance 1/8.
    expected = ((gate.float() - 1) / sqrt(0.125 + 0.25)).half()
    torch.testing.assert_close(layer.gate_norm(gate), expected)


def test_half_precision_constant_tokens_keep_finite_gradients_with_small_epsilon():
    layer = config(target_dtype=torch.float16, norm_epsilon=1e-9).build()
    x = torch.zeros(2, 7, 3, dtype=torch.float16, requires_grad=True)
    y = layer(x, x, x)[0]
    assert y.isfinite().all()
    y.sum().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in layer.parameters())


def test_reduced_precision_cast_after_construction_keeps_gate_norm_gradients_finite():
    layer = config(norm_epsilon=1e-12).build().half()
    x = torch.zeros(2, 7, 3, dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        layer.input_model.bias_params.zero_()
    out = layer(x, x, x)[0]
    assert not out.any()
    gradients = torch.autograd.grad(out.sum(), (x, *layer.parameters()))
    assert all(g.isfinite().all() for g in gradients)
