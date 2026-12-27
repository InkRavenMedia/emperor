"""Gated delta writes, predictive correction and differentiable memory."""

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig
from tests.unit.test_attention_retention import (
    affine,
    assert_public_recurrence,
    expected_output,
    packed_inputs,
    precision_layer,
    projected_inputs,
    recurrent_config,
)


@pytest.mark.parametrize(
    "logit,initial,inputs,history",
    [
        (100.0, 0.0, [2.0, 5.0], [2.0, 5.0]),
        (0.0, 4.0, [8.0], [5.0]),
        (-1000.0, 4.0, [8.0], [0.0]),
    ],
)
def test_gated_state_predicts_after_forgetting_then_writes_and_reads(
    logit, initial, inputs, history
):
    layer = attention.GatedDeltaNetConfig(
        embedding_dim=1,
        sequence_length=2,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        num_heads=1,
        target_dtype=torch.float64,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    ).build()
    with torch.no_grad():
        for model in (layer.query_model, layer.gate_model, layer.key_model):
            model.weight_params.zero_()
            model.bias_params.fill_(1)
        for model in (layer.value_model, layer.output_model):
            model.weight_params.fill_(1)
            model.bias_params.zero_()
        for model in (layer.decay_model, layer.write_model):
            model.weight_params.zero_()
            model.bias_params.fill_(logit)
    tokens = torch.tensor(inputs, dtype=torch.float64).view(1, -1, 1)
    state = torch.full((1, 1, 1, 1), initial, dtype=tokens.dtype)
    actual, final, loss = layer.forward_chunk(tokens, state=state)
    reads = tokens.new_tensor(history).reshape_as(tokens)
    expected = reads / (reads.square() + 1e-5).sqrt() * tokens.new_tensor(1.0).sigmoid()
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(
        final, torch.full_like(state, history[-1]), rtol=0, atol=0
    )
    assert loss is None


def test_half_control_logits_use_float_state_precision_before_nonlinearities():
    layer = precision_layer(attention.GatedDeltaNetConfig, "native", 0.25)
    with torch.no_grad():
        layer.key_model.bias_params.copy_(torch.tensor([1.0, 0.0]))
        layer.decay_model.bias_params.fill_(1.25)
        layer.write_model.bias_params.fill_(-0.75)
    x = torch.tensor([[[4.0, 0.0]]], dtype=torch.float16)
    prior = torch.tensor([[[[2.0, 0.0], [0.0, 0.0]]]], requires_grad=True)
    _, final, _ = layer.forward_chunk(x, state=prior)
    alpha, beta = torch.tensor([1.25, -0.75]).sigmoid()
    predicted = 2 * alpha
    expected = predicted + beta * (4 - predicted)
    torch.testing.assert_close(final[0, 0, 0, 0], expected, rtol=2e-7, atol=0)
    sensitivity = torch.autograd.grad(final[0, 0, 0, 0], prior)[0]
    torch.testing.assert_close(
        sensitivity[0, 0, 0, 0], alpha * (1 - beta), rtol=2e-7, atol=0
    )


def test_half_read_gate_rounds_only_after_scaling_the_normalized_read():
    layer = precision_layer(attention.GatedDeltaNetConfig, "native", 0.25)
    x = torch.zeros(1, 1, 2, dtype=torch.float16)
    prior = torch.diag(torch.tensor([1.0, 2.0])).reshape(1, 1, 2, 2)
    # Zero keys preserve the decayed state. Unit queries read its column sums.
    output, final, _ = layer.forward_chunk(x, state=prior)
    torch.testing.assert_close(final, prior * 0.5)
    read = torch.tensor([0.5, 1.0]) / 2**0.5
    normalized = read / (read.square().mean() + 0.25).sqrt()
    expected = normalized * torch.tensor(1.0).sigmoid()
    torch.testing.assert_close(output[0, 0], expected.half(), rtol=0, atol=0)


def _householder_history(layer, tokens, prior, padding, resets):
    query, key, value = projected_inputs(layer, tokens)
    key = key / key.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    alpha = affine(layer.decay_model, tokens).sigmoid().transpose(1, 2)
    beta = affine(layer.write_model, tokens).sigmoid().transpose(1, 2)
    identity = torch.eye(3, dtype=tokens.dtype)
    state = prior
    outputs = []
    for pos in range(tokens.shape[1]):
        state = state.masked_fill(resets[:, pos, None, None, None], 0)
        direction = key[:, :, pos, :, None]
        strength = beta[:, :, pos, None, None]
        # Generalized Householder transition, equation 10 in transposed orientation.
        transition = identity - strength * (direction @ direction.mT)
        retained = alpha[:, :, pos, None, None] * (transition @ state)
        written = strength * direction * value[:, :, pos, None, :]
        state = torch.where(
            padding[:, pos, None, None, None], state, retained + written
        )
        outputs.append((query[:, :, pos, :, None] * state).sum(-2) / 3**0.5)
    return expected_output(layer, tokens, torch.stack(outputs, dim=2), padding), state


@pytest.mark.parametrize("length", [63, 64, 65])
def test_gated_delta_matches_householder_matrices_and_final_state_gradients(length):
    torch.manual_seed(342)
    layer = recurrent_config(attention.GatedDeltaNetConfig).build()
    assert_public_recurrence(layer, packed_inputs(length), _householder_history)


@pytest.mark.parametrize("role", ["write", "decay"])
def test_control_models_reject_grouping_before_allocation_and_use_distinct_children(
    role,
):
    from tests.support.attention import make_projection_model_config
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    model_name = f"{role}_model_config"
    for template in (object(), grouped_projection_model_config()):
        cfg = recurrent_config(attention.GatedDeltaNetConfig, **{model_name: template})
        before = torch.random.get_rng_state()
        with pytest.raises((ValueError, TypeError), match=model_name):
            cfg.build()
        assert torch.equal(before, torch.random.get_rng_state())
    stack = make_projection_model_config(2, 5)
    layer = recurrent_config(
        attention.GatedDeltaNetConfig,
        write_model_config=stack,
        decay_model_config=stack,
    ).build()
    assert layer.write_model is not layer.decay_model
    assert len(layer.write_model.layers) == len(layer.decay_model.layers) == 2
    for model in (layer.decay_model, layer.write_model):
        assert (model.cfg.input_dim, model.cfg.output_dim) == (7, 2)
    x, prior, padding, reset = packed_inputs(12)
    out, final, _ = layer.forward_chunk(
        x, state=prior, k_padding_mask=padding, reset_mask=reset
    )
    (out.square().mean() + final.square().mean()).backward()
    for model in (layer.write_model, layer.decay_model):
        assert all(
            parameter.grad is not None and parameter.grad.isfinite().all()
            for parameter in model.parameters()
        )


def test_overwrite_orthogonal_decay_and_zero_strength_before_normalization():
    from emperor.attention._variants.gated_delta.layer import DeltaWrites

    keys = torch.tensor(
        [[[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]]],
        dtype=torch.float64,
    )
    values = keys.new_tensor([2.0, 5.0, 8.0, 19.0, 7.0]).reshape(1, 1, 5, 1)
    rates = keys.new_tensor([1.0, 1.0, 1.0, 0.5, 1.0]).reshape(1, 1, 5)
    strengths = keys.new_tensor([1.0, 1.0, 1.0, 0.0, 1.0]).reshape(1, 1, 5)
    updates = DeltaWrites(keys, values, rates.log(), strengths)
    result, memory = updates.scan(keys, keys.new_zeros(1, 1, 2, 1), 3, None, None)
    torch.testing.assert_close(
        result.flatten(), keys.new_tensor([2.0, 5.0, 8.0, 2.5, 7.0]), atol=0, rtol=0
    )
    torch.testing.assert_close(
        memory.flatten(), keys.new_tensor([2.5, 7.0]), atol=0, rtol=0
    )


def test_raw_delta_vjps_include_write_and_forget_strengths():
    from emperor.attention._variants.gated_delta.layer import DeltaWrites

    torch.manual_seed(278)
    shape = (2, 2, 65)
    query = torch.randn(*shape, 3, dtype=torch.float64, requires_grad=True)
    key = torch.nn.functional.normalize(
        torch.randn_like(query), dim=-1
    ).requires_grad_()
    value = torch.randn(*shape, 4, dtype=query.dtype, requires_grad=True)
    alpha = torch.rand(shape, dtype=query.dtype, requires_grad=True)
    beta = torch.rand_like(alpha, requires_grad=True)
    prior = torch.randn(2, 2, 3, 4, dtype=query.dtype, requires_grad=True)
    updates = DeltaWrites(key, value, alpha.log(), beta)
    reads, last = updates.scan(query, prior, 64, None, None)
    memory = prior
    expected = []
    for pos in range(65):
        direction = key[:, :, pos]
        memory = memory * alpha[:, :, pos, None, None]
        prediction = (memory * direction.unsqueeze(-1)).sum(-2)
        error = value[:, :, pos] - prediction
        memory = memory + beta[:, :, pos, None, None] * direction.unsqueeze(
            -1
        ) * error.unsqueeze(-2)
        expected.append((query[:, :, pos, :, None] * memory).sum(-2))
    outputs = torch.stack(expected, dim=2)
    torch.testing.assert_close((reads, last), (outputs, memory), atol=1e-12, rtol=1e-12)
    leaves = (query, key, value, alpha, beta, prior)
    directions = (torch.randn_like(outputs), torch.randn_like(memory))
    actual_vjp = torch.autograd.grad((reads, last), leaves, directions)
    expected_vjp = torch.autograd.grad((outputs, memory), leaves, directions)
    torch.testing.assert_close(actual_vjp, expected_vjp, atol=1e-10, rtol=1e-10)
    assert all(gradient.abs().max() > 0 for gradient in actual_vjp)


@pytest.mark.parametrize("mode", ["native", "converted", "autocast"])
@pytest.mark.parametrize("component", [2**-13, 2**-6, 2**-4])
def test_half_near_zero_and_unit_keys_under_exact_query_cancellation(mode, component):
    from tests.unit.test_attention_retention import precision_layer

    layer = precision_layer(attention.GatedDeltaNetConfig, mode, 1e-12)
    with torch.no_grad():
        layer.key_model.bias_params.copy_(torch.tensor([component, -component]))
    x = torch.ones(
        1, 1, 2, dtype=layer.key_model.weight_params.dtype, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.float16, enabled=mode == "autocast"):
        result, final, _ = layer.forward_chunk(x)
    assert not result.any()
    result[0, 0, 0].backward()
    assert x.grad.isfinite().all() and all(
        p.grad.isfinite().all() for p in layer.parameters()
    )
    # q and k are orthogonal. Their dot product vanishes, but the
    # directional derivative in the (1,1) direction remains nonzero.
    divisor = max(2**-5, component * 2**0.5)
    keys = torch.tensor([component, -component]) / divisor
    expected = 0.5 * keys.view(1, 1, 2, 1).expand_as(final)
    torch.testing.assert_close(final, expected, rtol=2e-6, atol=0)
    slope = 0.5 * torch.tensor(1.0).sigmoid() / (divisor * (2 * 2**-14) ** 0.5)
    grad = layer.key_model.bias_params.grad.float()
    torch.testing.assert_close(grad, slope.expand_as(grad), rtol=0.002, atol=0)


@pytest.mark.parametrize("width,heads,length", [(2, 1, 1), (12, 3, 7), (17, 1, 5)])
def test_large_finite_key_rescaling_preserves_state_and_gradients(width, heads, length):
    from tests.unit.test_attention_retention import identity_memory

    torch.manual_seed(7019)
    layer = identity_memory(attention.GatedDeltaNetConfig, width, heads)
    reference = identity_memory(attention.GatedDeltaNetConfig, width, heads).double()
    scale = 1e20
    with torch.no_grad():
        layer.key_model.weight_params.mul_(scale)
    x = (torch.rand(2, length, width) + 0.5).requires_grad_()
    prior = torch.zeros(2, heads, width // heads, width // heads, requires_grad=True)
    if length == 1:
        with torch.no_grad():
            x[0, 0] = torch.tensor([1.0, 2.0])
    padding = torch.zeros(2, length, dtype=torch.bool)
    reset = torch.zeros_like(padding)
    if length > 1:
        padding[0, 1] = True
        reset[1, 3] = True
    kwargs = dict(k_padding_mask=padding, reset_mask=reset)
    result, final, _ = layer.forward_chunk(x, state=prior, **kwargs)
    expected, memory, _ = reference.forward_chunk(
        x.double(), state=prior.double(), **kwargs
    )
    torch.testing.assert_close(
        (result, final), (expected.float(), memory.float()), atol=3e-6, rtol=3e-6
    )
    directions = (torch.randn_like(result), torch.randn_like(final))
    actual_vjp = torch.autograd.grad(
        (result, final), (x, prior, *layer.parameters()), directions
    )
    reference_vjp = torch.autograd.grad(
        (expected, memory),
        (x, prior, *reference.parameters()),
        tuple(d.double() for d in directions),
    )
    # Scale invariance gives the inverse scale for dL/dW_key.
    for tensor, actual, target in zip(
        (x, prior, *layer.parameters()), actual_vjp, reference_vjp, strict=True
    ):
        assert actual.isfinite().all()
        if tensor is layer.key_model.weight_params:
            assert actual.abs().max() > 0
            actual = actual * scale
        torch.testing.assert_close(actual, target.float(), atol=2e-5, rtol=2e-5)
