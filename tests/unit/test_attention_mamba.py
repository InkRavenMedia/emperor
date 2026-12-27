"""Mamba-1 selective recurrence, causal convolution and explicit cache behavior."""

import math
from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig


def test_unit_selective_scan_uses_delta_injection_and_returns_both_caches():
    layer = attention.MambaMixerConfig(
        embedding_dim=1,
        sequence_length=2,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        hidden_dim=1,
        state_dim=1,
        kernel_size=1,
        target_dtype=torch.float64,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    ).build()
    # Make u=SiLU(1), then B=1/u, C=1, D=0, A=-1, delta=1.
    inverse_silu_one = 1 + math.exp(-1)
    with torch.no_grad():
        layer.input_model.weight_params.fill_(1)
        layer.input_model.bias_params.zero_()
        layer.convolution.weight.fill_(1)
        layer.convolution.bias.zero_()
        layer.selection_model.weight_params.zero_()
        layer.selection_model.bias_params.copy_(
            torch.tensor([0.0, inverse_silu_one, 1.0], dtype=torch.float64)
        )
        layer.step_model.weight_params.zero_()
        layer.step_model.bias_params.zero_()
        layer.time_bias.fill_(math.log(math.expm1(1.0)))
        layer.transition_log.zero_()
        layer.skip.zero_()
        layer.output_model.weight_params.fill_(inverse_silu_one)
        layer.output_model.bias_params.zero_()
    tokens = torch.ones(1, 2, 1, dtype=torch.float64)
    expected = tokens.new_tensor([1.0, 1 + math.exp(-1)]).reshape_as(tokens)
    output, (history, memory), loss = layer.forward_chunk(tokens)
    assert history.shape == (1, 1, 0) and loss is None
    torch.testing.assert_close(output, expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(memory, expected[:, -1:], rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(
        layer(tokens, tokens, tokens), (expected, None, None), rtol=1e-13, atol=1e-13
    )
    packed, last, _ = layer.forward_chunk(
        tokens,
        k_padding_mask=torch.tensor([[True, False]]),
        reset_mask=torch.tensor([[False, True]]),
    )
    torch.testing.assert_close(packed, tokens.new_tensor([[[0.0], [1.0]]]))
    torch.testing.assert_close(last.scan, torch.ones_like(memory))


def _config(**options):
    cfg = attention.MambaMixerConfig(
        embedding_dim=5,
        sequence_length=257,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        hidden_dim=7,
        state_dim=4,
        kernel_size=3,
        time_rank=2,
        target_dtype=torch.float64,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    )
    return replace(cfg, **options)


def _inputs(length, kernel=3, dtype=torch.float64):
    x = torch.randn(2, 5, length, dtype=dtype).transpose(1, 2).requires_grad_()
    history = (
        torch.randn(2, kernel - 1, 7, dtype=dtype).transpose(1, 2).requires_grad_()
    )
    memory = torch.randn(2, 4, 7, dtype=dtype).transpose(1, 2).requires_grad_()
    padding = torch.zeros(2, length, dtype=torch.bool)
    padding[0, [0, 3, -2]] = True
    padding[1, [1, 5, -1]] = True
    reset = torch.zeros_like(padding)
    reset[0, length // 2] = True
    reset[1, [5, length - 3]] = True
    return x, (history, memory), padding, reset


def _affine(module, x):
    return x @ module.weight_params + module.bias_params


def _reference(layer, x, initial, padding=None, resets=None):
    history, memory = initial
    weights = layer.convolution.weight
    channels, gate = _affine(layer.input_model, x).chunk(2, dim=-1)
    rates = -layer.transition_log.exp()
    outputs = []
    for pos in range(x.size(1)):
        if resets is not None:
            clear = resets[:, pos, None, None]
            history = history.masked_fill(clear, 0)
            memory = memory.masked_fill(clear, 0)
        taps = torch.cat((history, channels[:, pos, :, None]), dim=-1)
        current = layer.convolution.bias + sum(
            taps[:, :, tap] * weights[:, tap] for tap in range(weights.size(1))
        )
        signal = current * current.sigmoid()
        generated = _affine(layer.selection_model, signal)
        drive = generated[:, 2:6]
        readout = generated[:, 6:]
        activation = _affine(layer.step_model, generated[:, :2]) + layer.time_bias
        delta = torch.logaddexp(activation, torch.zeros_like(activation))
        retained = torch.exp(torch.einsum("bh,hn->bhn", delta, rates)) * memory
        update = torch.einsum("bh,bn->bhn", delta * signal, drive)
        if padding is None:
            history = taps[..., 1:]
            memory = retained + update
        else:
            skip = padding[:, pos, None, None]
            history = torch.where(skip, history, taps[..., 1:])
            memory = torch.where(skip, memory, retained + update)
        read = torch.einsum("bhn,bn->bh", memory, readout) + layer.skip * signal
        modulation = gate[:, pos] * gate[:, pos].sigmoid()
        result = _affine(layer.output_model, read * modulation)
        if padding is not None:
            result = result.masked_fill(padding[:, pos, None], 0)
        outputs.append(result)
    return torch.stack(outputs, dim=1), history, memory


def _compare_with_gradients(
    layer, inputs, actual, expected, *, tolerance=1e-12, grad_tolerance=1e-10
):
    tokens, (history, memory), _, _ = inputs
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    directions = tuple(torch.randn_like(out) for out in expected)
    leaves = (tokens, history, memory, *layer.parameters())
    vjp = torch.autograd.grad(actual, leaves, directions)
    reference = torch.autograd.grad(expected, leaves, directions)
    torch.testing.assert_close(vjp, reference, atol=grad_tolerance, rtol=grad_tolerance)
    assert all(gradient.isfinite().all() for gradient in vjp)
    assert all(not gradient.numel() or gradient.abs().max() > 0 for gradient in vjp)
    if inputs[2] is not None:
        assert not vjp[0][inputs[2]].any()


@pytest.mark.parametrize(
    "length,kernel,packed",
    [(7, 1, False), (9, 12, True), (11, 3, True), (257, 3, False), (257, 4, True)],
)
def test_literal_convolution_and_selective_recurrence_gradients(length, kernel, packed):
    torch.manual_seed(24)
    layer = _config(kernel_size=kernel).build()
    x, initial, padding, reset = _inputs(length, kernel)
    if not packed:
        padding = reset = None
    original = tuple(t.detach().clone() for t in initial)
    output, state, loss = layer.forward_chunk(
        x, state=initial, k_padding_mask=padding, reset_mask=reset
    )
    torch.testing.assert_close(initial, original, atol=0, rtol=0)
    assert loss is None and state.convolution.shape == initial[0].shape
    assert state.scan.shape == initial[1].shape and output.shape == x.shape
    inputs = (x, initial, padding, reset)
    _compare_with_gradients(layer, inputs, (output, *state), _reference(layer, *inputs))


def test_raw_selective_scan_matches_weighted_input_history():
    from emperor.attention._variants.mamba.scan import SelectiveScan

    torch.manual_seed(7093)
    signal = torch.randn(2, 11, 7, dtype=torch.float64, requires_grad=True)
    steps = torch.rand_like(signal, requires_grad=True)
    rates = (-torch.rand(7, 4, dtype=signal.dtype)).requires_grad_()
    drive = torch.randn(2, 11, 4, dtype=signal.dtype, requires_grad=True)
    readout = torch.randn_like(drive, requires_grad=True)
    prior = torch.randn(2, 7, 4, dtype=signal.dtype, requires_grad=True)
    scan = SelectiveScan(signal, steps, rates, drive, readout)
    reads, final = scan.read(prior, None, 4)
    times = steps.cumsum(dim=1)
    elapsed = times[:, :, None, :] - times[:, None, :, :]
    visible = torch.ones(11, 11, dtype=torch.bool).tril()[None, :, :, None, None]
    survival = (elapsed.unsqueeze(-1) * rates).exp().masked_fill(~visible, 0)
    initial = (times.unsqueeze(-1) * rates).exp() * prior[:, None]
    history = torch.einsum("bijhn,bjh,bjh,bjn->bihn", survival, steps, signal, drive)
    expected_final = (history + initial)[:, -1]
    expected_read = torch.einsum("bihn,bin->bih", initial + history, readout)
    torch.testing.assert_close(
        (reads, final), (expected_read, expected_final), atol=1e-12, rtol=1e-12
    )
    leaves = (signal, steps, rates, drive, readout, prior)
    directions = (torch.randn_like(reads), torch.randn_like(final))
    gradients = torch.autograd.grad((reads, final), leaves, directions)
    expected = torch.autograd.grad((expected_read, expected_final), leaves, directions)
    torch.testing.assert_close(gradients, expected, atol=1e-10, rtol=1e-10)
    assert all(gradient.abs().max() > 0 for gradient in gradients)


@pytest.mark.parametrize("block", [7, 32, 999])
def test_saved_states_are_limited_to_chunk_boundaries(block):
    x, initial, padding, resets = _inputs(257)
    model = _config(chunk_size=block).build()
    states = set()
    sizes = []

    def observe(tensor):
        if tensor.shape == (2, 7, 4):
            states.add(tensor.untyped_storage().data_ptr())
        if tensor.ndim == 4 and tensor.shape[-2:] == (7, 4):
            sizes.append(tensor.shape[1])
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(observe, lambda t: t):
        output, state, _ = model.forward_chunk(
            x, state=initial, k_padding_mask=padding, reset_mask=resets
        )
    (output.sum() + state.scan.sum() + state.convolution.sum()).backward()
    ceiling = min(block, 32)
    assert model.chunk_size == ceiling
    assert len(states) <= math.ceil(257 / ceiling) + 1
    assert max(sizes, default=0) <= ceiling
    assert (
        state.scan.untyped_storage().nbytes()
        == state.scan.numel() * state.scan.element_size()
    )
    assert (
        state.convolution.untyped_storage().nbytes()
        == state.convolution.numel() * state.convolution.element_size()
    )


@pytest.mark.parametrize(
    "chunks, mode",
    [
        ((256, 1), "simple"),
        ((1,) * 257, "packed"),
        ((1, 3, 5, 23, 1, 32, 127, 65), "packed"),
        ((5, 2, 1, 3), "resets"),
        ((1, 5, 3, 2), "padding"),
    ],
)
def test_prefill_and_step_keep_gradients_across_public_calls(chunks, mode):
    torch.manual_seed(553)
    layer = _config().build()
    x, initial, padding, resets = _inputs(sum(chunks))
    if mode in ("simple", "resets"):
        padding = None
    if mode in ("simple", "padding"):
        resets = None
    full, last, _ = layer.forward_chunk(
        x, state=initial, k_padding_mask=padding, reset_mask=resets
    )
    outputs = []
    state = initial
    position = 0
    for size in chunks:
        block = slice(position, position + size)
        result, state, loss = layer.forward_chunk(
            x[:, block],
            state=state,
            k_padding_mask=None if padding is None else padding[:, block],
            reset_mask=None if resets is None else resets[:, block],
        )
        position += size
        assert loss is None
        outputs.append(result)
    inputs = (x, initial, padding, resets)
    _compare_with_gradients(
        layer, inputs, (torch.cat(outputs, dim=1), *state), (full, *last)
    )
    # A cached stream must not change the default empty-state path.
    empty = layer.forward_chunk(x, k_padding_mask=padding)[0]
    torch.testing.assert_close(
        layer(x, x, x, k_padding_mask=padding), (empty, None, None), atol=0, rtol=0
    )


@pytest.mark.parametrize("as_unbatched", [False, True])
def test_noncontiguous_layout_and_hard_additive_padding(as_unbatched):
    torch.manual_seed(13)
    layer = _config(batch_first_flag=False).build()
    x, initial, padding, resets = _inputs(11)
    masked = x.masked_fill(padding.unsqueeze(-1), torch.nan)
    expected, *last = _reference(layer, x, initial, padding, resets)
    hard = torch.zeros_like(padding, dtype=x.dtype).masked_fill(padding, -torch.inf)
    if as_unbatched:
        tokens = masked[0]
        state = tuple(entry[:1] for entry in initial)
        hard = hard[0]
        resets = resets[0]
        expected = expected[0]
        last = [entry[:1] for entry in last]
    else:
        tokens = masked.transpose(0, 1)
        state = initial
        expected = expected.transpose(0, 1)
    result, final, _ = layer.forward_chunk(
        tokens, state=state, k_padding_mask=hard, reset_mask=resets
    )
    assert result.isfinite().all() and result.shape == tokens.shape
    torch.testing.assert_close(
        (result, *final), (expected, *last), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("length", [1, 13])
def test_padding_preserves_both_states_unless_reset(length):
    torch.manual_seed(729)
    layer = _config().build()
    x, initial, _, _ = _inputs(13)
    x = x[:, :length]
    padding = torch.ones(2, length, dtype=torch.bool)
    resets = torch.zeros_like(padding)
    resets[0, -1] = True
    result, final, _ = layer.forward_chunk(
        x, state=initial, k_padding_mask=padding, reset_mask=resets
    )
    assert not result.any()
    for before, after in zip(initial, final, strict=True):
        assert not after[0].any()
        torch.testing.assert_close(after[1], before[1], rtol=0, atol=0)
    inputs, *states = torch.autograd.grad(
        result.sum() + sum(t.sum() for t in final), (x, *initial)
    )
    assert not inputs.any()
    for grad in states:
        assert not grad[0].any() and torch.all(grad[1] == 1)


def test_single_step_convolution_does_not_save_token_reordering_tables():
    layer = _config().build()
    x, initial, _, _ = _inputs(8)
    signal = x.new_ones((2, 1, 7), requires_grad=True)
    history = initial[0]
    padding = torch.tensor([[False], [True]])
    indices = []

    def save(tensor):
        if tensor.dtype == torch.long:
            indices.append(tensor.shape)
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        filtered, tail = layer.convolution(signal, history, padding, None)
    torch.testing.assert_close(tail[0, :, -1], signal[0, 0])
    torch.testing.assert_close(tail[1], history[1])
    (filtered.sum() + tail.sum()).backward()
    assert not indices


@pytest.mark.parametrize("training_mode", [False, True])
def test_future_sample_padding_and_packed_boundary_isolation(training_mode):
    torch.manual_seed(8000)
    layer = _config().build().train(training_mode)
    x, initial, padding, resets = _inputs(19)
    changes = x.detach().clone()
    changes[0, 14:] -= 7
    changes[0, :9] += 13
    changes[1] -= 41
    changes[padding] = torch.nan
    rng = torch.random.get_rng_state()
    original = layer.forward_chunk(
        x, state=initial, k_padding_mask=padding, reset_mask=resets
    )[0]
    torch.random.set_rng_state(rng)
    changed = layer.forward_chunk(
        changes, state=initial, k_padding_mask=padding, reset_mask=resets
    )[0]
    assert changed.isfinite().all() and not changed[padding].any()
    torch.testing.assert_close(changed[0, 9:14], original[0, 9:14], rtol=0, atol=0)
    assert not torch.equal(changed[0, 14], original[0, 14])
    grad = torch.autograd.grad(original[0, 13].square().sum(), x)[0]
    assert not grad[1].any() and not grad[0, :9].any() and not grad[0, 14:].any()
    assert grad[0, 9].any() and grad[0, 13].any()
    with torch.no_grad():
        isolated = x[0, 9:14]
        independent = layer(isolated, isolated, isolated)[0]
    torch.testing.assert_close(independent, original[0, 9:14], atol=1e-12, rtol=1e-12)


def test_extreme_rate_and_step_logits_keep_padding_an_identity():
    torch.manual_seed(9)
    layer = _config(target_dtype=torch.float32).build()
    with torch.no_grad():
        layer.transition_log[0].fill_(1000.0)
        layer.transition_log[2].fill_(-1000.0)
        layer.time_bias[:2].fill_(-1000.0)
        layer.time_bias[2:].fill_(1000.0)
    x, initial, padding, _ = _inputs(9, dtype=torch.float32)
    result, final, _ = layer.forward_chunk(x, state=initial, k_padding_mask=padding)
    assert result.isfinite().all() and all(t.isfinite().all() for t in final)
    torch.testing.assert_close(final.scan[:, :2], initial[1][:, :2], rtol=0, atol=0)
    gradients = torch.autograd.grad(
        result.sum() + sum(t.sum() for t in final), (x, *initial, *layer.parameters())
    )
    assert all(t.isfinite().all() for t in gradients)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("hidden_dim", 0),
        ("state_dim", -1),
        ("kernel_size", True),
        ("time_rank", 1.5),
        ("chunk_size", "8"),
        ("embedding_dim", True),
        ("embedding_dim", None),
        ("causal_attention_mask_flag", False),
        ("causal_attention_mask_flag", None),
        ("selection_model_config", object()),
        ("step_model_config", False),
        ("input_model_config", 2),
        ("output_model_config", object()),
        ("projection_model_config", None),
    ],
)
def test_configuration_rejected_before_initialization(field, invalid):
    cfg = _config(**{field: invalid})
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field) as error:
        cfg.build()
    if field == "causal_attention_mask_flag":
        assert str(error.value) == "Mamba requires causal_attention_mask_flag=True."
    elif not field.endswith("_model_config"):
        assert str(error.value) == f"{field} must be a positive integer."
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["input", "selection", "step", "output"])
def test_nested_grouping_rejected_in_each_role_before_initialization(role):
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    field = f"{role}_model_config"
    cfg = _config(**{field: grouped_projection_model_config()})
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=field):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_invalid_streams_fail_before_projections_and_do_not_affect_later_calls():
    layer = _config().build()
    x, (history, memory), padding, resets = _inputs(8)
    expected = layer.forward_chunk(x)
    calls = []
    with layer.input_model.register_forward_pre_hook(
        lambda module, args: calls.append(args)
    ):
        for invalid, reason in (
            (object(), "Mamba"),
            ((history,), "Mamba"),
            ((history, memory, memory), "Mamba"),
            ([history, memory], "Mamba"),
            ((None, memory), "convolution"),
            ((history.float(), memory), "convolution"),
            ((history, memory[:1]), "scan"),
            ((history.to("meta"), memory), "convolution"),
            ((memory, history), "convolution"),
            ((history, memory.float()), "scan"),
            ((history[..., :1], memory), "convolution"),
            ((history, memory.to("meta")), "scan"),
            ((history, 1), "scan"),
        ):
            with pytest.raises(ValueError, match=f"^{reason} state") as error:
                layer.forward_chunk(x, state=invalid)
            if reason == "Mamba":
                assert (
                    str(error.value)
                    == "Mamba state must be a tuple of (convolution, scan) tensors."
                )
        for mask in (object(), resets.float(), resets.T, resets.to("meta")):
            with pytest.raises(ValueError, match="reset_mask"):
                layer.forward_chunk(x, reset_mask=mask)
        with pytest.raises(ValueError, match="same tensor"):
            layer(x, x, x.clone())
        with pytest.raises(ValueError, match="static"):
            layer(x, x, x, static_k=x)
        for mask in (padding.float() - 0.1, padding.long(), padding.T):
            with pytest.raises((TypeError, ValueError), match="key_padding_mask"):
                layer.validate_attention_masks(x, x, mask, None)
            with pytest.raises((TypeError, ValueError), match="key_padding_mask"):
                layer.forward_chunk(x, k_padding_mask=mask)
        pair = torch.ones(8, 8, dtype=torch.bool)
        with pytest.raises(ValueError, match="pair"):
            layer.validate_attention_masks(x, x, None, pair)
        with pytest.raises(ValueError, match="pair"):
            layer(x, x, x, attention_mask=pair)
        with pytest.raises(ValueError, match="sequence_length"):
            layer.forward_chunk(torch.ones(2, 258, 5))
    assert not calls
    torch.testing.assert_close(layer.forward_chunk(x), expected, atol=0, rtol=0)


def test_defaults_preserve_geometry_intrinsic_initialization_and_checkpoint():
    torch.manual_seed(261)
    cfg = attention.MambaMixerConfig(
        embedding_dim=17,
        sequence_length=10,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        projection_model_config=LinearLayerConfig(bias_flag=False),
    )
    shapes = {
        "input": (17, 68),
        "selection": (34, 34),
        "step": (2, 34),
        "output": (34, 17),
    }
    assert cfg.projection_shapes() == shapes
    layer = cfg.build()
    assert (
        layer.hidden_dim,
        layer.state_dim,
        layer.kernel_size,
        layer.time_rank,
        layer.chunk_size,
    ) == (34, 16, 4, 2, 32)
    assert layer.convolution.weight.shape == (34, 4)
    assert layer.convolution.bias.shape == (34,)
    for parameter in (layer.convolution.weight, layer.convolution.bias):
        assert parameter.min() < 0 < parameter.max()
        assert 0.125 < parameter.abs().max() <= 0.5
    for role, dimensions in shapes.items():
        child = getattr(layer, f"{role}_model")
        assert child.weight_params.shape == dimensions and child.bias_params is None
    rates = torch.arange(1, 17, dtype=torch.float32).repeat(34, 1)
    torch.testing.assert_close(layer.transition_log.exp(), rates)
    assert torch.all(layer.skip == 1)
    baseline = torch.logaddexp(layer.time_bias, torch.zeros_like(layer.time_bias))
    assert 0.001 <= baseline.min() < baseline.max() <= 0.1
    x = torch.randn(2, 10, 17)
    before = layer.forward_chunk(x)
    assert before[1].convolution.shape == (2, 34, 3)
    assert before[1].scan.shape == (2, 34, 16)
    restored = cfg.build()
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored.forward_chunk(x), before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixed_precision_preserves_input_layout_and_float_caches(dtype):
    torch.manual_seed(732)
    cfg = _config(target_dtype=torch.float32)
    reference, layer = cfg.build(), cfg.build()
    layer.load_state_dict(reference.state_dict(), strict=True)
    layer.to(dtype)
    data, initial, padding, reset = _inputs(17, dtype=torch.float32)
    x = data.detach().to(dtype).requires_grad_()
    expected, expected_state, _ = reference.forward_chunk(
        x.float(), state=initial, k_padding_mask=padding, reset_mask=reset
    )
    inputs = {}

    def observe(module, args):
        inputs[module] = args[0].detach()

    with (
        layer.selection_model.register_forward_pre_hook(observe),
        layer.step_model.register_forward_pre_hook(observe),
        torch.autocast(
            device_type="cpu", dtype=torch.bfloat16, enabled=dtype == torch.float32
        ),
    ):
        result, final, _ = layer.forward_chunk(
            x, state=initial, k_padding_mask=padding, reset_mask=reset
        )
    assert inputs[layer.step_model].dtype == dtype
    assert not inputs[layer.selection_model][padding.flatten()].any()
    assert result.dtype == dtype and result.device == x.device
    assert all(t.dtype == torch.float32 and t.device == x.device for t in final)
    tolerance = 0.02 if dtype == torch.float16 else 0.05
    torch.testing.assert_close(
        (result.float(), final),
        (expected, expected_state),
        atol=tolerance,
        rtol=tolerance,
    )
    gradients = torch.autograd.grad(
        result.float().square().sum() + sum(t.square().sum() for t in final),
        (x, *initial, *layer.parameters()),
    )
    assert all(t.isfinite().all() for t in gradients)


def test_default_rank_on_exact_multiple_and_double_precision_dynamics():
    layer = _config(embedding_dim=16, time_rank=None).build()
    assert layer.time_rank == 1
    rates = torch.arange(1, 5, dtype=torch.float64)
    torch.testing.assert_close(
        layer.transition_log.exp(), rates.repeat(7, 1), rtol=2e-15, atol=0
    )


def test_implicit_dynamics_precision_is_consistent_under_a_double_default():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        layer = _config(target_dtype=None).build()
    finally:
        torch.set_default_dtype(previous)
    assert (
        layer.time_bias.dtype
        == layer.transition_log.dtype
        == layer.skip.dtype
        == torch.float32
    )


def test_half_precision_saturated_rate_and_skip_have_float_intermediates():
    layer = _config(
        embedding_dim=1,
        hidden_dim=1,
        state_dim=1,
        time_rank=1,
        target_dtype=torch.float16,
    ).build()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        layer.input_model.bias_params.fill_(1)
        layer.convolution.bias.fill_(1)
        layer.time_bias.fill_(-87)
        layer.transition_log.fill_(1000)
        layer.skip.fill_(1)
        layer.output_model.weight_params.fill_(1)
    x = torch.zeros(1, 3, 1, dtype=torch.float16)
    initial = (torch.zeros(1, 1, 2), torch.ones(1, 1, 1))
    out, final, _ = layer.forward_chunk(x, state=initial)
    # No injection or readout. The skip term and gate are both SiLU(1).
    torch.testing.assert_close(
        out, torch.full_like(x, (1 + math.exp(-1)) ** -2), rtol=0, atol=0
    )
    # A tiny positive step keeps the saturated transition observable.
    rate = torch.finfo(torch.float32).max / math.e
    retained = math.exp(-3 * rate * math.log1p(math.exp(-87)))
    torch.testing.assert_close(
        final.scan, torch.full_like(final.scan, retained), rtol=3e-5, atol=0
    )


@pytest.mark.parametrize("reset_existing", [False, True])
def test_new_and_reset_streams_start_with_zero_float_caches(reset_existing):
    layer = _config(target_dtype=torch.float16, chunk_size=5).build()
    x = torch.randn(2, 11, 5, dtype=torch.float16, requires_grad=True)
    initial = resets = None
    if reset_existing:
        initial = (torch.ones(2, 7, 2), torch.ones(2, 7, 4))
        resets = torch.zeros(2, 11, dtype=torch.bool)
        resets[:, 0] = True
    observed = []
    saved = []

    def observe(module, args):
        signal, history = args[:2]
        observed.append((signal.dtype, history.dtype))
        assert not history.any()

    def save(tensor):
        # State [batch, hidden, state] and drive/readout [batch, tile, state].
        if tensor.shape in ((2, 7, 4), (2, 5, 4)):
            saved.append(tensor.detach())
        return tensor.detach()

    with (
        layer.convolution.register_forward_pre_hook(observe),
        torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor),
    ):
        output, final, _ = layer.forward_chunk(x, state=initial, reset_mask=resets)
    assert observed == [(torch.float32, torch.float32)]
    assert {tensor.shape for tensor in saved} == {(2, 7, 4), (2, 5, 4)}
    assert all(tensor.dtype == torch.float32 for tensor in saved)
    first_memory = next(tensor for tensor in saved if tensor.shape == (2, 7, 4))
    assert not first_memory.any()
    (output.float().sum() + final.scan.sum()).backward()
    assert x.grad.isfinite().all()


@pytest.mark.parametrize("chunk_size", [1, 7, 32, 99])
def test_float32_packed_and_partial_block_gradients(chunk_size):
    torch.manual_seed(62)
    layer = _config(target_dtype=torch.float32, chunk_size=chunk_size).build()
    inputs = _inputs(65, dtype=torch.float32)
    x, initial, padding, reset = inputs
    output, final, _ = layer.forward_chunk(
        x, state=initial, k_padding_mask=padding, reset_mask=reset
    )
    _compare_with_gradients(
        layer,
        inputs,
        (output, *final),
        _reference(layer, *inputs),
        tolerance=3e-5,
        grad_tolerance=2e-4,
    )


def test_shape_inspection_does_not_depend_on_storage():
    layer = _config().build().to("meta")
    x = torch.empty(2, 9, 5, dtype=torch.float64, device="meta")
    mask = torch.zeros(2, 9, dtype=torch.bool, device="meta")
    result, final, loss = layer.forward_chunk(x, k_padding_mask=mask, reset_mask=mask)
    assert result.is_meta and result.shape == x.shape and loss is None
    assert final.convolution.is_meta and final.convolution.shape == (2, 7, 2)
    assert final.scan.is_meta and final.scan.shape == (2, 7, 4)
    assert layer(x, x, x)[0].shape == x.shape


@pytest.mark.parametrize("recurrent_output", [False, True])
def test_configured_projections_are_independent_and_execute_exactly_once(
    recurrent_output,
):
    from copy import deepcopy

    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )
    from tests.support.attention import (
        make_projection_model_config,
        make_recurrent_projection_model_config,
    )

    torch.manual_seed(1439)
    adaptive = default_adaptive_projection(hidden_dim=5, num_layers=1)
    cfg = _config(
        hidden_dim=5,
        projection_model_config=None,
        input_model_config=adaptive,
        selection_model_config=make_projection_model_config(2, 8),
        step_model_config=projection_stack_config(adaptive, num_layers=2, hidden_dim=9),
        output_model_config=(
            make_recurrent_projection_model_config()
            if recurrent_output
            else LinearLayerConfig(bias_flag=False)
        ),
    )
    before = deepcopy(cfg)
    layer, another = cfg.build(), cfg.build()
    assert cfg == before
    assert hasattr(layer.input_model, "adaptive_behaviour")
    assert len(layer.selection_model.layers) == len(layer.step_model.layers) == 2
    if not recurrent_output:
        assert layer.output_model.bias_params is None
    assert not {id(p) for p in layer.parameters()} & {
        id(p) for p in another.parameters()
    }
    calls = []

    def record(module, args, result):
        calls.append(module)

    expected = [getattr(layer, f"{role}_model") for role in cfg.projection_shapes()]
    assert len(set(expected)) == 4
    hooks = [module.register_forward_hook(record) for module in expected]
    x, _, padding, resets = _inputs(11)
    try:
        out, last, _ = layer.forward_chunk(x, k_padding_mask=padding, reset_mask=resets)
        (out.square().sum() + sum(t.square().sum() for t in last)).backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == expected
    assert not x.grad[padding].any()
    for module in expected:
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in module.parameters()
        )
    another.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(
        another.forward_chunk(x, k_padding_mask=padding, reset_mask=resets)[:2],
        (out, last),
        rtol=0,
        atol=0,
    )


def test_router_losses_accumulate_once_and_skip_padded_rows():
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(292)
    expert = make_mixture_of_experts_model_config(
        5, 5, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = expert.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    # Rank 5 -> H=5 -> E=5 can reuse a template, never its parameters.
    layer = _config(
        hidden_dim=5, time_rank=5, step_model_config=expert, output_model_config=expert
    ).build()
    assert layer.output_model is not layer.step_model
    x, _, padding, _ = _inputs(11)
    measured = []

    def record(module, args, result):
        measured.append((args[0].hidden.size(0), result.loss))

    with (
        layer.step_model.register_forward_hook(record),
        layer.output_model.register_forward_hook(record),
    ):
        result, _, loss = layer.forward_chunk(x, k_padding_mask=padding)
    assert len(measured) == 2 and all(
        count == (~padding).sum() for count, _ in measured
    )
    expected = measured[0][1] + measured[1][1]
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    vjp = torch.autograd.grad(loss, x, retain_graph=True)[0]
    torch.testing.assert_close(vjp, torch.autograd.grad(expected, x)[0])
    assert not vjp[padding].any() and vjp[~padding].any()
    masked = x.detach().masked_fill(padding.unsqueeze(-1), torch.nan)
    torch.testing.assert_close(
        layer(masked, masked, masked, k_padding_mask=padding),
        (result, None, loss),
        atol=0,
        rtol=0,
    )
    # Routing statistics may change with the rest of the batch. Earlier reads
    # cannot depend on the batch's later rows or the other stream.
    changed = masked.clone()
    changed[0, 7:] -= 13
    changed[1] += 5
    affected = layer.forward_chunk(changed, k_padding_mask=padding)[0]
    torch.testing.assert_close(affected[0, :7], result[0, :7], rtol=0, atol=0)
    assert not torch.equal(affected[0, 7], result[0, 7])
    empty, _, empty_loss = layer.forward_chunk(
        x, k_padding_mask=torch.ones_like(padding)
    )
    assert not empty.any() and empty_loss == 0 and empty_loss.requires_grad


@pytest.mark.parametrize(
    "length, kernel, leading_padding, reset_at, history_fill, memory_fill",
    [
        (1, 1, 0, 0, float("inf"), float("nan")),
        (1, 5, 0, 0, float("nan"), -float("inf")),
        (7, 5, 0, 0, 0.0, float("nan")),
        (7, 12, 4, 4, float("nan"), 0.0),
        (7, 5, 4, 4, float("inf"), float("inf")),
        (7, 5, 4, 1, float("inf"), float("nan")),
        (7, 5, 7, 6, float("nan"), float("nan")),
        (65, 5, 32, 32, float("nan"), float("inf")),
        (65, 5, 32, 32, 1e305, 1e305),
    ],
)
def test_first_reset_discards_both_caches_before_arithmetic(
    length, kernel, leading_padding, reset_at, history_fill, memory_fill
):
    torch.manual_seed(716)
    layer = _config(kernel_size=kernel).build().eval()
    x = torch.randn(2, length, 5, dtype=torch.float64, requires_grad=True)
    history = torch.randn(2, 7, kernel - 1, dtype=x.dtype)
    memory = torch.randn(2, 7, 4, dtype=x.dtype)
    history[0].fill_(history_fill)
    memory[0].fill_(memory_fill)
    prior = (history.requires_grad_(), memory.requires_grad_())
    original = tuple(t.detach().clone() for t in prior)
    resets = torch.zeros(2, length, dtype=torch.bool)
    resets[0, reset_at] = True
    if length > 1:
        resets[1, length // 2] = True
    padding = None
    if leading_padding:
        padding = torch.zeros_like(resets)
        padding[0, :leading_padding] = True
    out, final, _ = layer.forward_chunk(
        x, state=prior, k_padding_mask=padding, reset_mask=resets
    )
    assert all(t.isfinite().all() for t in (out, *final))
    torch.testing.assert_close(prior, original, rtol=0, atol=0, equal_nan=True)

    # The other stream still uses its own history before its independent reset.
    clean = tuple(torch.stack((torch.zeros_like(t[0]), t[1])) for t in prior)
    expected = _reference(layer, x, clean, padding, resets)
    torch.testing.assert_close((out, *final), expected, atol=1e-12, rtol=1e-12)
    leaves = (x, *prior, *layer.parameters())
    directions = tuple(torch.randn_like(t) for t in expected)
    actual_vjp = torch.autograd.grad((out, *final), leaves, directions)
    reference_vjp = torch.autograd.grad(expected, leaves, directions)
    assert all(t.isfinite().all() for t in actual_vjp)
    for cache_grad in actual_vjp[1:3]:
        assert not cache_grad[0].any()
        assert not cache_grad.numel() or cache_grad[1].any()
    torch.testing.assert_close(actual_vjp, reference_vjp, atol=1e-10, rtol=1e-10)
