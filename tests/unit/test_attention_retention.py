"""Retention with explicit decayed histories and a state objective."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.linears import LinearLayerConfig


def test_decay_uses_only_valid_steps_and_reset_precedes_the_current_write():
    layer = attention.RetentionConfig(
        embedding_dim=1,
        sequence_length=5,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        num_heads=1,
        decays=(0.5,),
        target_dtype=torch.float64,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    ).build()
    with torch.no_grad():
        for model in (layer.key_model, layer.query_model, layer.gate_model):
            model.weight_params.zero_()
            model.bias_params.fill_(1)
        for model in (layer.value_model, layer.output_model):
            model.weight_params.fill_(1)
            model.bias_params.zero_()
    tokens = torch.tensor([[[2.0], [53.0], [5.0], [3.0], [-1.0]]], dtype=torch.float64)
    state = torch.full((1, 1, 1, 1), 4.0, dtype=tokens.dtype)
    padding = torch.tensor([[False, True, False, False, False]])
    resets = torch.tensor([[False, False, False, True, False]])
    actual, final, loss = layer.forward_chunk(
        tokens, state=state, k_padding_mask=padding, reset_mask=resets
    )
    reads = tokens.new_tensor([4.0, 0.0, 7.0, 3.0, 0.5]).reshape_as(tokens)
    expected = reads / (reads.square() + 1e-5).sqrt() * tokens.new_tensor(1.0).sigmoid()
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(final, torch.full_like(state, 0.5), rtol=0, atol=0)
    assert loss is None


def recurrent_config(variant, **settings):
    cfg = variant(
        embedding_dim=7,
        sequence_length=70,
        batch_first_flag=True,
        causal_attention_mask_flag=True,
        num_heads=2,
        query_key_projection_dim=6,
        value_projection_dim=8,
        norm_epsilon=1.7e-4,
        target_dtype=torch.float64,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    )
    return replace(cfg, **settings)


def packed_inputs(length):
    tokens = (
        torch.randn(2, 7, length, dtype=torch.float64).transpose(1, 2).requires_grad_()
    )
    prior = (
        torch.randn(2, 2, 4, 3, dtype=torch.float64).transpose(-1, -2).requires_grad_()
    )
    padding = torch.zeros(2, length, dtype=torch.bool)
    padding[0, [0, 3, -2]] = True
    padding[1, [1, 5, -1]] = True
    reset = torch.zeros_like(padding)
    reset[0, length // 2] = True
    reset[1, [5, length - 3]] = True
    return tokens, prior, padding, reset


def affine(model, tokens):
    return tokens @ model.weight_params + model.bias_params


def projected_inputs(layer, tokens):
    return tuple(
        affine(model, tokens).reshape(2, tokens.size(1), 2, -1).permute(0, 2, 1, 3)
        for model in (layer.query_model, layer.key_model, layer.value_model)
    )


def expected_output(layer, tokens, reads, padding):
    gated = reads / (reads.square().mean(-1, keepdim=True) + 1.7e-4).sqrt()
    gate = affine(layer.gate_model, tokens)
    values = gated.transpose(1, 2).flatten(2) * (gate * gate.sigmoid())
    return affine(layer.output_model, values).masked_fill(padding.unsqueeze(-1), 0)


def assert_public_recurrence(layer, inputs, oracle):
    tokens, prior, padding, resets = inputs
    original = prior.detach().clone()
    output, final, loss = layer.forward_chunk(
        tokens, state=prior, k_padding_mask=padding, reset_mask=resets
    )
    assert loss is None and final.shape == (2, 2, 3, 4)
    torch.testing.assert_close(prior, original, atol=0, rtol=0)
    expected, last = oracle(layer, tokens, prior, padding, resets)
    torch.testing.assert_close(
        (output, final), (expected, last), atol=1e-12, rtol=1e-12
    )
    leaves = (tokens, prior, *layer.parameters())
    directions = (torch.randn_like(output), torch.randn_like(final))
    actual_vjp = torch.autograd.grad((output, final), leaves, directions)
    expected_vjp = torch.autograd.grad((expected, last), leaves, directions)
    torch.testing.assert_close(actual_vjp, expected_vjp, atol=1e-10, rtol=1e-10)
    assert not actual_vjp[0][padding].any()
    assert all(
        gradient.isfinite().all() and gradient.abs().max() > 0
        for gradient in actual_vjp
    )


def _weighted_history(layer, tokens, prior, padding, resets):
    # Enumerate physical positions independently, storing only valid outer products.
    query, key, value = projected_inputs(layer, tokens)
    rates = tokens.new_tensor(layer.cfg.decays).reshape(-1, 1, 1)
    outputs, final = [], []
    for sample in range(2):
        history = [prior[sample]]
        readings = []
        for pos in range(tokens.shape[1]):
            if resets[sample, pos]:
                history = [torch.zeros_like(prior[sample])]
            if not padding[sample, pos]:
                history.append(
                    key[sample, :, pos, :, None] * value[sample, :, pos, None, :]
                )
            ages = torch.arange(len(history) - 1, -1, -1, device=tokens.device)[
                :, None, None, None
            ]
            memory = (rates.pow(ages) * torch.stack(history)).sum(0)
            readings.append((query[sample, :, pos, :, None] * memory).sum(1) / 3**0.5)
        outputs.append(torch.stack(readings, dim=1))
        final.append(memory)
    return expected_output(layer, tokens, torch.stack(outputs), padding), torch.stack(
        final
    )


@pytest.mark.parametrize("block", [1, 7, 32, 96])
def test_explicit_decayed_history_and_gradients_across_unequal_heads_and_partial_tail(
    block,
):
    torch.manual_seed(741)
    layer = recurrent_config(
        attention.RetentionConfig, chunk_size=block, decays=(0.91, 0.46)
    ).build()
    assert_public_recurrence(layer, packed_inputs(65), _weighted_history)


RECURRENT_VARIANTS = [attention.RetentionConfig, attention.GatedDeltaNetConfig]


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("block", [8, 256])
def test_backward_retains_bounded_tiles_and_only_boundary_states(variant, block):
    layer = recurrent_config(variant, chunk_size=block).build()
    tokens, prior, padding, resets = packed_inputs(65)
    memories = set()
    tiles = []

    def observe(tensor):
        if tensor.shape in ((4, 3, 4), (2, 2, 3, 4)):
            memories.add(tensor.untyped_storage().data_ptr())
        if tensor.ndim >= 3 and tensor.shape[-2] == tensor.shape[-1]:
            tiles.append(tensor.shape[-1])
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(observe, lambda t: t):
        output, final, _ = layer.forward_chunk(
            tokens, state=prior, k_padding_mask=padding, reset_mask=resets
        )
    (output.sum() + final.sum()).backward()
    assert len(memories) <= (9 if block == 8 else 3)
    assert max(tiles, default=0) <= min(block, 64)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("batch_first", [False, True])
def test_preload_step_and_packed_boundaries_keep_state_local(variant, batch_first):
    torch.manual_seed(7091)
    cfg = recurrent_config(variant, batch_first_flag=batch_first)
    layer = cfg.build()
    tokens, prior, padding, resets = packed_inputs(65)
    inputs = tokens if batch_first else tokens.transpose(0, 1)
    additive = tokens.new_zeros(padding.shape).masked_fill(padding, -torch.inf)
    full, final, _ = layer.forward_chunk(
        inputs, state=prior, k_padding_mask=additive, reset_mask=resets
    )
    for sizes in ([11, 32, 22], [1] * 65):
        pieces = []
        memory = prior
        cursor = 0
        for size in sizes:
            block = slice(cursor, cursor + size)
            x = tokens[:, block] if batch_first else tokens[:, block].transpose(0, 1)
            part, memory, _ = layer.forward_chunk(
                x,
                state=memory,
                k_padding_mask=padding[:, block],
                reset_mask=resets[:, block],
            )
            pieces.append(part)
            cursor += size
        combined = torch.cat(pieces, 1 if batch_first else 0)
        torch.testing.assert_close(
            (combined, memory), (full, final), rtol=1e-12, atol=1e-12
        )
        leaves = (tokens, prior, *layer.parameters())
        directions = (torch.randn_like(full), torch.randn_like(final))
        vjp = torch.autograd.grad(
            (combined, memory), leaves, directions, retain_graph=True
        )
        reference = torch.autograd.grad(
            (full, final), leaves, directions, retain_graph=True
        )
        torch.testing.assert_close(vjp, reference, atol=1e-10, rtol=1e-10)
    # Check that a later chunk can reorder independently owned streams.
    prefix = inputs[:, :10] if batch_first else inputs[:10]
    _, first, _ = layer.forward_chunk(
        prefix, state=prior, k_padding_mask=padding[:, :10], reset_mask=resets[:, :10]
    )
    suffix = inputs[:, 10:] if batch_first else inputs[10:]
    rest, last, _ = layer.forward_chunk(
        suffix.flip(0 if batch_first else 1),
        state=first.flip(0),
        k_padding_mask=padding[:, 10:].flip(0),
        reset_mask=resets[:, 10:].flip(0),
    )
    expected = full[:, 10:].flip(0) if batch_first else full[10:].flip(1)
    torch.testing.assert_close(
        (rest, last), (expected, final.flip(0)), atol=1e-12, rtol=1e-12
    )
    # Ordinary forward always starts from an empty matrix.
    out, weights, loss = layer(inputs, inputs, inputs, k_padding_mask=padding)
    reference = layer.forward_chunk(inputs, k_padding_mask=additive)[0]
    assert weights is None and loss is None
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
    unbatched, _, _ = layer.forward_chunk(
        tokens[0], state=prior[:1], reset_mask=resets[0], k_padding_mask=padding[0]
    )
    torch.testing.assert_close(
        unbatched, full[0] if batch_first else full[:, 0], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("training", [True, False])
def test_causal_prefix_padding_and_packed_reset_isolation(variant, training):
    torch.manual_seed(1914)
    layer = recurrent_config(variant).build().train(training)
    tokens, prior, padding, resets = packed_inputs(65)
    inputs = tokens.detach().clone()
    outputs, final, _ = layer.forward_chunk(
        tokens, state=prior, k_padding_mask=padding, reset_mask=resets
    )
    for changed in ("future", "other", "masked", "past"):
        modified = inputs.clone()
        if changed == "future":
            modified[0, 21:] = modified[0, 21:] * 2.4 + 0.75
        elif changed == "other":
            modified[1] += 5.2
        elif changed == "masked":
            modified[padding] = float("nan")
        else:
            modified[0, 2] -= 2.6
        revised, end, _ = layer.forward_chunk(
            modified, state=prior, k_padding_mask=padding, reset_mask=resets
        )
        if changed == "past":
            assert not torch.allclose(outputs[0, 4], revised[0, 4])
            torch.testing.assert_close(revised[0, 32:], outputs[0, 32:], atol=0, rtol=0)
            torch.testing.assert_close(end[0], final[0], atol=0, rtol=0)
        else:
            torch.testing.assert_close(revised[0, :21], outputs[0, :21], atol=0, rtol=0)
            if changed == "masked":
                torch.testing.assert_close(
                    (revised, end), (outputs, final), atol=0, rtol=0
                )
    assert outputs[padding].count_nonzero() == 0
    early, initial = torch.autograd.grad(
        outputs[0, 20].sum(), (tokens, prior), retain_graph=True
    )
    assert not early[0, 21:].any() and not early[1].any() and not initial[1].any()
    assert early[0, 19].any() and initial[0].any()
    later, initial = torch.autograd.grad(outputs[0, -1].sum(), (tokens, prior))
    assert not later[0, :32].any() and not initial.any()


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_empty_chunk_preserves_or_explicitly_clears_state(variant):
    layer = recurrent_config(variant).build()
    tokens, prior, _, _ = packed_inputs(9)
    padding = torch.ones(2, 9, dtype=torch.bool)
    resets = torch.zeros_like(padding)
    resets[0, -1] = True
    out, final, _ = layer.forward_chunk(
        tokens, state=prior, k_padding_mask=padding, reset_mask=resets
    )
    assert not out.any()
    torch.testing.assert_close(
        final, torch.stack([torch.zeros_like(prior[0]), prior[1]]), rtol=0, atol=0
    )
    inputs, initial = torch.autograd.grad(out.sum() + final.sum(), (tokens, prior))
    assert not inputs.any() and not initial[0].any() and torch.all(initial[1] == 1)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_state_accumulation_and_autocast(variant, dtype):
    torch.manual_seed(567)
    cfg = recurrent_config(variant, target_dtype=torch.float32)
    reference = cfg.build()
    layer = cfg.build()
    layer.load_state_dict(reference.state_dict(), strict=True)
    layer = layer.to(dtype)
    data = torch.randn(2, 17, 7).to(dtype).requires_grad_()
    padding = torch.zeros(2, 17, dtype=torch.bool)
    padding[1, 6:9] = True
    prior = torch.randn(2, 2, 3, 4, requires_grad=True)
    expected, last, _ = reference.forward_chunk(
        data.float(), state=prior, k_padding_mask=padding
    )
    with torch.autocast(
        device_type="cpu", dtype=torch.bfloat16, enabled=dtype == torch.float32
    ):
        out, final, _ = layer.forward_chunk(data, state=prior, k_padding_mask=padding)
    assert out.dtype == dtype and final.dtype == torch.float32
    tolerance = 0.02 if dtype == torch.float16 else 0.05
    torch.testing.assert_close(
        (out.float(), final), (expected, last), atol=tolerance, rtol=tolerance
    )
    gradients = torch.autograd.grad(
        out.float().square().sum() + final.square().sum(),
        (data, prior, *layer.parameters()),
    )
    assert all(gradient.isfinite().all() for gradient in gradients)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_three_independent_streams_with_two_heads_start_at_zero(variant):
    layer = recurrent_config(variant, target_dtype=None).build()
    tokens = torch.randn(3, 5, 7)
    zeros = tokens.new_zeros(3, 2, 3, 4)
    output, state, _ = layer.forward_chunk(tokens)
    reference, final, _ = layer.forward_chunk(tokens, state=zeros)
    assert state.shape == zeros.shape and state.dtype == tokens.dtype
    torch.testing.assert_close((output, state), (reference, final), rtol=0, atol=0)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize(
    "epsilon", [torch.finfo(torch.float32).tiny, torch.finfo(torch.float32).max]
)
def test_recurrent_normalization_accepts_both_finite_float32_bounds(variant, epsilon):
    layer = recurrent_config(variant, norm_epsilon=epsilon).build()
    assert layer.norm_epsilon == epsilon
    x = torch.ones(1, 7, dtype=torch.float64)
    assert layer.forward_chunk(x)[0].isfinite().all()


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize(
    "field,bad",
    [
        ("chunk_size", 0),
        ("chunk_size", True),
        ("chunk_size", -1),
        ("norm_epsilon", 0.0),
        ("norm_epsilon", float("inf")),
        ("norm_epsilon", float("nan")),
        ("norm_epsilon", False),
        ("num_heads", 0),
        ("num_heads", None),
        ("num_heads", True),
        ("query_key_projection_dim", 5),
        ("query_key_projection_dim", -2),
        ("query_key_projection_dim", True),
        ("value_projection_dim", "bad"),
        ("value_projection_dim", 5),
        ("value_projection_dim", 0),
        ("causal_attention_mask_flag", False),
        ("causal_attention_mask_flag", None),
        ("gate_model_config", object()),
    ],
)
def test_recurrence_validation_before_child_initialization(variant, field, bad):
    cfg = recurrent_config(variant, **{field: bad})
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=field) as error:
        cfg.build()
    if field in ("num_heads", "chunk_size"):
        assert str(error.value) == f"{field} must be a positive integer."
    elif field in ("query_key_projection_dim", "value_projection_dim"):
        assert (
            str(error.value)
            == f"{field} must be a positive integer divisible by num_heads."
        )
    elif field == "causal_attention_mask_flag":
        assert (
            str(error.value)
            == "Recurrent mixers require causal_attention_mask_flag=True."
        )
    elif field == "norm_epsilon":
        assert (
            str(error.value)
            == "norm_epsilon must be a finite positive normal number in float32."
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "rates",
    [
        (0.9,),
        [0.5, 0.3],
        (0.2, float("nan")),
        (-0.2, 0.3),
        (0.9, 1.1),
        (True, 0.3),
        ("decay", 1),
    ],
)
def test_invalid_rates_before_parameter_initialization(rates):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="decays") as error:
        recurrent_config(attention.RetentionConfig, decays=rates).build()
    assert str(error.value) == "decays must be a tuple of one value in [0, 1] per head."
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_invalid_state_and_masks_fail_before_projection(variant):
    layer = recurrent_config(variant).build()
    tokens, prior, padding, resets = packed_inputs(9)
    projected = []
    with layer.query_model.register_forward_pre_hook(
        lambda module, args: projected.append(args)
    ):
        for invalid in [
            object(),
            prior[:1],
            prior.transpose(2, 3),
            prior.float(),
            prior.to("meta"),
        ]:
            with pytest.raises(ValueError, match="state"):
                layer.forward_chunk(tokens, state=invalid)
        for invalid in [object(), resets.float(), resets.T, resets.to("meta")]:
            with pytest.raises(ValueError, match="reset_mask"):
                layer.forward_chunk(tokens, reset_mask=invalid)
        with pytest.raises(ValueError, match="same tensor"):
            layer(tokens, tokens.clone(), tokens)
        with pytest.raises(ValueError, match="static"):
            layer(tokens, tokens, tokens, static_v=tokens)
        for invalid in [padding.float() - 0.5, padding.long(), padding.T]:
            with pytest.raises((TypeError, ValueError), match="key_padding_mask"):
                layer.validate_attention_masks(tokens, tokens, invalid, None)
            with pytest.raises((TypeError, ValueError), match="key_padding_mask"):
                layer.forward_chunk(tokens, k_padding_mask=invalid)
        pair = torch.zeros(9, 9, dtype=torch.bool)
        with pytest.raises(ValueError, match="pair"):
            layer.validate_attention_masks(tokens, tokens, None, pair)
        with pytest.raises(ValueError, match="pair"):
            layer(tokens, tokens, tokens, attention_mask=pair)
    assert not projected
    assert layer.forward_chunk(tokens)[0].isfinite().all()


def test_extreme_rates_and_checkpoint_recovery():
    torch.manual_seed(934)
    cfg = recurrent_config(attention.RetentionConfig, decays=(0.0, 1.0))
    layer = cfg.build()
    inputs = packed_inputs(65)
    assert_public_recurrence(layer, inputs, _weighted_history)
    before = layer.forward_chunk(inputs[0])
    restored = replace(cfg, decays=None).build()
    torch.testing.assert_close(
        restored.log_decays.exp(),
        torch.tensor([1.0 - 2**-5, 1.0 - 2**-6], dtype=torch.float64),
    )
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(
        restored.forward_chunk(inputs[0]), before, rtol=0, atol=0
    )


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_adaptive_and_stacked_templates_keep_hooks_and_distinct_gradients(variant):
    from copy import deepcopy

    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )
    from tests.support.attention import make_projection_model_config

    torch.manual_seed(713)
    adaptive = default_adaptive_projection(hidden_dim=5, num_layers=1)
    linear = make_projection_model_config(2, 8)
    stacked = projection_stack_config(adaptive, num_layers=2, hidden_dim=9)
    cfg = recurrent_config(
        variant,
        query_model_config=adaptive,
        key_model_config=linear,
        value_model_config=stacked,
        gate_model_config=linear,
        output_model_config=LinearLayerConfig(bias_flag=False),
    )
    saved = deepcopy(cfg)
    layer, another = cfg.build(), cfg.build()
    assert cfg == saved and layer.gate_model is not layer.key_model
    assert hasattr(layer.query_model, "adaptive_behaviour")
    assert len(layer.key_model.layers) == len(layer.value_model.layers) == 2
    assert layer.output_model.bias_params is None
    assert not {id(p) for p in layer.parameters()} & {
        id(p) for p in another.parameters()
    }
    calls = []

    def record(module, args, output):
        calls.append(module)

    expected = {getattr(layer, f"{role}_model") for role in cfg.projection_shapes()}
    handles = [model.register_forward_hook(record) for model in expected]
    tokens, prior, padding, resets = packed_inputs(10)
    try:
        out, last, _ = layer.forward_chunk(
            tokens, state=prior, k_padding_mask=padding, reset_mask=resets
        )
    finally:
        for handle in handles:
            handle.remove()
    assert set(calls) == expected and len(calls) == len(expected)
    (out.square().mean() + last.square().mean()).backward()
    for child in expected:
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in child.parameters()
        )
    another.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(
        another.forward_chunk(
            tokens, state=prior, k_padding_mask=padding, reset_mask=resets
        )[:2],
        (out, last),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_gate_and_value_expert_losses_each_count_once_and_ignore_padding(variant):
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(7902)
    expert = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = expert.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.2
    layer = recurrent_config(
        variant,
        embedding_dim=4,
        query_key_projection_dim=None,
        value_projection_dim=None,
        gate_model_config=expert,
        value_model_config=expert,
    ).build()
    tokens = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor(
        [[False, True, False, False, False], [True, False, True, False, False]]
    )
    active = []

    def record(module, args, result):
        active.append((args[0].hidden.size(0), result.loss))

    with (
        layer.gate_model.register_forward_hook(record),
        layer.value_model.register_forward_hook(record),
    ):
        out, _, loss = layer.forward_chunk(tokens, k_padding_mask=padding)
    assert len(active) == 2 and all(count == 7 for count, _ in active)
    expected = active[0][1] + active[1][1]
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    actual_vjp = torch.autograd.grad(loss, tokens, retain_graph=True)[0]
    torch.testing.assert_close(actual_vjp, torch.autograd.grad(expected, tokens)[0])
    assert not actual_vjp[padding].any() and actual_vjp[~padding].any()
    changed = tokens.detach().masked_fill(padding.unsqueeze(-1), 5.0)
    torch.testing.assert_close(
        layer(changed, changed, changed, k_padding_mask=padding),
        (out, None, loss),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_shape_inspection_does_not_require_a_real_device_or_autocast(variant):
    layer = recurrent_config(variant).build().to("meta")
    x = torch.empty(2, 7, 7, dtype=torch.float64, device="meta")
    mask = torch.empty(2, 7, dtype=torch.bool, device="meta")
    out, final, loss = layer.forward_chunk(x, k_padding_mask=mask, reset_mask=mask)
    assert loss is None and out.is_meta and final.is_meta
    assert out.shape == x.shape and final.shape == (2, 2, 3, 4)


def precision_layer(variant, mode, epsilon):
    layer = (
        variant(
            embedding_dim=2,
            sequence_length=8,
            num_heads=1,
            batch_first_flag=True,
            causal_attention_mask_flag=True,
            target_dtype=torch.float16 if mode == "native" else torch.float32,
            projection_model_config=LinearLayerConfig(bias_flag=True),
            norm_epsilon=epsilon,
        )
        .build()
        .eval()
    )
    if mode == "converted":
        layer.half()
    with torch.no_grad():
        for model in (layer.query_model, layer.gate_model, layer.key_model):
            model.weight_params.zero_()
            model.bias_params.fill_(float(model is not layer.key_model))
        for model in (layer.value_model, layer.output_model):
            torch.nn.init.eye_(model.weight_params)
            model.bias_params.zero_()
        if variant is attention.GatedDeltaNetConfig:
            for model in (layer.decay_model, layer.write_model):
                model.weight_params.zero_()
                model.bias_params.zero_()
    return layer


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
def test_padding_does_not_read_an_extreme_but_finite_memory(variant):
    layer = precision_layer(variant, "float32", None)
    x = torch.ones(1, 1, 2, requires_grad=True)
    prior = torch.full((1, 1, 2, 2), torch.finfo(torch.float32).max, requires_grad=True)
    padding = torch.ones(1, 1, dtype=torch.bool)
    out, final, _ = layer.forward_chunk(x, state=prior, k_padding_mask=padding)
    assert not out.any()
    torch.testing.assert_close(final, prior, atol=0, rtol=0)
    # An unmasked read would overflow even if the final padded output were cleared.
    gradients = torch.autograd.grad(out.sum(), (x, prior, *layer.parameters()))
    assert all(gradient.eq(0).all() for gradient in gradients)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("mode", ["native", "converted", "autocast", "float32"])
@pytest.mark.parametrize("epsilon", [None, 1e-12])
def test_zero_key_learning_signal_survives_projection_precision(variant, mode, epsilon):
    layer = precision_layer(variant, mode, epsilon)
    x = torch.ones(
        1, 2, 2, dtype=layer.key_model.weight_params.dtype, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.float16, enabled=mode == "autocast"):
        out, _, _ = layer(x, x, x)
    assert not out.any()
    out[0, 0, 0].backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in layer.parameters())
    # At zero the RMS Jacobian is I / sqrt(eps). A delta write adds the
    # strength (one half) and the linear slope below the direction floor.
    rms_offset = epsilon or 1e-5
    direction_floor = 1e-6
    if mode != "float32":
        rms_offset = max(rms_offset, 2**-14)
        direction_floor = 2**-5
    weight = 1.0 if variant is attention.RetentionConfig else 0.5 / direction_floor
    slope = weight * torch.tensor(1.0).sigmoid() / (2 * rms_offset) ** 0.5
    for p in (layer.key_model.weight_params, layer.key_model.bias_params):
        tolerance = 0.002 if mode != "float32" else 2e-6
        torch.testing.assert_close(
            p.grad.float(), slope.expand_as(p), rtol=tolerance, atol=0
        )


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize("mode", ["native", "autocast"])
def test_half_zero_read_multi_token_gradient_with_tiny_configured_offset(variant, mode):
    layer = precision_layer(variant, mode, 1e-12)
    x = torch.ones(
        1, 8, 2, dtype=layer.key_model.weight_params.dtype, requires_grad=True
    )
    with torch.autocast("cpu", dtype=torch.float16, enabled=mode == "autocast"):
        out, state, _ = layer.forward_chunk(x)
    assert not out.any() and not state.any()
    assert state.dtype == torch.float32
    (out.float().sum() + state.sum()).backward()
    assert layer.key_model.bias_params.grad.abs().min() > 0
    assert x.grad.isfinite().all() and all(
        p.grad.isfinite().all() for p in layer.parameters()
    )


def identity_memory(variant, width=2, heads=1):
    layer = (
        recurrent_config(
            variant,
            embedding_dim=width,
            num_heads=heads,
            query_key_projection_dim=width,
            value_projection_dim=width,
            target_dtype=torch.float32,
            chunk_size=3,
            norm_epsilon=None,
            projection_model_config=LinearLayerConfig(bias_flag=False),
        )
        .build()
        .eval()
    )
    with torch.no_grad():
        for role in layer.cfg.projection_shapes():
            weight = getattr(layer, f"{role}_model").weight_params
            if role in ("write", "decay"):
                weight.zero_()
            else:
                torch.nn.init.eye_(weight)
    return layer


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize(
    "length, start, skipped, poison",
    [
        (1, 0, 0, 1e38),
        (5, 0, 0, 1e38),
        (7, 0, 0, float("nan")),
        (7, 1, 1, float("inf")),
        (7, 2, 3, float("nan")),
        (7, 4, 5, -float("inf")),
    ],
)
def test_reset_discards_prior_before_multiplication_and_backward(
    variant, length, start, skipped, poison
):
    torch.manual_seed(314)
    layer = identity_memory(variant)
    x = torch.full((2, length, 2), 4.0, requires_grad=True)
    prior = torch.randn(2, 1, 2, 2)
    prior[0].fill_(poison)
    prior.requires_grad_()
    resets = torch.zeros(2, length, dtype=torch.bool)
    resets[0, start] = True
    if length > 1:
        resets[1, 3] = True
    padding = None
    if skipped:
        padding = torch.zeros_like(resets)
        padding[0, :skipped] = True
    kwargs = dict(k_padding_mask=padding, reset_mask=resets)
    out, final, _ = layer.forward_chunk(x, state=prior, **kwargs)
    assert out.isfinite().all() and final.isfinite().all()
    # Row one still needs its prior until its own independent packed reset.
    clean = torch.stack((torch.zeros_like(prior[0]), prior[1]))
    expected, memory, _ = layer.forward_chunk(x, state=clean, **kwargs)
    torch.testing.assert_close((out, final), (expected, memory), atol=0, rtol=0)
    directions = (torch.randn_like(out), torch.randn_like(final))
    leaves = (x, prior, *layer.parameters())
    vjp = torch.autograd.grad((out, final), leaves, directions)
    reference = torch.autograd.grad((expected, memory), leaves, directions)
    assert all(t.isfinite().all() for t in vjp)
    assert not vjp[1][0].any() and vjp[1][1].any()
    torch.testing.assert_close(vjp, reference, atol=0, rtol=0)


@pytest.mark.parametrize("variant", RECURRENT_VARIANTS)
@pytest.mark.parametrize(
    "length,value,scale", [(2, 0.1, 1.0), (3, 1.0, 10.0), (5, 4.0, 1.0)]
)
def test_packed_reset_does_not_contract_later_queries_with_large_earlier_state(
    variant, length, value, scale
):
    layer = identity_memory(variant)
    x = torch.full((1, length, 2), value)
    x[:, 0].zero_()
    x.requires_grad_()
    prior = torch.full((1, 1, 2, 2), 1e38, requires_grad=True)
    reset = torch.zeros(1, length, dtype=torch.bool)
    reset[:, 1] = True
    out, final, _ = layer.forward_chunk(x, state=prior, reset_mask=reset)
    expected, memory, _ = layer.forward_chunk(x[:, 1:])
    assert not out[:, 0].any()
    torch.testing.assert_close(
        (out[:, 1:], final), (expected, memory), atol=1e-5, rtol=1e-5
    )
    vjp = torch.autograd.grad(
        scale * (out[:, 1:, 0].sum() + final.sum()), (x, prior, *layer.parameters())
    )
    expected_vjp = torch.autograd.grad(
        scale * (expected[..., 0].sum() + memory.sum()), (x, *layer.parameters())
    )
    assert all(t.isfinite().all() for t in vjp)
    assert not vjp[1].any() and not vjp[0][:, 0].any()
    torch.testing.assert_close((vjp[0], *vjp[2:]), expected_vjp, atol=1e-4, rtol=1e-5)
