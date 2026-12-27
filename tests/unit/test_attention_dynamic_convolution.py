"""Token-conditioned channel groups against a direct sum over temporal taps."""

import pytest
import torch

from emperor.linears import LinearLayerConfig


def config(**updates):
    from emperor.attention import DynamicConvolutionConfig

    base = dict(
        embedding_dim=4,
        num_heads=2,
        sequence_length=7,
        batch_first_flag=True,
        projection_model_config=LinearLayerConfig(bias_flag=True),
    )
    return DynamicConvolutionConfig(**(base | updates))


def explicit_taps(layer, x, mask, causal, valid_only, kernel):
    clean = x.masked_fill(mask[..., None], 0)
    logits = (
        clean @ layer.generator_model.weight_params + layer.generator_model.bias_params
    )
    rows = []
    for sample, scores, excluded in zip(clean, logits, mask, strict=True):
        sequence = []
        for t, score in enumerate(scores):
            groups = []
            offset = kernel - 1 if causal else kernel // 2
            for head in range(2):
                terms = []
                normalizers = []
                for tap in range(kernel):
                    source = t + tap - offset
                    valid = 0 <= source < len(sample) and not excluded[source]
                    numerator = score[kernel * head + tap].exp()
                    if valid:
                        channels = sample[source, head * 2 : head * 2 + 2]
                        terms.append(numerator * channels)
                    if valid or not valid_only:
                        normalizers.append(numerator)
                groups.append(
                    sum(terms) / sum(normalizers) if terms else sample.new_zeros(2)
                )
            sequence.append(torch.cat(groups))
        rows.append(torch.stack(sequence))
    projected = torch.stack(rows) @ layer.output_model.weight_params
    return (projected + layer.output_model.bias_params).masked_fill(mask[..., None], 0)


@pytest.mark.parametrize("causal,kernel", [(False, 3), (True, 4)])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("valid_only", [False, True])
def test_dynamic_taps_and_all_gradients_match_direct_sums(
    causal, kernel, batch_first, valid_only
):
    torch.manual_seed(331)
    layer = (
        config(
            kernel_size=kernel,
            causal_attention_mask_flag=causal,
            batch_first_flag=batch_first,
            valid_taps_only_flag=valid_only,
        )
        .build()
        .double()
    )
    values = torch.randn(2, 5, 8, dtype=torch.float64)[..., ::2].requires_grad_()
    tokens = values if batch_first else values.transpose(0, 1)
    padding = torch.tensor([[False, True, False, False, False], [True] * 5])
    mask = torch.zeros_like(padding, dtype=values.dtype).masked_fill(
        padding, -torch.inf
    )
    out, weights, loss = layer(tokens, tokens, tokens, mask)
    assert weights is None and loss is None
    actual = out if batch_first else out.transpose(0, 1)
    expected = explicit_taps(layer, values, padding, causal, valid_only, kernel)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    leaves = (values, *layer.parameters())
    seed = torch.randn_like(actual)
    gradients = torch.autograd.grad(actual, leaves, seed)
    reference = torch.autograd.grad(expected, leaves, seed)
    torch.testing.assert_close(gradients, reference, rtol=2e-11, atol=2e-11)
    assert not gradients[0][padding].any() and not actual[padding].any()
    assert all(g.any() for g in gradients)


@pytest.mark.parametrize("valid_only,result", [(None, [0.2, 0.4]), (True, [1.0, 1.0])])
def test_shorter_than_kernel_never_truncates_logits_before_softmax(valid_only, result):
    layer = (
        config(
            kernel_size=5,
            valid_taps_only_flag=valid_only,
            causal_attention_mask_flag=True,
        )
        .build()
        .double()
    )
    with torch.no_grad():
        layer.generator_model.weight_params.zero_()
        layer.generator_model.bias_params.zero_()
        layer.output_model.weight_params.copy_(torch.eye(4))
        layer.output_model.bias_params.zero_()
    x = torch.ones(2, 4, dtype=torch.float64)
    expected = x.new_tensor(result)[:, None].expand_as(x)
    torch.testing.assert_close(layer(x, x, x)[0], expected)
    longer = x.new_ones(6, 4)
    torch.testing.assert_close(layer(longer, longer, longer)[0][:2], expected)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_locality_future_padding_and_sample_isolation(training, causal):
    torch.manual_seed(65)
    layer = (
        config(causal_attention_mask_flag=causal, valid_taps_only_flag=True)
        .build()
        .double()
        .train(training)
    )
    x = torch.randn(2, 6, 4, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[False, True, False, False, False, False], [False] * 6])
    out = layer(x, x, x, mask)[0]
    poisoned = x.detach().masked_fill(mask[..., None], torch.nan)
    poisoned[1] += 5
    torch.testing.assert_close(
        layer(poisoned, poisoned, poisoned, mask)[0][0], out[0], rtol=0, atol=0
    )
    changed = x.detach().clone()
    changed[0, 4:] += 1
    other = layer(changed, changed, changed, mask)[0]
    gradient = torch.autograd.grad(out[0, 3].sum(), x)[0]
    assert gradient[0, 2].any() and not gradient[0, 5].any()
    assert not gradient[1].any() and not gradient[mask].any()
    if causal:
        torch.testing.assert_close(other[0, :4], out[0, :4], atol=0, rtol=0)
        prefix = x[0, :4]
        torch.testing.assert_close(
            layer(prefix, prefix, prefix, mask[0, :4])[0], out[0, :4]
        )
        assert not gradient[0, 4:].any()
    else:
        assert gradient[0, 4].any()
        assert not torch.allclose(other[0, 3], out[0, 3])


def test_single_head_uniform_five_tap_kernel_is_centered_at_every_position():
    layer = config(num_heads=1, kernel_size=5, valid_taps_only_flag=True).build()
    with torch.no_grad():
        layer.generator_model.weight_params.zero_()
        layer.generator_model.bias_params.zero_()
        layer.output_model.weight_params.copy_(torch.eye(4))
        layer.output_model.bias_params.zero_()
    x = torch.arange(6.0)[:, None].expand(-1, 4)
    expected = torch.tensor([1, 1.5, 2, 3, 3.5, 4])[:, None].expand_as(x)
    torch.testing.assert_close(layer(x, x, x)[0], expected)


def test_excluded_taps_take_no_mass_even_with_extreme_valid_logit():
    layer = config(valid_taps_only_flag=True).build()
    with torch.no_grad():
        layer.generator_model.weight_params.zero_()
        layer.generator_model.bias_params.copy_(
            torch.tensor([1e4, torch.finfo(torch.float32).min, 1e4] * 2)
        )
        layer.output_model.weight_params.copy_(torch.eye(4))
        layer.output_model.bias_params.fill_(3)
    x = torch.tensor([[[1.0, -2.0, 3.0, 4.0]], [[0.0] * 4]], requires_grad=True)
    mask = torch.tensor([[False], [True]])
    hidden = []
    saved_taps = []

    def observe(module, args):
        hidden.append(args[0])

    def save(tensor):
        # A final mask can hide NaNs from an empty softmax row. Check the
        # probabilities retained for backward, including the empty example.
        if tensor.is_floating_point() and tensor.shape in (
            (2, 1, 2, 3),
            (2, 1, 2, 1, 3),
        ):
            saved_taps.append(tensor.detach().reshape(2, 2, 3))
        return tensor.detach()

    with (
        layer.output_model.register_forward_pre_hook(observe),
        torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor),
    ):
        y = layer(x, x, x, mask)[0]
    assert saved_taps
    for probabilities in saved_taps:
        assert probabilities.isfinite().all()
        assert (probabilities.sum(-1) <= 1).all()
    torch.testing.assert_close(hidden[0], x[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(y[0], x[0] + 3, atol=0, rtol=0)
    assert not y[1].any()
    y.sum().backward()
    assert all(p.grad.isfinite().all() for p in (x, *layer.parameters()))


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("num_heads", None),
        ("num_heads", 0),
        ("num_heads", -1),
        ("num_heads", True),
        ("num_heads", 2.0),
        ("num_heads", 3),
        ("kernel_size", True),
        ("kernel_size", 0),
        ("kernel_size", -3),
        ("kernel_size", 4),
        ("valid_taps_only_flag", 1),
        ("generator_model_config", object()),
    ],
)
def test_invalid_dynamic_geometry_and_templates_are_rejected_before_rng(field, invalid):
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=field) as error:
        config(**{field: invalid}).build()
    if field == "num_heads" and invalid == 3:
        assert str(error.value) == "embedding_dim must be divisible by num_heads."
    elif field == "kernel_size" and invalid == 4:
        assert str(error.value) == "A centered kernel_size must be odd."
    elif field == "valid_taps_only_flag":
        assert str(error.value) == "valid_taps_only_flag must be a bool."
    elif field != "generator_model_config":
        assert str(error.value) == f"{field} must be a positive integer."
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_singleton_small_dtypes_and_strict_reload(dtype):
    cfg = config(kernel_size=1, target_dtype=dtype, valid_taps_only_flag=True)
    layer = cfg.build()
    value = torch.tensor([[1.0, -0.5, 0.1, 0.2]], dtype=dtype, requires_grad=True)
    y = layer(value, value, value)[0]
    assert y.dtype == value.dtype and y.shape == value.shape
    restored = cfg.build()
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(value, value, value)[0], y, atol=0, rtol=0)
    y.float().square().mean().backward()
    assert all(p.grad.isfinite().all() for p in (value, *layer.parameters()))


def test_dynamic_meta_shapes_and_autocast_restore_input_dtype():
    cfg = config(valid_taps_only_flag=True)
    layer = cfg.build()
    x = torch.rand(2, 5, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, x, x)[0]
    assert out.dtype == x.dtype and out.isfinite().all()
    value = x.to("meta")
    y = layer.to("meta")(value, value, value)[0]
    assert y.device == value.device and y.shape == value.shape


def test_adaptive_generator_override_and_independent_plain_output():
    from emperor.attention import DynamicConvolutionConfig
    from models._projection_model import (
        default_adaptive_projection,
        projection_stack_config,
    )

    template = projection_stack_config(
        default_adaptive_projection(hidden_dim=6, num_layers=1),
        num_layers=2,
        hidden_dim=7,
    )
    base = config(generator_model_config=template, valid_taps_only_flag=True)
    layer = base.build(
        DynamicConvolutionConfig(kernel_size=5, valid_taps_only_flag=False)
    )
    assert (
        layer.generator_model.cfg.output_dim == 10
        and len(layer.generator_model.layers) == 2
    )
    assert layer.output_model.weight_params.shape == (4, 4)
    assert layer.kernel_size == 5 and not layer.valid_taps_only
    assert base.kernel_size is None and base.valid_taps_only_flag
    assert template.input_dim is None and template.output_dim is None
    x = torch.rand(2, 4, 4, requires_grad=True)
    out, _, loss = layer(x, x, x)
    (out.square().mean() + (0 if loss is None else loss)).backward()
    assert all(p.grad.isfinite().all() for p in (x, *layer.parameters()))


def test_real_expert_generator_and_readout_accumulate_valid_token_losses_once():
    from tests.support.attention import make_mixture_of_experts_model_config

    torch.manual_seed(62)
    template = make_mixture_of_experts_model_config(
        4, 4, top_k=2, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    leaf = template.stack_config.layer_config.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.3
    layer = config(
        projection_model_config=template, causal_attention_mask_flag=True
    ).build()
    x = torch.rand(2, 4, 4, requires_grad=True)
    padding = torch.tensor([[False, True, False, False], [True, True, False, True]])
    seen = []

    def observe(module, args, result):
        assert result.hidden.size(0) == 4
        seen.append((module, result.loss))

    with (
        layer.generator_model.register_forward_hook(observe),
        layer.output_model.register_forward_hook(observe),
    ):
        out, _, loss = layer(x, x, x, padding)
    assert [m for m, _ in seen] == [layer.generator_model, layer.output_model]
    assert layer.generator_model is not layer.output_model
    expected = sum(item for _, item in seen)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, x)[0])
    assert not grad[padding].any() and grad[~padding].any()
    perturbed = x.detach().masked_fill(padding[..., None], torch.nan)
    changed, _, other_loss = layer(perturbed, perturbed, perturbed, padding)
    torch.testing.assert_close((out, loss), (changed, other_loss), atol=0, rtol=0)
    empty, _, zero = layer(x, x, x, torch.ones_like(padding))
    assert not empty.any() and zero.item() == 0
    assert not torch.autograd.grad(zero, x)[0].any()


def test_dynamic_backward_keeps_local_window_as_a_view():
    layer = config(embedding_dim=16, sequence_length=41, kernel_size=7).build()
    x = torch.rand(2, 41, 16, requires_grad=True)
    storage_bytes = []

    def store(tensor):
        storage_bytes.append(tensor.untyped_storage().nbytes())
        return tensor

    def load(tensor):
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(store, load):
        y = layer(x, x, x)[0]
    y.square().sum().backward()
    window_bytes = 7 * x.numel() * x.element_size()
    assert storage_bytes and max(storage_bytes) < window_bytes
