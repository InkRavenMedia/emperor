"""Spatial and temporal mixing against individual channel-wise tap sums."""

import itertools

import pytest
import torch


def depthwise_config(**options):
    from emperor.attention import DepthwiseMixerConfig

    defaults = dict(embedding_dim=3, sequence_length=7, batch_first_flag=True)
    return DepthwiseMixerConfig(**(defaults | options))


def resolve_index(index, length, mode):
    if 0 <= index < length:
        return index
    if mode == "zeros":
        return None
    if mode == "replicate":
        return min(length - 1, max(0, index))
    if mode == "circular":
        return index % length
    return -index if index < 0 else 2 * length - index - 2


def tap_sum(tokens, weights, bias, shape, mode, dilation, causal):
    samples = tokens.reshape(tokens.size(0), *shape, tokens.size(-1))
    kernel = weights.shape[2:]
    offsets = [(size - 1 if causal else size // 2) for size in kernel]
    outputs = []
    for location in itertools.product(*(range(length) for length in shape)):
        total = torch.zeros_like(tokens[:, 0]) if bias is None else bias
        for tap in itertools.product(*(range(size) for size in kernel)):
            index = tuple(
                resolve_index(i + (k - offset) * dilation, length, mode)
                for i, k, offset, length in zip(
                    location, tap, offsets, shape, strict=True
                )
            )
            if None not in index:
                total = total + samples[:, *index, :] * weights[:, 0, *tap]
        outputs.append(total)
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("grid", [None, (2, 3)])
@pytest.mark.parametrize("mode", ["zeros", "replicate", "reflect", "circular"])
def test_padded_depthwise_outputs_and_parameter_gradients_match_direct_taps(grid, mode):
    torch.manual_seed(337)
    dilation = 2 if grid is None else 1
    layer = (
        depthwise_config(
            grid_shape=grid, special_tokens=1, dilation=dilation, padding_mode=mode
        )
        .build()
        .double()
    )
    values = torch.randn(2, 7, 6, dtype=torch.float64)[..., ::2].requires_grad_()
    padding = torch.tensor(
        [
            [False, True, False, False, False, False, True],
            [True, False, False, False, True, True, False],
        ]
    )
    additive = torch.zeros_like(padding, dtype=torch.float64).masked_fill(
        padding, -torch.inf
    )
    actual, weights, auxiliary = layer(values, values, values, k_padding_mask=additive)
    assert weights is None and auxiliary is None
    convolution = layer.convolution
    assert convolution.groups == values.size(2)
    assert convolution.weight.shape == (3, 1, *((3,) if grid is None else (3, 3)))
    clean = values.masked_fill(padding[..., None], 0)
    mixed = tap_sum(
        clean[:, 1:],
        convolution.weight,
        convolution.bias,
        grid or (6,),
        mode,
        dilation,
        False,
    )
    expected = torch.cat((clean[:, :1], mixed), dim=1).masked_fill(
        padding[..., None], 0
    )
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)
    upstream = torch.randn_like(actual)
    inputs = (values, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, inputs, upstream),
        rtol=2e-12,
        atol=2e-12,
    )
    perturbed = values.detach().masked_fill(padding[..., None], torch.nan)
    perturbed[1] += 8
    changed = layer(perturbed, perturbed, perturbed, k_padding_mask=padding)[0]
    torch.testing.assert_close(changed[0], actual[0], atol=0, rtol=0)


def test_asymmetric_grid_impulse_has_no_row_wrap_or_channel_leakage():
    layer = depthwise_config(
        grid_shape=(2, 3), special_tokens=1, bias_flag=False
    ).build()
    assert layer.convolution.bias is None
    with torch.no_grad():
        layer.convolution.weight.zero_()
        layer.convolution.weight[:, 0, 1, 0] = 1
        layer.convolution.weight[:, 0, 0, 1] = 2
    tokens = torch.zeros(7, 3)
    tokens[0] = torch.tensor([7.0, 2.0, -3.0])
    tokens[3, 1] = 1
    actual = layer(tokens, tokens, tokens)[0]
    expected = torch.zeros_like(tokens)
    expected[0] = tokens[0]
    expected[6, 1] = 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "train,padding_mode", [(False, None), (True, None), (False, "zeros")]
)
def test_causal_sequence_uses_past_only_and_supports_shorter_lengths(
    train, padding_mode
):
    layer = (
        depthwise_config(
            kernel_size=4,
            dilation=2,
            causal_attention_mask_flag=True,
            padding_mode=padding_mode,
            batch_first_flag=False,
            bias_flag=False,
        )
        .build()
        .double()
        .train(train)
    )
    with torch.no_grad():
        layer.convolution.weight.copy_(torch.arange(1, 13).view(3, 1, 4))
    x = torch.randn(2, 6, 3, dtype=torch.float64).transpose(0, 1).requires_grad_()
    actual = layer(x, x, x)[0]
    expected = tap_sum(
        x.transpose(0, 1), layer.convolution.weight, None, (6,), "zeros", 2, True
    )
    torch.testing.assert_close(actual, expected.transpose(0, 1), rtol=2e-13, atol=2e-13)
    changed = x.detach().clone()
    changed[3:] += 40
    torch.testing.assert_close(
        actual[:3], layer(changed, changed, changed)[0][:3], rtol=0, atol=0
    )
    gradient = torch.autograd.grad(actual[2, 0, 1], x)[0]
    assert not gradient[3:].any()
    assert not gradient[:, 1].any()
    assert gradient[0, 0, 1] != 0
    singleton = x[:1]
    torch.testing.assert_close(layer(singleton, singleton, singleton)[0], actual[:1])


def test_circular_padding_may_wrap_a_short_sequence_exactly_once():
    layer = depthwise_config(
        kernel_size=5, padding_mode="circular", bias_flag=False
    ).build()
    with torch.no_grad():
        layer.convolution.weight.fill_(1)
    tokens = torch.arange(6.0).reshape(2, 3)
    expected = 3 * tokens + 2 * tokens.flip(0)
    torch.testing.assert_close(layer(tokens, tokens, tokens)[0], expected)


@pytest.mark.parametrize("grid", [None, (2, 3)])
def test_special_tokens_can_read_the_mean_of_valid_convolved_patches(grid):
    layer = (
        depthwise_config(
            grid_shape=grid,
            special_tokens=1,
            special_token_pool_flag=True,
            kernel_size=1,
        )
        .build()
        .double()
    )
    values = torch.arange(42, dtype=torch.float64).reshape(2, 7, 3).requires_grad_()
    padding = torch.tensor(
        [[False, True, False, False, True, False, True], [False] + [True] * 6]
    )
    actual = layer(values, values, values, k_padding_mask=padding)[0]
    valid = values[0, [2, 3, 5]]
    expected = (
        valid.mean(0) * layer.convolution.weight.flatten() + layer.convolution.bias
    )
    torch.testing.assert_close(actual[0, 0], expected)
    assert not actual[1].any()
    gradients = torch.autograd.grad(actual[:, 0].sum(), values)[0]
    assert gradients[0, [2, 3, 5]].abs().sum() > 0
    assert not gradients[padding].any() and not gradients[:, 0].any()


def test_single_valid_patch_is_copied_exactly_to_the_pooled_prefix():
    layer = (
        depthwise_config(
            kernel_size=1,
            special_tokens=1,
            special_token_pool_flag=True,
            bias_flag=False,
        )
        .build()
        .double()
    )
    with torch.no_grad():
        layer.convolution.weight.fill_(1)
    values = torch.full((3, 3), 1 + 2**-31, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor([False, True, False])
    pooled = layer(values, values, values, k_padding_mask=padding)[0][0]
    torch.testing.assert_close(pooled, values[2], atol=0, rtol=0)
    gradient = torch.autograd.grad(pooled.sum(), values)[0]
    assert not gradient[:2].any() and gradient[2].eq(1).all()


def test_half_precision_shared_prefix_gradients_match_with_all_valid_mask():
    layer = depthwise_config(
        kernel_size=1,
        special_tokens=2,
        special_token_pool_flag=True,
        bias_flag=False,
        target_dtype=torch.float16,
    ).build()
    with torch.no_grad():
        layer.convolution.weight.fill_(1)
    values = torch.ones(5, 3, dtype=torch.float16, requires_grad=True)
    # A half-ULP contribution tests whether both paths share a half-precision
    # prefix before broadcasting its gradient across three valid patches.
    upstream = values.new_tensor([1, 2**-11])[:, None].expand(2, 3)
    mask = torch.zeros(5, dtype=torch.bool)
    unmasked = layer(values, values, values)[0][:2]
    masked = layer(values, values, values, k_padding_mask=mask)[0][:2]
    expected = torch.autograd.grad(unmasked, values, upstream)[0]
    actual = torch.autograd.grad(masked, values, upstream)[0]
    assert expected[2:].ne(0).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compatible_template_overrides_and_checkpoint_restore_invoke_the_child_once():
    from emperor.attention import DepthwiseMixerConfig

    cfg = depthwise_config(kernel_size=5, bias_flag=True, special_tokens=1)
    overrides = DepthwiseMixerConfig(kernel_size=3, bias_flag=False, special_tokens=0)
    layer, restored = cfg.build(overrides), cfg.build(overrides)
    assert cfg.kernel_size == 5 and cfg.bias_flag and cfg.special_tokens == 1
    assert layer.convolution.kernel_size == (3,) and layer.convolution.bias is None
    assert layer.convolution.weight is not restored.convolution.weight
    restored.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(1, 4, 3)
    calls = []

    def record(module, args, output):
        calls.append(tuple(output.shape))

    with layer.convolution.register_forward_hook(record):
        actual = layer(x, x, x)[0]
    assert calls == [(1, 3, 4)]
    torch.testing.assert_close(actual, restored(x, x, x)[0], atol=0, rtol=0)


_ERRORS = {
    "kernel_size": "kernel_size must be a positive integer.",
    "centered": "A centered kernel_size must be odd.",
    "dilation": "dilation must be a positive integer.",
    "special_tokens": "special_tokens must be a nonnegative integer.",
    "empty": "special_tokens must leave at least one token to convolve.",
    "grid_shape": "grid_shape requires a tuple of two positive integers.",
    "coverage": "grid_shape must cover every token after the special_tokens prefix.",
    "causal": "A causal depthwise mixer requires a 1-D sequence, zero padding and no prefix pooling.",
    "padding_mode": "padding_mode must be zeros, replicate, reflect or circular.",
    "reflect": "reflect padding must be smaller than each spatial dimension.",
    "circular": "circular padding may wrap each spatial dimension at most once.",
    "bias_flag": "bias_flag must be a bool.",
    "special_token_pool_flag": "special_token_pool_flag must be a bool.",
    "pool_without_prefix": "special_token_pool_flag requires special_tokens > 0.",
}


@pytest.mark.parametrize(
    "settings,reason",
    [
        ({"kernel_size": 0}, "kernel_size"),
        ({"kernel_size": True}, "kernel_size"),
        ({"kernel_size": 2}, "centered"),
        ({"dilation": 0}, "dilation"),
        ({"dilation": False}, "dilation"),
        ({"special_tokens": -1}, "special_tokens"),
        ({"special_tokens": 7}, "empty"),
        ({"special_tokens": True}, "special_tokens"),
        ({"grid_shape": (1, 2, 3)}, "grid_shape"),
        ({"grid_shape": (2, 0)}, "grid_shape"),
        ({"grid_shape": (True, 7)}, "grid_shape"),
        ({"grid_shape": [1, 7]}, "grid_shape"),
        ({"grid_shape": (2, 3)}, "coverage"),
        ({"grid_shape": (1, 7), "causal_attention_mask_flag": True}, "causal"),
        ({"padding_mode": "replicate", "causal_attention_mask_flag": True}, "causal"),
        ({"padding_mode": "other"}, "padding_mode"),
        ({"padding_mode": 1}, "padding_mode"),
        ({"padding_mode": "reflect", "grid_shape": (1, 7)}, "reflect"),
        (
            {"padding_mode": "circular", "grid_shape": (1, 7), "kernel_size": 5},
            "circular",
        ),
        ({"bias_flag": 1}, "bias_flag"),
        ({"special_token_pool_flag": 1}, "special_token_pool_flag"),
        ({"special_token_pool_flag": True}, "pool_without_prefix"),
        (
            {
                "special_token_pool_flag": True,
                "special_tokens": 1,
                "causal_attention_mask_flag": True,
            },
            "causal",
        ),
    ],
)
def test_invalid_depthwise_options_fail_before_initialization(settings, reason):
    cfg = depthwise_config(**settings)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)) as error:
        cfg.build()
    assert str(error.value) == _ERRORS[reason]
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"grid_shape": (1, 7)}, "coverage"),
        ({"special_tokens": 2}, "empty"),
        ({"kernel_size": 5, "padding_mode": "reflect"}, "reflect"),
        ({"kernel_size": 7, "padding_mode": "circular"}, "circular"),
    ],
)
def test_short_physical_lengths_are_checked_before_convolution(options, reason):
    layer = depthwise_config(**options).build()
    x = torch.zeros(2, 2, 3)
    with pytest.raises(ValueError) as validation:
        layer.validate_attention_masks(x, x, None, None)
    with pytest.raises(ValueError) as forward:
        layer(x, x, x)
    assert str(validation.value) == str(forward.value) == _ERRORS[reason]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_pooling_precision_and_all_valid_padding_agree(dtype):
    # A naive half-precision sum of the six patches would overflow.
    layer = depthwise_config(
        special_tokens=1,
        special_token_pool_flag=True,
        grid_shape=(2, 3),
        kernel_size=1,
        target_dtype=dtype,
        bias_flag=False,
    ).build()
    with torch.no_grad():
        layer.convolution.weight.fill_(1)
    values = torch.full((2, 7, 3), 16384, dtype=dtype, requires_grad=True)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    output = layer(values, values, values)[0]
    masked = layer(values, values, values, k_padding_mask=mask)[0]
    assert output.dtype == masked.dtype == dtype
    torch.testing.assert_close(output, values, atol=0, rtol=0)
    torch.testing.assert_close(masked, values, atol=0, rtol=0)
    gradients = torch.autograd.grad(masked[:, 0].sum(), values)[0]
    assert torch.isfinite(gradients).all() and not gradients[:, 0].any()


def test_2d_dilation_and_prefix_pooling_with_multiple_special_tokens():
    layer = (
        depthwise_config(
            sequence_length=14,
            special_tokens=2,
            grid_shape=(3, 4),
            dilation=2,
            special_token_pool_flag=True,
            bias_flag=False,
        )
        .build()
        .double()
    )
    values = torch.arange(42, dtype=torch.float64).reshape(1, 14, 3)
    with torch.no_grad():
        layer.convolution.weight.zero_()
        layer.convolution.weight[:, 0, 0, 2] = 1
    patches = values[:, 2:].reshape(1, 3, 4, 3)
    expected = torch.zeros_like(patches)
    expected[:, 2, :2] = patches[:, 0, 2:]
    actual = layer(values, values, values)[0]
    torch.testing.assert_close(actual[:, 2:], expected.flatten(1, 2))
    torch.testing.assert_close(
        actual[:, :2], expected.mean((1, 2))[:, None].expand(-1, 2, -1)
    )
