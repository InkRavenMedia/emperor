"""Numerical references for local token groups and orthonormal spectral slots."""

from copy import deepcopy

import pytest
import torch
from scipy.fft import dct, idct

from emperor.attention import AttentionLayerState
from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    DecoderOptions,
    LocalPoolConfig,
    LocalPoolOptions,
    LocalProjectionConfig,
    PatchLayoutConfig,
    RestorationOptions,
    SpectralConfig,
)
from emperor.layers import ActivationOptions, AdditiveResidualConfig, LayerState
from emperor.linears import LinearLayerConfig
from emperor.nn import ForwardSchedule
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig
from tests.unit.test_compression_token_mixer import adaptive_projection

_METHODS = (
    CompressionOptions.LOCAL_POOL,
    CompressionOptions.LOCAL_PROJECTION,
    CompressionOptions.SPECTRAL,
)


class _Rectify(torch.nn.Module):
    def __init__(self, inplace):
        super().__init__()
        self.rectify = torch.nn.ReLU(inplace=inplace)

    def forward(self, state):
        state.hidden = self.rectify(state.hidden)
        return state


@pytest.mark.parametrize("axis", list(CompressionAxisOptions))
@pytest.mark.parametrize("mode", [*LocalPoolOptions, "projection", "mixer"])
def test_inplace_slot_activation_preserves_backward_inputs(axis, mode):
    torch.manual_seed(29)
    stack = linear_stack_config(4)
    stack.apply_output_postprocessing_flag = True
    stack.layer_config.activation = ActivationOptions.RELU
    if mode == "projection":
        settings = dict(
            option=CompressionOptions.LOCAL_PROJECTION,
            method_config=LocalProjectionConfig(compression_model_config=stack),
        )
    elif mode == "mixer":
        settings = dict(
            option=CompressionOptions.TOKEN_MIXER,
            compression_model_config=stack,
            sequence_length=7 if axis is CompressionAxisOptions.SEQUENCE else None,
        )
    else:
        settings = dict(
            option=CompressionOptions.LOCAL_POOL,
            method_config=LocalPoolConfig(pooling=mode),
        )
    module = CompressionConfig(input_dim=4, max_slots=3, axis=axis, **settings).build()
    x = torch.randn(2, 7, 4, requires_grad=True)
    variables = (x, *module.parameters())
    expected = module(_Rectify(False), LayerState(x)).hidden
    gradients = torch.autograd.grad(expected.sum(), variables)
    actual = module(_Rectify(True), LayerState(x)).hidden
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), variables), gradients)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (LocalPoolOptions.MEAN, [-6.0, -3.5, -1.5]),
        (LocalPoolOptions.MAX, [-5.0, -3.0, -1.0]),
        (LocalPoolOptions.LEARNED, [-39 / 7, -10 / 3, -4 / 3]),
    ],
)
def test_local_pool_balances_groups_and_excludes_padding(mode, expected):
    module = (
        CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            method_config=LocalPoolConfig(pooling=mode),
            sequence_length=7,
            input_dim=1,
            max_slots=3,
        )
        .build()
        .double()
    )
    if mode is LocalPoolOptions.LEARNED:
        with torch.no_grad():
            module.logits.copy_(torch.tensor([1, 2, 4], dtype=torch.double).log())
    values = torch.arange(-7.0, 0, dtype=torch.double).view(1, 7, 1).requires_grad_()
    block = RecordingBlockConfig().build().double()
    output = module(block, LayerState(values, values.new_tensor(0.75)))
    assert output.loss.item() == 1
    expected_slots = values.new_tensor(expected).reshape(1, 3, 1)
    torch.testing.assert_close(block.calls[0].hidden, expected_slots)
    expected_output = expected_slots[:, [0, 0, 0, 1, 1, 2, 2]]
    torch.testing.assert_close(output.hidden, expected_output)
    output.hidden.sum().backward()
    assert torch.isfinite(values.grad).all()
    if mode is LocalPoolOptions.LEARNED:
        assert module.logits.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", LocalPoolOptions)
def test_explicit_group_size_controls_boundaries_even_below_the_slot_budget(mode):
    module = CompressionConfig(
        option=CompressionOptions.LOCAL_POOL,
        input_dim=1,
        max_slots=6,
        method_config=LocalPoolConfig(group_size=4, pooling=mode),
    ).build()
    values = torch.arange(9.0).reshape(1, 9, 1)
    block = RecordingBlockConfig().build()
    result = module(block, LayerState(values))
    expected = [3.0, 7.0, 8.0] if mode is LocalPoolOptions.MAX else [1.5, 5.5, 8.0]
    physical = values.new_tensor(expected).reshape(1, 3, 1)
    torch.testing.assert_close(block.calls[0].hidden, physical)
    torch.testing.assert_close(result.hidden, physical[:, [0, 0, 0, 0, 1, 1, 1, 1, 2]])


def test_local_interpolation_clamps_at_the_actual_group_centers():
    module = CompressionConfig(
        option=CompressionOptions.LOCAL_POOL,
        method_config=LocalPoolConfig(interpolation_flag=True),
        input_dim=1,
        max_slots=3,
    ).build()
    block = RecordingBlockConfig().build()
    values = torch.arange(7.0).reshape(1, 7, 1)
    result = module(block, LayerState(values)).hidden
    torch.testing.assert_close(result.flatten(), torch.tensor([1, 1, 2, 3, 4, 5, 5.5]))
    one = module(block, LayerState(values[:, :1])).hidden
    torch.testing.assert_close(one, values[:, :1])


def test_local_pool_maximum_splits_tied_gradients_only_among_valid_members():
    module = CompressionConfig(
        option=CompressionOptions.LOCAL_POOL,
        method_config=LocalPoolConfig(pooling=LocalPoolOptions.MAX),
        input_dim=1,
        max_slots=2,
    ).build()
    values = torch.tensor([0.0, -1.0, 0.0, -2.0, -2.0]).view(1, 5, 1).requires_grad_()
    result = module(torch.nn.Identity(), LayerState(values))
    result.hidden.sum().backward()
    torch.testing.assert_close(values.grad.flatten(), torch.tensor([1.5, 0, 1.5, 1, 1]))


@pytest.mark.parametrize("mode", [LocalPoolOptions.MEAN, LocalPoolOptions.LEARNED])
def test_local_pool_promotes_half_precision_group_sums(mode):
    module = (
        CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            method_config=LocalPoolConfig(pooling=mode),
            input_dim=1,
            max_slots=1,
        )
        .build()
        .half()
    )
    values = torch.full((2, 19, 1), 60_000.0, dtype=torch.float16)
    restored = module(torch.nn.Identity(), LayerState(values)).hidden
    torch.testing.assert_close(restored, values)


def test_local_projection_custom_models_preserve_order_and_gradients():
    compression_model = linear_stack_config(11)
    compression_model.num_layers = 2
    compression_model.layer_config.activation = ActivationOptions.GELU
    settings = LocalProjectionConfig(
        group_size=3,
        compression_model_config=compression_model,
        decompression_model_config=LinearLayerConfig(bias_flag=False),
    )
    saved = deepcopy(settings)
    config = CompressionConfig(
        option=CompressionOptions.LOCAL_PROJECTION,
        method_config=settings,
        input_dim=5,
        max_slots=3,
    )
    module = config.build().double()
    assert settings == saved
    other = config.build().double()
    other.load_state_dict(module.state_dict(), strict=True)
    source = torch.randn(2, 5, 7, dtype=torch.double, requires_grad=True)
    tokens = source.transpose(1, 2)
    block = RecordingBlockConfig().build().double()
    with torch.no_grad():
        block.scale.fill_(2.0)
    result = module(block, LayerState(tokens))
    packed = tokens.new_zeros(2, 3, 3, 5)
    packed[:, 0] = tokens[:, :3]
    packed[:, 1] = tokens[:, 3:6]
    packed[:, 2, :1] = tokens[:, 6:]
    first, second = module.compression_model.model
    hidden = torch.nn.functional.gelu(packed.flatten(2) @ first.model.weight_params)
    slots = hidden @ second.model.weight_params
    expanded = 2 * slots @ module.decompression_model.model.weight_params
    expected = expanded.reshape(2, 9, 5)[:, :7]
    torch.testing.assert_close(block.calls[0].hidden, slots)
    torch.testing.assert_close(result.hidden, expected)
    targets = (source, *module.parameters())
    actual_grads = torch.autograd.grad(result.hidden.square().sum(), targets)
    expected_grads = torch.autograd.grad(expected.square().sum(), targets)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference)
        assert actual.abs().sum() > 0


def test_local_projection_validates_expansion_before_allocating_encoder():
    template = linear_stack_config(5)
    template.layer_config.residual_config = AdditiveResidualConfig()
    config = CompressionConfig(
        option=CompressionOptions.LOCAL_PROJECTION,
        method_config=LocalProjectionConfig(decompression_model_config=template),
        input_dim=5,
        max_slots=3,
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="residual"):
        config.build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


@pytest.mark.parametrize(
    "restoration",
    [
        {"decoder_option": DecoderOptions.CROSS_ATTENTION},
        {"decoder_option": DecoderOptions.TOKEN_FUSER},
        {"restoration_option": RestorationOptions.PRESERVE_AND_APPEND},
    ],
)
def test_local_projection_avoids_unused_expansion_for_other_decoders(restoration):
    module = CompressionConfig(
        option=CompressionOptions.LOCAL_PROJECTION,
        input_dim=5,
        max_slots=3,
        sequence_length=7,
        **restoration,
    ).build()
    assert not any(
        name.startswith("decompression_model.") for name in module.state_dict()
    )
    block = RecordingBlockConfig().build()
    values = torch.randn(2, 7, 5, requires_grad=True)
    restored = module(block, LayerState(values)).hidden
    assert restored.shape == values.shape
    assert block.calls[0].hidden.shape == (2, 3, 5)
    if "restoration_option" in restoration:
        torch.testing.assert_close(restored[:, :3], block.calls[0].hidden)
    restored.square().sum().backward()
    assert torch.isfinite(values.grad).all()
    assert module.compression_model.model.weight_params.grad.abs().sum() > 0


def test_local_projection_adaptive_rows_and_schedules_agree_across_batching():
    template = adaptive_projection()
    module = (
        CompressionConfig(
            option=CompressionOptions.LOCAL_PROJECTION,
            method_config=LocalProjectionConfig(
                compression_model_config=template,
                decompression_model_config=template,
            ),
            sequence_length=7,
            input_dim=5,
            max_slots=3,
        )
        .build()
        .double()
    )
    serial = deepcopy(module)
    assert (
        module.compression_model.cfg.input_dim
        == module.decompression_model.cfg.output_dim
        == 15
    )
    values = torch.randn(4, 7, 5, dtype=torch.double, requires_grad=True)
    block = torch.nn.Identity()
    together = module(block, LayerState(values)).hidden
    separate = torch.cat(
        [serial(block, LayerState(row)).hidden for row in values.split(1)]
    )
    torch.testing.assert_close(together, separate)
    torch.testing.assert_close(module.state_dict(), serial.state_dict())
    direction = torch.randn_like(together)
    actual = torch.autograd.grad(
        together, (values, *module.parameters()), direction, allow_unused=True
    )
    reference = torch.autograd.grad(
        separate, (values, *serial.parameters()), direction, allow_unused=True
    )
    torch.testing.assert_close(actual, reference)
    assert actual[0].abs().sum() > 0
    assert [
        step.item()
        for name, step in module.named_buffers()
        if name.endswith("decay_step")
    ] == [3] * 4
    with ForwardSchedule.freeze():
        reordered = module(block, LayerState(values.flip(0))).hidden
        torch.testing.assert_close(
            reordered, module(block, LayerState(values)).hidden.flip(0)
        )


@pytest.mark.parametrize(
    "method", [CompressionOptions.LOCAL_POOL, CompressionOptions.LOCAL_PROJECTION]
)
def test_long_groups_with_implicit_width_cover_every_position(method):
    pool = method is CompressionOptions.LOCAL_POOL
    module = (
        CompressionConfig(
            option=method,
            input_dim=1,
            max_slots=1,
            method_config=LocalPoolConfig(pooling=LocalPoolOptions.LEARNED)
            if pool
            else None,
        )
        .build()
        .double()
    )
    weights = torch.tensor([1, 2, 3, 4], dtype=torch.double) / 10
    with torch.no_grad():
        if pool:
            module.logits.copy_(weights.log())
        else:
            module.compression_model.model.weight_params.copy_(weights[:, None])
            module.compression_model.model.bias_params.zero_()
            module.decompression_model.model.weight_params.copy_(weights[None, :])
            module.decompression_model.model.bias_params.zero_()
    tokens = torch.arange(10.0, dtype=torch.double).view(1, 10, 1).requires_grad_()
    block = RecordingBlockConfig().build().double()
    result = module(block, LayerState(tokens))
    # Consecutive subgroups of sizes 3, 2, 3 and 2, each represented by its mean.
    slot = tokens.new_tensor([1, 3.5, 6, 8.5]) @ weights
    torch.testing.assert_close(block.calls[0].hidden.flatten(), slot[None])
    expected = slot.expand(10)
    if not pool:
        expected = expected * weights[[0, 0, 0, 1, 1, 2, 2, 2, 3, 3]]
    torch.testing.assert_close(result.hidden.flatten(), expected)
    result.hidden.sum().backward()
    assert (tokens.grad > 0).all()
    if pool:
        assert (module.logits.grad != 0).any()


@pytest.mark.parametrize("slots", [1, 3, 7, 9])
def test_spectral_against_scipy_dct_ii_and_adjoint(slots):
    module = (
        CompressionConfig(
            option=CompressionOptions.SPECTRAL,
            method_config=SpectralConfig(),
            input_dim=5,
            max_slots=slots,
        )
        .build()
        .double()
    )
    values = torch.randn(2, 5, 7, dtype=torch.double).transpose(1, 2).requires_grad_()
    block = RecordingBlockConfig().build().double()
    with torch.no_grad():
        block.scale.fill_(-0.75)
    restored = module(block, LayerState(values)).hidden
    encoded = dct(values.detach().numpy(), type=2, norm="ortho", axis=1)[:, :slots]
    torch.testing.assert_close(block.calls[0].hidden, torch.from_numpy(encoded))
    expected = idct(-0.75 * encoded, type=2, norm="ortho", n=7, axis=1)
    torch.testing.assert_close(restored, torch.from_numpy(expected))
    restored.square().sum().backward()
    torch.testing.assert_close(values.grad, -1.5 * torch.from_numpy(expected))
    if slots >= 7:
        torch.testing.assert_close(restored, -0.75 * values)


def test_spectral_keeps_prefix_outside_the_transformed_patch_axis():
    module = (
        CompressionConfig(
            option=CompressionOptions.SPECTRAL,
            input_dim=5,
            max_slots=2,
            patch_layout=PatchLayoutConfig(rows=2, columns=3, prefix_tokens=1),
        )
        .build()
        .double()
    )
    tokens = torch.randn(2, 7, 5, dtype=torch.double)
    block = RecordingBlockConfig().build().double()
    restored = module(block, LayerState(tokens)).hidden
    assert block.calls[0].hidden.shape == (2, 2, 5)
    torch.testing.assert_close(block.calls[0].hidden[:, 0], tokens[:, 0])
    torch.testing.assert_close(restored[:, 0], tokens[:, 0])
    patches = tokens[:, 1:]
    torch.testing.assert_close(
        restored[:, 1:], patches.mean(1, keepdim=True).expand_as(patches)
    )


@pytest.mark.parametrize("method", _METHODS)
def test_nested_calls_keep_their_own_restoration_layouts(method):
    module = CompressionConfig(option=method, input_dim=5, max_slots=3).build()
    block = torch.nn.Identity()
    outer = torch.randn(2, 7, 5, requires_grad=True)
    inner = torch.randn(1, 12, 5, requires_grad=True)
    expected = module(block, LayerState(outer)).hidden
    expected_inner = module(block, LayerState(inner)).hidden
    nested = []

    def run_inner(_block, _args):
        nested.append(module(torch.nn.Identity(), LayerState(inner)).hidden)

    with block.register_forward_pre_hook(run_inner):
        actual = module(block, LayerState(outer)).hidden
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(nested[0], expected_inner)
    actual.sum().backward()
    assert outer.grad.abs().sum() > 0 and inner.grad is None


@pytest.mark.parametrize("method", _METHODS)
def test_empty_and_all_masked_inputs_skip_the_block(method):
    module = CompressionConfig(option=method, input_dim=5, max_slots=3).build()
    block = RecordingBlockConfig().build()
    values = torch.randn(2, 7, 5, requires_grad=True)
    empty = module(block, LayerState(values[:, :0]))
    assert empty.hidden.shape == (2, 0, 5)
    masked = module(
        block,
        AttentionLayerState(
            hidden=values, key_padding_mask=torch.ones(2, 7, dtype=torch.bool)
        ),
    )
    assert masked.hidden.count_nonzero() == 0
    masked.hidden.sum().backward()
    assert values.grad.count_nonzero() == 0
    assert not block.calls


@pytest.mark.parametrize("method", _METHODS)
def test_local_and_spectral_masked_rows_use_only_valid_positions(method):
    module = CompressionConfig(option=method, input_dim=4, max_slots=3).build()
    tokens = torch.randn(3, 7, 4, requires_grad=True)
    padding = torch.tensor(
        [
            [False, True, False, False, True, False, False],
            [True, False, False, True, True, True, True],
            [True] * 7,
        ]
    )
    block = RecordingBlockConfig().build()
    result = module(block, AttentionLayerState(hidden=tokens, key_padding_mask=padding))
    assert [call.hidden.size(1) for call in block.calls] == [2, 3]
    for index in range(2):
        valid = tokens[index, ~padding[index]]
        expected = module(block, LayerState(valid)).hidden
        torch.testing.assert_close(result.hidden[index, ~padding[index]], expected)
    assert result.hidden[padding].count_nonzero() == 0
    result.hidden.sum().backward()
    assert tokens.grad[padding].count_nonzero() == 0


@pytest.mark.parametrize("method", _METHODS)
def test_local_and_spectral_feature_axis_is_independent_per_row(method):
    module = (
        CompressionConfig(
            axis=CompressionAxisOptions.FEATURE,
            option=method,
            input_dim=7,
            max_slots=3,
        )
        .build()
        .double()
    )
    values = torch.randn(2, 4, 7, dtype=torch.double, requires_grad=True)
    block = RecordingBlockConfig().build().double()
    restored = module(block, LayerState(values)).hidden
    assert block.calls[0].hidden.shape == (2, 4, 3)
    assert restored.shape == values.shape
    restored[0, 2].square().sum().backward()
    assert values.grad[0, 2].abs().sum() > 0
    assert values.grad[0, [0, 1, 3]].count_nonzero() == 0
    assert values.grad[1].count_nonzero() == 0


@pytest.mark.parametrize("method", _METHODS)
def test_causal_local_and_spectral_follow_prefixes_without_future_gradients(method):
    module = CompressionConfig(option=method, input_dim=4, max_slots=3).build()
    block = torch.nn.Identity()
    values = torch.randn(2, 7, 4, requires_grad=True)
    mask = torch.ones(7, 7, dtype=torch.bool).triu(1)
    causal = module(
        block, AttentionLayerState(hidden=values, attention_mask=mask)
    ).hidden
    for length in range(1, 8):
        prefix = module(block, LayerState(values[:, :length])).hidden
        torch.testing.assert_close(causal[:, length - 1], prefix[:, -1])
    changed = values.detach().clone()
    changed[:, 4:] += 10
    perturbed = module(block, AttentionLayerState(hidden=changed, attention_mask=mask))
    torch.testing.assert_close(causal[:, :4], perturbed.hidden[:, :4])
    causal[:, :4].sum().backward()
    assert values.grad[:, :4].abs().sum() > 0
    assert values.grad[:, 4:].count_nonzero() == 0


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_local_and_spectral_keep_dtype_and_finite_gradients(method, dtype):
    module = (
        CompressionConfig(option=method, input_dim=7, max_slots=3).build().to(dtype)
    )
    values = torch.randn(2, 7, 17, dtype=dtype).transpose(1, 2).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype is torch.float32):
        result = module(torch.nn.Identity(), LayerState(values))
    assert result.hidden.dtype == dtype and result.hidden.device == values.device
    assert torch.isfinite(result.hidden).all()
    result.hidden.float().square().sum().backward()
    for tensor in (values, *module.parameters()):
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize(
    ("method", "settings", "extra"),
    [
        (CompressionOptions.LOCAL_POOL, LocalPoolConfig(group_size=0), {}),
        (CompressionOptions.SPECTRAL, LocalPoolConfig(), {}),
        (CompressionOptions.LOCAL_POOL, LocalPoolConfig(pooling="mean"), {}),
        (CompressionOptions.LOCAL_POOL, LocalPoolConfig(interpolation_flag=0), {}),
        (
            CompressionOptions.LOCAL_POOL,
            LocalPoolConfig(interpolation_flag=True),
            {"decoder_option": DecoderOptions.TOKEN_FUSER},
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            LocalProjectionConfig(group_size=True),
            {},
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            LocalProjectionConfig(group_size=2),
            {"axis": CompressionAxisOptions.FEATURE},
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            LocalProjectionConfig(decompression_model_config=RecordingBlockConfig()),
            {},
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            LocalProjectionConfig(decompression_model_config=LinearLayerConfig()),
            {"decoder_option": DecoderOptions.TOKEN_FUSER},
        ),
        (
            CompressionOptions.LOCAL_PROJECTION,
            LocalProjectionConfig(decompression_model_config=LinearLayerConfig()),
            {
                "sequence_length": 7,
                "restoration_option": RestorationOptions.PRESERVE_AND_APPEND,
            },
        ),
    ],
)
def test_invalid_local_settings_rejected_before_allocation(method, settings, extra):
    config = CompressionConfig(
        option=method,
        method_config=settings,
        input_dim=7,
        max_slots=3,
        **extra,
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        config.build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_explicit_capacity_fails_before_wrapped_computation():
    module = CompressionConfig(
        option=CompressionOptions.LOCAL_PROJECTION,
        method_config=LocalProjectionConfig(group_size=2),
        input_dim=3,
        max_slots=2,
    ).build()
    block = RecordingBlockConfig().build()
    with pytest.raises(ValueError, match="group_size"):
        module(block, LayerState(torch.randn(1, 5, 3)))
    assert not block.calls
