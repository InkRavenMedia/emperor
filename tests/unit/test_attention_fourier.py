"""FNet values and vector-Jacobian products from explicit complex DFT matrices."""

import math

import pytest
import torch


def fourier_config(**settings):
    from emperor.attention import FourierMixerConfig

    return FourierMixerConfig(
        embedding_dim=5,
        sequence_length=3,
        batch_first_flag=True,
        **settings,
    )


def dft(size):
    indices = torch.arange(size, dtype=torch.float64)
    phase = (-2j * math.pi / size) * torch.outer(indices, indices)
    return torch.exp(phase)


def reference(tokens, norm, padding):
    samples = tokens.masked_fill(padding[..., None], 0).to(torch.complex128)
    length, width = samples.shape[-2:]
    scale = {
        "backward": 1,
        "ortho": math.sqrt(length * width),
        "forward": length * width,
    }
    transformed = dft(length) @ samples @ dft(width).T
    return (transformed.real / scale[norm]).masked_fill(padding[..., None], 0)


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("batch_first", [False, True])
def test_two_axis_dft_and_transpose_on_noncontiguous_masked_inputs(norm, batch_first):
    cfg = fourier_config(fft_norm=norm)
    cfg.batch_first_flag = batch_first
    layer = cfg.build().double()
    assert not list(layer.parameters())
    assert not list(layer.buffers())
    raw = torch.arange(60, dtype=torch.float64).view(2, 3, 10) / 29
    tokens = raw.sin()[..., ::2].requires_grad_()
    padding = torch.tensor([[False, True, False], [False, False, False]])
    bias = torch.zeros(2, 3, dtype=tokens.dtype).masked_fill(padding, -torch.inf)
    inputs = tokens if batch_first else tokens.transpose(0, 1)
    assert not inputs.is_contiguous()
    layer.validate_attention_masks(inputs, inputs, padding, None)
    outputs, weights, loss = layer(inputs, inputs, inputs, k_padding_mask=bias)
    assert weights is None and loss is None
    assert outputs.shape == inputs.shape
    actual = outputs if batch_first else outputs.transpose(0, 1)
    expected = reference(tokens, norm, padding)
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=2e-13)
    # The real DFT is symmetric over both axes. Both masks also transpose to themselves.
    upstream = torch.arange(30, dtype=tokens.dtype).cos().view_as(tokens)
    gradient = torch.autograd.grad(actual, tokens, upstream)[0]
    torch.testing.assert_close(
        gradient, reference(upstream, norm, padding), rtol=2e-13, atol=2e-13
    )


@pytest.mark.parametrize("train", [False, True])
def test_default_transform_preserves_batch_and_excluded_token_isolation(train):
    layer = fourier_config().build().train(train)
    inputs = torch.zeros(2, 3, 5)
    inputs[0, 1, 2] = 1
    inputs[1, 0, 0] = 1
    padding = torch.tensor([[False, False, True], [True, True, True]])
    output, _, _ = layer(inputs, inputs, inputs, k_padding_mask=padding)
    torch.testing.assert_close(output, reference(inputs, "backward", padding).float())
    altered = inputs.clone()
    altered[0, 2] = torch.nan
    altered[1] = torch.inf
    repeated = layer(altered, altered, altered, k_padding_mask=padding)[0]
    torch.testing.assert_close(repeated, output, rtol=0, atol=0)
    assert not output[1].any()
    assert output[0, 0, 0] == 1
    original = layer(inputs, inputs, inputs)[0]
    other = inputs.clone()
    other[1] += 10
    perturbed = layer(other, other, other)[0]
    torch.testing.assert_close(original[0], perturbed[0], rtol=0, atol=0)
    assert not torch.equal(original[1], perturbed[1])


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_unbatched_fourier_mixer_preserves_dtype_device_and_gradients(dtype):
    cfg = fourier_config(target_dtype=dtype)
    layer = cfg.build()
    inputs = (torch.arange(15).reshape(3, 5) / 5).to(dtype).requires_grad_()
    actual, _, _ = layer(inputs, inputs, inputs)
    assert actual.dtype == dtype and actual.device == inputs.device
    # Keeping a view of the complex spectrum would retain twice the output storage.
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
    expected = reference(inputs, "backward", torch.zeros(3, dtype=torch.bool)).to(dtype)
    torch.testing.assert_close(
        actual, expected, atol=2e-6 if dtype != torch.float64 else 2e-13, rtol=2e-6
    )
    assert torch.isfinite(torch.autograd.grad(actual.square().sum(), inputs)[0]).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_padding_does_not_copy_the_fft_work_buffer(dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    class PaddingTrace(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.masked_dtypes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.masked_fill.Scalar:
                self.masked_dtypes.append(args[0].dtype)
            return func(*args, **(kwargs or {}))

    layer = fourier_config().build()
    tokens = torch.arange(30, dtype=dtype).reshape(2, 3, 5).requires_grad_()
    padding = torch.tensor([[False, True, False], [True, True, True]])
    with PaddingTrace() as trace:
        actual = layer(tokens, tokens, tokens, k_padding_mask=padding)[0]
    # Padding the promoted real component would allocate another full-size
    # float32 buffer even though the FFT has finished.
    assert all(masked_dtype == dtype for masked_dtype in trace.masked_dtypes)
    assert actual.dtype == dtype and actual[0, 0, 0] == 70
    assert not actual[padding].any()
    gradient = torch.autograd.grad(actual[0, 0, 0], tokens)[0]
    torch.testing.assert_close(
        gradient, (~padding)[..., None].expand_as(tokens).to(dtype)
    )


def test_singleton_identity_and_physical_length_rejection():
    from emperor.attention import FourierMixerConfig

    layer = fourier_config().build(
        FourierMixerConfig(sequence_length=1, embedding_dim=1)
    )
    value = torch.tensor([[[7.25]]])
    torch.testing.assert_close(layer(value, value, value)[0], value)
    layer = fourier_config().build()
    short = torch.randn(2, 2, 5)
    with pytest.raises(ValueError, match="sequence_length"):
        layer.validate_attention_masks(short, short, None, None)
    with pytest.raises(ValueError, match="sequence_length"):
        layer(short, short, short)


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"fft_norm": "unit"}, "fft_norm must be backward, ortho or forward."),
        ({"fft_norm": False}, "fft_norm must be backward, ortho or forward."),
        (
            {"causal_attention_mask_flag": True},
            "A global Fourier transform cannot provide causal attention.",
        ),
    ],
)
def test_invalid_fourier_configuration_is_rejected(settings, message):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError) as error:
        fourier_config(**settings).build()
    assert str(error.value) == message
    assert torch.equal(before, torch.random.get_rng_state())


def test_fourier_rejects_pair_masks_cross_attention_and_static_context():
    layer = fourier_config().build()
    tokens = torch.randn(2, 3, 5)
    pair = torch.ones(3, 3, dtype=torch.bool)
    pair_error = r"^Token mixing does not support token-pair attention masks\.$"
    with pytest.raises(ValueError, match=pair_error):
        layer.validate_attention_masks(tokens, tokens, None, pair)
    with pytest.raises(ValueError, match=pair_error):
        layer(tokens, tokens, tokens, attention_mask=pair)
    with pytest.raises(
        ValueError,
        match=r"^Token mixing requires the same tensor object for q, k and v\.$",
    ):
        layer(tokens, tokens.clone(), tokens)
    with pytest.raises(
        ValueError, match=r"^Token mixing does not support static keys or values\.$"
    ):
        layer(tokens, tokens, tokens, static_v=tokens)


def test_transposed_padding_cannot_be_reshaped_into_other_samples():
    layer = fourier_config().build()
    tokens = torch.randn(2, 3, 5)
    padding = torch.tensor([[False, True, False], [True, False, False]]).T
    message = r"^key_padding_mask must match token batch, length and device\.$"
    with pytest.raises(ValueError, match=message):
        layer.validate_attention_masks(tokens, tokens, padding, None)
    with pytest.raises(ValueError, match=message):
        layer(tokens, tokens, tokens, k_padding_mask=padding)
