import math

import pytest
import torch
from torch import nn

from emperor.nn import GradientNorm


def _parameter(gradient):
    parameter = nn.Parameter(torch.empty_like(gradient))
    parameter.grad = gradient
    return parameter


@pytest.mark.parametrize("limit", [0.125, 5.0, 10.0])
def test_ordinary_norm_and_scaling_match_torch_exactly(limit):
    reference = _parameter(torch.tensor([3.0, -4.0]))
    actual = _parameter(reference.grad.clone())
    expected = nn.utils.clip_grad_norm_([reference], limit)
    measured = GradientNorm.measure([actual.grad])
    norm = GradientNorm.clip(iter([actual]), limit)
    torch.testing.assert_close(measured, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.grad, reference.grad, rtol=0, atol=0)


def test_absent_and_zero_gradients_remain_absent_and_zero():
    missing = nn.Parameter(torch.empty(2))
    assert GradientNorm.measure([missing.grad]).item() == 0
    assert GradientNorm.clip([missing], 1).item() == 0
    zero = _parameter(torch.zeros(3))
    assert GradientNorm.clip([zero, missing], 1).item() == 0
    assert missing.grad is None
    assert not zero.grad.any()


@pytest.mark.parametrize("limit", [-1.0, float("nan"), float("inf")])
def test_invalid_limit_does_not_mutate_gradients(limit):
    parameter = _parameter(torch.tensor([3.0, 4.0]))
    with pytest.raises(ValueError, match="limit"):
        GradientNorm.clip([parameter], limit)
    torch.testing.assert_close(parameter.grad, torch.tensor([3.0, 4.0]))


@pytest.mark.parametrize(
    "dtype, scale",
    [
        (torch.float16, 1.5e4),
        (torch.bfloat16, 1e30),
        (torch.float32, 1e30),
        (torch.float32, 8e37),
        (torch.float64, 1e200),
    ],
)
def test_extreme_norm_preserves_direction_and_storage(dtype, scale):
    source = torch.tensor([[3.0, 0.0], [-4.0, 0.0]], dtype=dtype) * scale
    first = _parameter(source[:, 0])
    second = _parameter(torch.tensor([-2.0], dtype=dtype) * scale)
    values = [first.grad[0].item(), first.grad[1].item(), second.grad.item()]
    expected = math.hypot(*values)
    measured = GradientNorm.measure([first.grad, second.grad])
    assert measured.item() == pytest.approx(expected)
    assert source[0, 0].item() == values[0]
    norm = GradientNorm.clip([first, second, _parameter(torch.empty(0))], 0.25)
    assert norm.item() == pytest.approx(expected)
    assert first.grad.data_ptr() == source.data_ptr()
    torch.testing.assert_close(
        torch.cat((first.grad, second.grad)),
        torch.tensor([v / expected * 0.25 for v in values], dtype=dtype),
    )


def test_true_norm_exceeding_float64_range_can_still_be_clipped():
    parameter = _parameter(torch.full((4,), 1e308, dtype=torch.float64))
    GradientNorm.clip([parameter], 1.0)
    torch.testing.assert_close(parameter.grad, torch.full_like(parameter.grad, 0.5))


def test_finite_scalar_norm_can_require_unrepresentable_clip_coefficient():
    parameter = _parameter(torch.tensor(-1e38))
    norm = GradientNorm.clip([parameter], 1e-10)
    assert norm.item() == pytest.approx(1e38)
    assert parameter.grad.item() == pytest.approx(-1e-10, abs=1e-16)


def test_substituted_gradient_validator_rejects_before_parameter_traversal():
    class RejectingValidator(GradientNorm.VALIDATOR):
        @staticmethod
        def validate_clip_limit(limit):
            raise RuntimeError(f"rejected limit {limit}")

    class RejectingGradientNorm(GradientNorm):
        VALIDATOR = RejectingValidator

    parameter = _parameter(torch.ones(3))
    parameters = iter([parameter])
    with pytest.raises(RuntimeError, match="rejected limit 1"):
        RejectingGradientNorm.clip(parameters, 1)
    assert next(parameters) is parameter
    assert torch.equal(parameter.grad, torch.ones(3))
