"""Independent numerical contracts for the public supervision losses."""

import math
from copy import deepcopy
from types import ModuleType

import pytest
import torch

from emperor.supervision import LossConfig
from emperor.supervision import SupervisionLossOptions as Loss
from model_runtime.packages.configuration import (
    parse_config_value,
    serialize_config_value,
)


@pytest.mark.parametrize(
    ("option", "expected", "gradient"),
    [
        (Loss.L1, 1.5, (0.5, -0.5)),
        (Loss.MSE, 2.5, (1.0, -2.0)),
        (Loss.SMOOTH_L1, 1.0, (0.5, -0.5)),
        (Loss.HUBER, 1.0, (0.5, -0.5)),
        (Loss.COSINE, 1.0, (0.0, -1.0)),
        (Loss.EUCLIDEAN, math.sqrt(5), (1 / math.sqrt(5), -2 / math.sqrt(5))),
        (
            Loss.LOG_COSH,
            (math.log(math.cosh(1)) + math.log(math.cosh(2))) / 2,
            (math.tanh(1) / 2, -math.tanh(2) / 2),
        ),
    ],
)
def test_real_vector_loss_and_prediction_gradient(option, expected, gradient):
    prediction = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    target = torch.tensor([[[0.0, 2.0]]], requires_grad=True)
    loss = option(prediction, target)
    torch.testing.assert_close(loss, torch.tensor([[expected]]))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[gradient]]))
    assert target.grad.abs().sum() > 0


def test_threshold_units_and_zero_override():
    prediction = torch.tensor([[0.5, 3.0]], requires_grad=True)
    target = torch.zeros_like(prediction)
    smooth = LossConfig(option=Loss.SMOOTH_L1, beta=2.0)
    huber = LossConfig(option=Loss.HUBER, delta=2.0)
    torch.testing.assert_close(smooth(prediction, target), torch.tensor([1.03125]))
    torch.testing.assert_close(huber(prediction, target), torch.tensor([2.0625]))
    absolute = LossConfig(option=Loss.SMOOTH_L1, beta=0.0)
    torch.testing.assert_close(absolute(prediction, target), torch.tensor([1.75]))


@pytest.mark.parametrize("temperature", [1.0, 2.5])
@pytest.mark.parametrize("option", [Loss.KL_DIVERGENCE, Loss.JS_DIVERGENCE])
def test_soft_logits_analytic_values_and_joint_gradients(option, temperature):
    # Student P=(1/2, 1/2), teacher Q=(3/4, 1/4), mixture M=(5/8, 3/8).
    prediction = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    target = torch.tensor(
        [[temperature * math.log(3), 0.0]], dtype=torch.float64, requires_grad=True
    )
    criterion = LossConfig(option=option, temperature=temperature)
    if option is Loss.KL_DIVERGENCE:
        expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        student_derivative = -0.25
        teacher_derivative = 0.75 * 0.25 * math.log(3)
    else:
        expected = (
            0.75 * math.log(6 / 5)
            + 0.25 * math.log(2 / 3)
            + 0.5 * math.log(4 / 5)
            + 0.5 * math.log(4 / 3)
        ) / 2
        student_derivative = 0.5 * 0.25 * math.log(3 / 5)
        teacher_derivative = 0.5 * 0.75 * 0.25 * math.log(9 / 5)
    result = criterion(prediction, target)
    assert result.dtype == torch.float64 and result.shape == (1,)
    assert result.item() == pytest.approx(expected * temperature**2, abs=1e-12)
    result.backward()
    for vector, derivative in (
        (prediction, student_derivative),
        (target, teacher_derivative),
    ):
        gradient = temperature * derivative
        torch.testing.assert_close(
            vector.grad, torch.tensor([[gradient, -gradient]], dtype=torch.float64)
        )


def test_categorical_logits_reduce_only_the_class_axis():
    prediction = torch.tensor(
        [[[math.log(3), 0.0], [0.0, math.log(3)]]], requires_grad=True
    )
    loss = Loss.CROSS_ENTROPY(prediction, torch.tensor([[0, 0]]))
    torch.testing.assert_close(loss, torch.tensor([[math.log(4 / 3), math.log(4)]]))
    loss.sum().backward()
    torch.testing.assert_close(
        prediction.grad, torch.tensor([[[-0.25, 0.25], [-0.75, 0.75]]])
    )


def test_binary_logits_accept_soft_targets():
    prediction = torch.tensor([[math.log(3), 0.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.25]], requires_grad=True)
    loss = Loss.BINARY_CROSS_ENTROPY(prediction, target)
    torch.testing.assert_close(loss, torch.tensor([math.log(8 / 3) / 2]))
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[-0.125, 0.125]]))
    torch.testing.assert_close(target.grad, torch.tensor([[-math.log(3) / 2, 0.0]]))


def test_ranking_takes_live_score_differences_and_signed_targets():
    first = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    second = torch.tensor([[0.0], [3.0], [0.0]], requires_grad=True)
    target = torch.tensor([[1.0], [-1.0], [-1.0]])
    criterion = LossConfig(option=Loss.MARGIN_RANKING, margin=0.0)
    result = criterion(first - second, target)
    torch.testing.assert_close(result, torch.tensor([0.0, 0.0, 3.0]))
    result.sum().backward()
    torch.testing.assert_close(first.grad, torch.tensor([[0.0], [0.0], [1.0]]))
    torch.testing.assert_close(second.grad, -first.grad)


def test_mixed_loss_keeps_independent_weights_and_child_settings():
    template = LossConfig(
        terms=(
            LossConfig(option=Loss.COSINE, weight=0.7),
            LossConfig(option=Loss.SMOOTH_L1, beta=2.0, weight=0.3),
        )
    )
    original = deepcopy(template)
    mixed = LossConfig.resolve(template, Loss.MSE)
    other = LossConfig.resolve(template, Loss.MSE)
    assert template == original
    assert mixed.terms[0] is not other.terms[0]
    assert mixed.options == (Loss.COSINE, Loss.SMOOTH_L1)
    template.terms[1].weight = 0.0
    prediction = torch.tensor([[1.0, 0.0]], requires_grad=True)
    target = torch.tensor([[0.0, 2.0]])
    result = mixed(prediction, target)
    torch.testing.assert_close(result, torch.tensor([0.7 + 0.3 * 0.625]))
    result.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([[0.075, -0.85]]))
    assert other(prediction, target).item() == result.item()
    torch.testing.assert_close(template(prediction, target), torch.tensor([0.7]))


def test_enum_and_nested_mixture_round_trip_through_runtime_codec():
    module = ModuleType("loss_test")
    module.LossConfig = LossConfig
    module.SupervisionLossOptions = Loss
    module.__annotations__ = {"LOSS": LossConfig | Loss | None}
    for criterion in (
        Loss.KL_DIVERGENCE,
        LossConfig(
            terms=(
                LossConfig(option=Loss.KL_DIVERGENCE, temperature=2.0, weight=0.4),
                LossConfig(option=Loss.JS_DIVERGENCE, weight=0.6),
            )
        ),
    ):
        encoded = serialize_config_value(criterion)
        assert parse_config_value(module, "LOSS", encoded) == criterion
    assert LossConfig.resolve(None, Loss.LOG_COSH).options == (Loss.LOG_COSH,)
    assert LossConfig.resolve(Loss.MSE, Loss.LOG_COSH).options == (Loss.MSE,)


def test_plain_json_term_arrays_resolve_to_independent_immutable_order():
    module = ModuleType("mixed_loss")
    module.LossConfig = LossConfig
    module.SupervisionLossOptions = Loss
    module.__annotations__ = {"LOSS": LossConfig | Loss | None}
    encoded = """{"type":"LossConfig","terms":[
        {"type":"LossConfig","option":"SupervisionLossOptions.L1","weight":0.2},
        {"type":"LossConfig","option":"SupervisionLossOptions.MSE","weight":0.8}
    ]}"""
    parsed = parse_config_value(module, "LOSS", encoded)
    mixed = LossConfig.resolve(parsed, Loss.COSINE)
    assert isinstance(parsed.terms, list)
    assert isinstance(mixed.terms, tuple)
    assert mixed.options == (Loss.L1, Loss.MSE)
    torch.testing.assert_close(
        mixed(torch.tensor([2.0]), torch.tensor([0.0])), torch.tensor(3.6)
    )


@pytest.mark.parametrize("option", list(Loss))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_noncontiguous_extreme_inputs_and_empty_batches(option, dtype):
    prediction = torch.tensor([[1000.0, -1000.0], [-700.0, 700.0]], dtype=dtype).T
    target = -prediction
    if option is Loss.CROSS_ENTROPY:
        target = torch.tensor([1, 0])
    if option is Loss.BINARY_CROSS_ENTROPY:
        target = (target > 0).to(dtype)
    if option is Loss.MARGIN_RANKING:
        prediction = prediction[:, :1]
        target = target[:, :1].sign()
    prediction.requires_grad_()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        losses = option(prediction, target)
        empty = option(prediction[:0], target[:0])
    assert losses.shape == (2,) and losses.dtype == torch.float32
    assert losses.isfinite().all() and (losses >= 0).all()
    assert empty.shape == (0,) and empty.requires_grad
    (losses.sum() + empty.sum()).backward()
    assert prediction.grad.isfinite().all()


def test_cosine_default_is_safe_at_zero_for_half_precision():
    prediction = torch.zeros(2, 3, dtype=torch.float16, requires_grad=True)
    result = Loss.COSINE(prediction, torch.ones_like(prediction))
    torch.testing.assert_close(result, torch.ones(2))
    result.sum().backward()
    assert prediction.grad.isfinite().all()


def test_log_cosh_retains_small_errors_with_large_outliers():
    errors = torch.tensor([1e-5, -0.0001, 0.1, 1000.0], requires_grad=True)
    result = Loss.LOG_COSH(errors[:, None], torch.zeros(4, 1))
    expected = torch.tensor([5e-11, 5e-9, math.log(math.cosh(0.1)), 1000 - math.log(2)])
    torch.testing.assert_close(result, expected, rtol=2e-6, atol=0)
    result.sum().backward()
    torch.testing.assert_close(errors.grad, errors.detach().tanh(), rtol=2e-6, atol=0)


@pytest.mark.parametrize("option", [Loss.KL_DIVERGENCE, Loss.JS_DIVERGENCE])
def test_nearly_equal_logits_retain_small_discrepancies_and_gradients(option):
    logits = torch.tensor([[1e-4, 0.0, 0.0]], requires_grad=True)
    teacher = torch.zeros_like(logits)
    small_loss = option(logits, teacher)
    expected = option(logits.double(), teacher.double())
    torch.testing.assert_close(small_loss, expected.float(), rtol=0.005, atol=0)
    small_loss.backward()
    assert logits.grad[0, 0] > 0


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        ("wrong", "option"),
        (LossConfig(option=Loss.COSINE, temperature=1.0), "temperature"),
        (LossConfig(option=Loss.SMOOTH_L1, beta=-1), "beta"),
        (LossConfig(option=Loss.HUBER, delta=0), "delta"),
        (LossConfig(option=Loss.KL_DIVERGENCE, temperature=0), "temperature"),
        (LossConfig(option=Loss.JS_DIVERGENCE, temperature=math.nan), "temperature"),
        (LossConfig(option=Loss.MARGIN_RANKING, margin=-1), "margin"),
        (LossConfig(option=Loss.HUBER, delta=True), "delta"),
        (LossConfig(option=Loss.MSE, weight=0.3), "weight"),
        (LossConfig(terms=()), "terms"),
        (LossConfig(terms=(Loss.L1,)), "terms"),
        (LossConfig(option=Loss.L1, terms=(LossConfig(option=Loss.MSE),)), "terms"),
        (LossConfig(terms=(LossConfig(option=Loss.L1, weight=-1),)), "weight"),
        (LossConfig(terms=(LossConfig(option=Loss.L1, weight=0),)), "weight"),
        (LossConfig(terms=(LossConfig(option=Loss.L1, weight=math.inf),)), "weight"),
        (LossConfig(terms=(LossConfig(terms=(LossConfig(option=Loss.L1),)),)), "terms"),
        (
            LossConfig(
                terms=(
                    LossConfig(option=Loss.L1),
                    LossConfig(option=Loss.CROSS_ENTROPY),
                )
            ),
            "compatible",
        ),
    ],
)
def test_invalid_config_reports_location_before_allocating(invalid, field):
    rng = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=rf"layer\.loss.*{field}"):
        LossConfig.resolve(invalid, Loss.MSE, location="layer.loss")
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize(
    ("option", "prediction", "target", "message"),
    [
        (Loss.MSE, None, torch.ones(1), "tensors"),
        (Loss.MSE, torch.ones(1, device="meta"), torch.ones(1), "device"),
        (Loss.MSE, torch.ones(1, dtype=torch.long), torch.ones(1), "floating"),
        (Loss.MSE, torch.ones(1, 2), torch.ones(2), "shape"),
        (Loss.MSE, torch.ones(1, 2), torch.ones(1, 2, dtype=torch.long), "floating"),
        (Loss.MSE, torch.ones(1, 0), torch.ones(1, 0), "axis"),
        (Loss.MSE, torch.tensor(1.0), torch.tensor(1.0), "axis"),
        (Loss.MSE, torch.tensor([math.nan]), torch.zeros(1), "finite"),
        (Loss.KL_DIVERGENCE, torch.ones(2, 1), torch.ones(2, 1), "class"),
        (Loss.CROSS_ENTROPY, torch.ones(2, 3), torch.tensor([1, 3]), "class"),
        (Loss.CROSS_ENTROPY, torch.ones(2, 3), torch.ones(2), "integer"),
        (Loss.BINARY_CROSS_ENTROPY, torch.ones(2), torch.tensor([1.1, 0.0]), "probab"),
        (Loss.MARGIN_RANKING, torch.ones(1, 1), torch.zeros(1, 1), "signed"),
        (Loss.MARGIN_RANKING, torch.ones(1, 2), torch.ones(1, 2), "singleton"),
    ],
)
def test_invalid_inputs_reject_unsafe_broadcasts_and_target_domains(
    option, prediction, target, message
):
    with pytest.raises((TypeError, ValueError), match=f"{option.name}.*{message}"):
        option(prediction, target)


def test_substituted_validator_controls_resolution_and_runtime():
    class StrictValidator(LossConfig.VALIDATOR):
        @classmethod
        def validate_config(cls, cfg, *, location="supervision.loss") -> None:
            super().validate_config(cfg, location=location)
            if cfg.option is Loss.MSE:
                raise ValueError(f"{location} rejects MSE")

    class StrictLossConfig(LossConfig):
        VALIDATOR = StrictValidator

    with pytest.raises(ValueError, match="rejects MSE"):
        StrictLossConfig.resolve(None, Loss.MSE)
    with pytest.raises(ValueError, match="rejects MSE"):
        StrictLossConfig(option=Loss.MSE)(torch.ones(1), torch.ones(1))


def test_below_cosine_norm_floor_uses_the_derivative_of_its_forward_value():
    x = torch.tensor([[5.0e-5, 0.0]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    loss = Loss.COSINE(x, target)
    torch.testing.assert_close(loss, torch.tensor([0.5], dtype=torch.float64))
    (gradient,) = torch.autograd.grad(loss.sum(), x)
    torch.testing.assert_close(
        gradient, torch.tensor([[-10000.0, 0.0]], dtype=torch.float64)
    )
    assert torch.autograd.gradcheck(Loss.COSINE, (x, target), eps=1.0e-9)
