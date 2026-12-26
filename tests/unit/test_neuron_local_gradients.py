from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    IndependentFeedbackConfig,
    LocalLearningBatch,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    PreviousVisitSumConfig,
)
from emperor.neuron._feedback import NeuronFeedback
from emperor.neuron._learning import LocalLearningPass
from emperor.neuron._learning.memory import VisitMemory
from unit.test_neuron_visit_gradients import GradientRecorder


def _memory_receiver():
    receiver = nn.Module()
    receiver.feedback = NeuronFeedback(
        NeuronFeedbackConfig(
            feedback_option=NeuronFeedbackOptions.MEMORY,
            projections=IndependentFeedbackConfig(
                memory=LinearLayerConfig(bias_flag=True)
            ),
            memory=PreviousVisitSumConfig(weight=0.4),
        ),
        width=3,
    ).double()
    return receiver


@pytest.mark.parametrize(
    ("dtype", "scale", "tokens"),
    [
        (torch.float32, 1.0, 1),
        (torch.float32, 0.0, 1),
        (torch.float32, 1e30, 1),
        (torch.float32, 1e-30, 1),
        (torch.float32, 1e-22, 1),
        (torch.float64, 1e200, 1),
        (torch.float64, 1e-200, 1),
        (torch.float64, float("inf"), 1),
        (torch.float64, float("nan"), 1),
        (torch.float16, 1.0, 65536),
    ],
)
def test_synthetic_norms_preserve_signal_range_without_changing_gradients(
    dtype, scale, tokens
):
    receiver = nn.Module()
    receiver.feedback = NeuronFeedback(
        NeuronFeedbackConfig(
            feedback_option=NeuronFeedbackOptions.SYNTHETIC,
            projections=IndependentFeedbackConfig(
                synthetic=LinearLayerConfig(bias_flag=True)
            ),
            synthetic=DirectInputGradientConfig(
                injection_weight=2.0, return_weight=0.0
            ),
        ),
        width=2,
    ).to(dtype)
    generator = receiver.feedback.projections.synthetic.layer
    expected_signal = torch.tensor([3.0, -4.0], dtype=dtype) * scale
    with torch.no_grad():
        generator.bias_params.copy_(expected_signal)
    edge = torch.zeros(1, tokens + 1, 2, dtype=dtype, requires_grad=True)
    valid = torch.arange(tokens + 1)[None, :] < tokens
    with LocalLearningBatch.capture() as recording:
        learning = LocalLearningPass()
        with learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming:
            LocalLearningPass.capture(receiver, incoming * 1.0)
        learning.finish()
        objective = recording.loss()
    for metric in ("synthetic_norm", "input_gradient_norm", "local_seed_norm"):
        norm = recording.metrics[metric]
        assert not norm.requires_grad
        expected = 5.0 * scale * tokens**0.5
        if metric != "synthetic_norm":
            expected /= tokens
        torch.testing.assert_close(
            norm,
            edge.new_tensor(expected),
            rtol=2 * torch.finfo(dtype).eps,
            atol=0,
            equal_nan=True,
        )
    if expected_signal.isfinite().all():
        objective.backward()
        torch.testing.assert_close(
            edge.grad[0, 0], expected_signal / tokens, rtol=0, atol=0
        )
        assert not edge.grad[0, -1].any()


def _synthetic_receiver(dtype, width, injection, returned):
    receiver = nn.Module()
    receiver.feedback = NeuronFeedback(
        NeuronFeedbackConfig(
            feedback_option=NeuronFeedbackOptions.SYNTHETIC,
            projections=IndependentFeedbackConfig(
                synthetic=LinearLayerConfig(bias_flag=True)
            ),
            synthetic=DirectInputGradientConfig(injection, returned),
        ),
        width=width,
    ).to(dtype)
    return receiver


@pytest.mark.parametrize(
    ("dtype", "value", "injection", "returned"),
    [
        (torch.float16, 6e4, 3.0, 0.0),
        (torch.bfloat16, 2e38, 2.0, 0.0),
        (torch.float32, 2e38, 2.0, 0.0),
        (torch.float64, 1e308, 2.0, 0.0),
        (torch.float16, 2.0**-24, 1e9, 0.0),
        (torch.bfloat16, 2.0**-133, 1e40, 0.0),
        (torch.float32, 1e-40, 1e40, 0.0),
        (torch.float32, 1e-40, 1.0, 1e40),
        (torch.float32, 1e-40, 10**40, 0.0),
        (torch.float32, 2e38, 1e-50, 0.0),
        (torch.float32, 2e38, 1.0, 1e-50),
        (torch.float64, 1e308, 5e-324, 1.0),
    ],
)
def test_synthetic_weights_preserve_representable_seeds_and_returns(
    dtype, value, injection, returned
):
    receiver = _synthetic_receiver(dtype, 4, injection, returned)
    bias = receiver.feedback.projections.synthetic.layer.bias_params
    with torch.no_grad():
        bias.copy_(bias.new_tensor([value, -value, 0.0, 0.0]))
    edge = torch.zeros(1, 2, 4, dtype=dtype, requires_grad=True)
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming:
        LocalLearningPass.capture(receiver, incoming * 1.0)
    objective = learning.finish()
    assert objective.item() == 0
    objective.backward()

    # One valid token and an identity Nucleus. Round the exact seed once
    # before using it as the incoming gradient of the synthetic head.
    seed = float(Fraction(bias[0].item()) * Fraction(injection) / 4)
    expected = edge.new_tensor([seed, -seed, 0.0, 0.0])
    tolerance = 2 * torch.finfo(dtype).eps
    torch.testing.assert_close(edge.grad[0, 0], expected, rtol=tolerance, atol=0)
    assert not edge.grad[0, 1].any()
    if returned:
        update = float(Fraction(expected[0].item()) * Fraction(returned))
        torch.testing.assert_close(
            bias.grad,
            bias.new_tensor([update, -update, 0.0, 0.0]),
            rtol=tolerance,
            atol=0,
        )
    else:
        assert bias.grad is None


@pytest.mark.parametrize(
    ("dtype", "width"),
    [(torch.float16, 3), (torch.bfloat16, 7), (torch.float32, 25), (torch.float64, 3)],
)
def test_synthetic_weights_preserve_ordinary_rounding_beside_an_overflow(dtype, width):
    receiver = _synthetic_receiver(dtype, width, width, 0.0)
    generator = nn.Linear(width, width, dtype=dtype)
    receiver.feedback.projections.synthetic.layer = generator
    with torch.no_grad():
        generator.bias.copy_(torch.linspace(-1, 1, width, dtype=dtype))
        generator.bias[0] = torch.finfo(dtype).max
        generator.bias[1] = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    edge = torch.zeros(1, 1, width, dtype=dtype, requires_grad=True)
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.tensor([1]), edge, torch.tensor([[True]])) as x:
        LocalLearningPass.capture(receiver, x * 1.0)
    objective = learning.finish()
    assert objective.item() == 0
    objective.backward()
    signal = generator.bias.detach()
    # Dividing first can still overflow on the maximum and erase the minimum.
    assert edge.grad[0, 0, 0] == signal[0]
    ordinary = signal[1:] * width / width
    torch.testing.assert_close(edge.grad[0, 0, 1:], ordinary, rtol=0, atol=0)


def test_synthetic_weights_keep_integer_predictions_from_a_custom_feedback_hook():
    receiver = _synthetic_receiver(torch.float64, 4, 0.25, 0.0)
    edge = torch.zeros(1, 1, 4, dtype=torch.float64, requires_grad=True)
    signal = torch.tensor([[[7, -5, 2, 0]]], dtype=torch.int32)
    learning = LocalLearningPass()
    with LocalLearningBatch.capture() as recording:
        with (
            receiver.feedback.register_forward_hook(
                lambda _, __, output: replace(output, synthetic=signal)
            ),
            learning.visit(
                receiver, torch.tensor([1]), edge, torch.tensor([[True]])
            ) as x,
        ):
            LocalLearningPass.capture(receiver, x * 1.0)
        learning.finish()
        objective = recording.loss()
    objective.backward()
    torch.testing.assert_close(edge.grad, (signal * 0.25 / 4).to(edge), rtol=0, atol=0)
    torch.testing.assert_close(
        recording.metrics["synthetic_norm"], signal.float().norm()
    )


@pytest.mark.parametrize(
    ("dtype", "source", "value", "weight"),
    [
        (torch.float32, torch.int32, 1, 1e39),
        (torch.float32, torch.int32, 1, 10**39),
        (torch.float32, torch.int32, 2**30, 4),
        (torch.float64, torch.int64, 2**62, 4),
        (torch.float64, torch.bool, True, 10**40),
        (torch.float64, torch.float32, 1.0, 10**40),
        (torch.float64, torch.float32, 1.0, 1e-50),
        (torch.float64, torch.float32, 2.0**-149, 1.0),
        (torch.float32, torch.float16, 2.0**-24, 1.0),
    ],
)
def test_synthetic_injection_keeps_the_range_of_a_wider_nucleus(
    dtype, source, value, weight
):
    receiver = _synthetic_receiver(dtype, 4, weight, 0.0)
    edge = torch.zeros(1, 2, 4, dtype=dtype, requires_grad=True)
    signal = torch.tensor([[[value, 0, 0, 0], [value, 0, 0, 0]]], dtype=source)
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with LocalLearningBatch.capture() as recording:
        with (
            receiver.feedback.register_forward_hook(
                lambda _, __, output: replace(output, synthetic=signal)
            ),
            learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming,
        ):
            LocalLearningPass.capture(receiver, incoming * 1.0)
        learning.finish()
        objective = recording.loss()
    assert objective.item() == 0
    objective.backward()
    expected = torch.zeros_like(edge)
    expected[0, 0, 0] = float(Fraction(value) * Fraction(weight) / 4)
    torch.testing.assert_close(
        edge.grad, expected, rtol=2 * torch.finfo(dtype).eps, atol=0
    )
    torch.testing.assert_close(
        recording.metrics["local_seed_norm"].to(dtype),
        expected[0, 0, 0],
        rtol=2 * torch.finfo(dtype).eps,
        atol=0,
    )


@pytest.mark.parametrize("per_visit", [False, True])
def test_boolean_feedback_injects_a_seed_and_trains_its_auxiliary_once(per_visit):
    receiver = _synthetic_receiver(torch.float64, 2, 1.0, 1.0)
    receiver.nucleus = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    if per_visit:
        receiver.updates = GradientRecorder()
    head = receiver.feedback.projections.synthetic.layer
    identity = torch.eye(2, dtype=torch.float64)
    with torch.no_grad():
        receiver.nucleus.weight.copy_(identity)
        head.weight_params.copy_(identity)
        head.bias_params.zero_()

    def boolean_feedback(module, inputs, output):
        return replace(
            output,
            synthetic=output.synthetic >= 0,
            auxiliary=head.weight_params.square().sum(),
        )

    edge = torch.tensor([[[2.0, -3.0], [5.0, 7.0]]], dtype=torch.float64)
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with LocalLearningBatch.capture() as recording:
        with (
            receiver.feedback.register_forward_hook(boolean_feedback),
            learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming,
        ):
            LocalLearningPass.capture(receiver, receiver.nucleus(incoming))
        learning.finish()
        loss = recording.loss()
    assert loss.item() == 2
    assert recording.metrics["synthetic_norm"].item() == 1
    if per_visit:
        assert not loss.requires_grad
        assert recording.metrics["private_loss"].item() == 2
        (gradients,) = receiver.updates.visits
    else:
        loss.backward()
        gradients = {p: p.grad for p in receiver.parameters() if p.grad is not None}
    assert gradients.keys() == {receiver.nucleus.weight, head.weight_params}
    torch.testing.assert_close(gradients[head.weight_params], 2 * identity)
    torch.testing.assert_close(
        gradients[receiver.nucleus.weight], edge.new_tensor([[1.0, -1.5], [0.0, 0.0]])
    )


@pytest.mark.parametrize("weight", [3, 3.0])
def test_discrete_feedback_preserves_integer_product_and_true_division_rounding(weight):
    receiver = _synthetic_receiver(torch.float64, 4, weight, 0.0)
    signal = torch.tensor([[[2**24 + 1, 2**24 - 1, 0, -3]]], dtype=torch.int64)
    edge = torch.zeros_like(signal, dtype=torch.float64, requires_grad=True)
    learning = LocalLearningPass()
    with (
        receiver.feedback.register_forward_hook(
            lambda _, __, output: replace(output, synthetic=signal)
        ),
        learning.visit(
            receiver, torch.tensor([1]), edge, torch.tensor([[True]])
        ) as incoming,
    ):
        LocalLearningPass.capture(receiver, incoming * 1.0)
    learning.finish().backward()
    torch.testing.assert_close(
        edge.grad, (signal * weight / 4).to(edge), rtol=0, atol=0
    )


@pytest.mark.parametrize("weight", [1e40, 1e-50])
def test_synthetic_returns_keep_the_range_of_a_wider_feedback_head(weight):
    receiver = _synthetic_receiver(torch.float64, 4, 1.0, weight)
    head = receiver.feedback.projections.synthetic.layer
    with torch.no_grad():
        head.bias_params.fill_(1)
    edge = torch.zeros(1, 2, 4, requires_grad=True)
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming:
        LocalLearningPass.capture(receiver, incoming.double())
    objective = learning.finish()
    assert objective.item() == 0
    objective.backward()
    expected = torch.full_like(head.bias_params, weight / 4)
    torch.testing.assert_close(head.bias_params.grad, expected, rtol=1e-14, atol=0)
    torch.testing.assert_close(edge.grad[0, 0], torch.full((4,), 0.25))
    assert not edge.grad[0, 1].any()


def test_discrete_feedback_promotes_exact_int64_products_only_at_true_division():
    receiver = _synthetic_receiver(torch.float64, 4, 7, 0.0)
    signal = torch.tensor([[[2**53 + 1, -(2**53 + 1), 2**62, -(2**62)]]])
    edge = torch.zeros_like(signal, dtype=torch.float64, requires_grad=True)
    learning = LocalLearningPass()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with (
            receiver.feedback.register_forward_hook(
                lambda _, __, output: replace(output, synthetic=signal)
            ),
            learning.visit(
                receiver, torch.tensor([1]), edge, torch.tensor([[True]])
            ) as incoming,
        ):
            LocalLearningPass.capture(receiver, incoming * 1.0)
        learning.finish().backward()
    finally:
        torch.set_default_dtype(previous)
    # Compute in Python integers. The first pair fits int64 and distinguishes
    # multiplication before conversion. The second pair exceeds that range.
    expected = edge.new_tensor([int(x) * 7 / 4 for x in signal.flatten()])
    torch.testing.assert_close(edge.grad[0, 0], expected, rtol=0, atol=0)


def test_custom_synthetic_feedback_excludes_nonfinite_padding_from_loss_and_metrics():
    receiver = _synthetic_receiver(torch.float32, 4, 1.0, 1.0)
    head = receiver.feedback.projections.synthetic.layer
    with torch.no_grad():
        head.bias_params.fill_(1)
    edge = torch.zeros(1, 2, 4, requires_grad=True)
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with LocalLearningBatch.capture() as recording:
        with (
            receiver.feedback.register_forward_hook(
                lambda _, __, output: replace(
                    output,
                    synthetic=output.synthetic.masked_fill(
                        ~valid[..., None], torch.inf
                    ),
                )
            ),
            learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming,
        ):
            LocalLearningPass.capture(receiver, incoming * 1.0)
        learning.finish()
        objective = recording.loss()
    assert objective.item() == 0
    objective.backward()
    assert recording.metrics["synthetic_norm"].item() == 2.0
    torch.testing.assert_close(head.bias_params.grad, torch.full((4,), 0.25))
    torch.testing.assert_close(edge.grad[0, 0], torch.full((4,), 0.25))
    assert not edge.grad[0, 1].any()


def test_visit_memory_keeps_its_first_input_and_row_metadata_after_caller_mutation():
    memory = VisitMemory(torch.device("cpu"))
    neuron = nn.Module()
    hidden = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
    rows = torch.tensor([2, 4])
    valid = torch.tensor([[True, False], [True, True]])
    assert memory.recall_and_store(neuron, rows, hidden, valid) == (None, None)
    rows.fill_(4)
    valid.fill_(True)
    hidden.fill_(10)
    values, overlap = memory.recall_and_store(
        neuron, torch.tensor([2, 4]), hidden, valid
    )
    assert overlap.tolist() == [[True, False], [True, True]]
    assert values.tolist() == [[[11.0], [0.0]], [[13.0], [14.0]]]
    assert memory.element_count.item() == 3


def test_visit_memory_empty_round_does_not_create_or_erase_a_prior_visit():
    memory = VisitMemory(torch.device("cpu"))
    neuron = nn.Module()
    ids = torch.tensor([4])
    valid = torch.ones(1, 2, dtype=torch.bool)
    features = torch.ones(1, 2, 3)
    empty = (neuron, ids[:0], features[:0], valid[:0])
    assert memory.recall_and_store(*empty) == (None, None)
    assert memory.recall_and_store(neuron, ids, features, valid) == (None, None)
    values, overlap = memory.recall_and_store(*empty)
    assert values.shape == (0, 2, 3) and overlap.shape == (0, 2)
    values, overlap = memory.recall_and_store(neuron, ids, features, valid)
    torch.testing.assert_close(values, 2 * features)
    torch.testing.assert_close(overlap, valid)
    assert memory.element_count.item() == features.numel()


def test_visit_memory_preserves_first_duplicate_across_sparse_unsorted_revisits():
    memory = VisitMemory(torch.device("cpu"))
    neuron = nn.Module()
    distant = 2**45
    # The first occurrence from each visit wins, even for an invalid token.
    rounds = [[distant, 4, distant, 7], [4, 8, 4], [distant, 7, 4, 4, 8]]
    previous = {}
    elements = 0
    for step, ids in enumerate(rounds):
        rows = torch.tensor(ids).repeat_interleave(2)[::2]
        valid = torch.tensor([[position != 0, True] for position in range(len(ids))])
        hidden = (
            torch.arange(len(ids) * 6).float().view(-1, 2, 3) + step * 100
        ).requires_grad_()
        recalled, overlap = memory.recall_and_store(neuron, rows, hidden, valid)
        if not previous:
            assert recalled is None and overlap is None
        else:
            assert not recalled.requires_grad
            for position, row in enumerate(ids):
                expected = torch.zeros_like(hidden[position])
                matched = torch.zeros_like(valid[position])
                if row in previous:
                    old, old_valid = previous[row]
                    matched = valid[position] & old_valid
                    expected[matched] = (
                        hidden[position, matched].detach() + old[matched]
                    )
                    elements += expected[matched].numel()
                torch.testing.assert_close(recalled[position], expected)
                torch.testing.assert_close(overlap[position], matched)
        assert memory.element_count.item() == elements
        for position, row in reversed(list(enumerate(ids))):
            previous[row] = (hidden[position].detach(), valid[position])


def test_memory_only_first_visit_is_a_complete_pass_without_local_gradients():
    receiver = _memory_receiver()
    nucleus = nn.Linear(3, 3).double()
    incoming = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
    padding = torch.tensor([[False, True, True, True], [False] * 4])
    for _ in range(2):
        learning = LocalLearningPass()
        with (
            LocalLearningBatch.capture() as recording,
            receiver.feedback.register_forward_pre_hook(
                lambda *_: pytest.fail("A first visit must not invoke feedback")
            ),
        ):
            with learning.visit(receiver, torch.arange(2), incoming, ~padding) as x:
                output = nucleus(x)
                LocalLearningPass.capture(receiver, output)
            learning.finish()
            assert recording.loss() is None
            assert set(recording.metrics) == {"memory_elements"}
            assert recording.metrics["memory_elements"].item() == 0
        output.sum().backward()
        assert incoming.grad is None
        assert all(p.grad is None for p in receiver.feedback.parameters())
        assert nucleus.weight.grad is not None


def test_memory_only_returns_gradients_to_the_matching_revisit_edges():
    torch.manual_seed(207)
    receiver = _memory_receiver()
    predictor = receiver.feedback.projections.memory.layer
    nucleus = nn.Linear(3, 3).double()
    edges = [
        torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True) for _ in range(3)
    ]
    visits = [
        ([3, 7], [[True, True, False, False], [True] * 4]),
        ([7, 9], [[True, True, True, False], [True] * 4]),
        ([9, 3], [[False, False, False, True], [True, False, True, False]]),
    ]
    first, second, third = edges
    current = torch.cat((second[0, :3], third[0, 3:], third[1, :1]))
    previous = torch.cat((first[1, :3], second[1, 3:], first[0, :1]))
    expected_loss = (
        0.4
        * (predictor((previous + current).detach()) - nucleus(current)).square().mean()
    )
    params = [*edges, *nucleus.parameters(), *predictor.parameters()]
    expected = torch.autograd.grad(expected_loss, params, allow_unused=True)

    with LocalLearningBatch.capture() as recording:
        learning = LocalLearningPass()
        for (ids, valid), edge in zip(visits, edges, strict=True):
            with learning.visit(
                receiver, torch.tensor(ids), edge, torch.tensor(valid)
            ) as x:
                LocalLearningPass.capture(receiver, nucleus(x))
        learning.finish()
        loss = recording.loss()
    assert recording.metrics["memory_elements"].item() == current.numel()
    assert "reconstruction_loss" not in recording.metrics
    assert "synthetic_norm" not in recording.metrics
    torch.testing.assert_close(loss, expected_loss)
    loss.backward()
    assert first.grad is None
    for param, reference in zip(params, expected, strict=True):
        torch.testing.assert_close(param.grad, reference, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(("alpha", "eta"), [(0.3, 0.6), (0.3, 0.0), (0.0, 0.6)])
def test_synthetic_only_returns_masked_input_gradient_without_decoder(alpha, eta):
    torch.manual_seed(215)
    receiver = nn.Module()
    receiver.feedback = NeuronFeedback(
        NeuronFeedbackConfig(
            feedback_option=NeuronFeedbackOptions.SYNTHETIC,
            projections=IndependentFeedbackConfig(
                synthetic=LinearLayerConfig(bias_flag=True)
            ),
            synthetic=DirectInputGradientConfig(alpha, eta),
        ),
        width=3,
    ).double()
    generator = receiver.feedback.projections.synthetic.layer
    nucleus = nn.Linear(3, 3).double()
    edge = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
    direct = nucleus(edge)
    prediction = generator(direct.detach()[valid])
    direct[valid].backward(alpha * prediction.detach() / prediction.numel())
    if eta:
        prediction.backward(eta * edge.grad.detach()[valid])
    params = [edge, *nucleus.parameters(), *generator.parameters()]
    expected = [param.grad for param in params]
    for param in params:
        param.grad = None

    with LocalLearningBatch.capture() as recording:
        learning = LocalLearningPass()
        with learning.visit(receiver, torch.arange(2), edge, valid) as incoming:
            LocalLearningPass.capture(receiver, nucleus(incoming))
        learning.finish()
        objective = recording.loss()
    assert objective.item() == 0
    assert set(recording.metrics) == {
        "synthetic_norm",
        "input_gradient_norm",
        "local_seed_norm",
    }
    assert all(param.grad is None for param in params)
    objective.backward()
    for param, reference in zip(params, expected, strict=True):
        torch.testing.assert_close(param.grad, reference, rtol=1e-7, atol=1e-9)


class FeedbackFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.cfg = SimpleNamespace(
            reconstruction=SimpleNamespace(weight=0.75),
            memory=None,
            synthetic=None,
        )
        self.decoder = nn.Linear(3, 3).double()

    def forward(self, h, valid, previous, overlap):
        return SimpleNamespace(
            reconstruction=self.decoder(h),
            synthetic=None,
            memory=None,
            auxiliary=None,
        )


@pytest.mark.parametrize(("batch", "length"), [(0, 3), (2, 0)])
def test_empty_feedback_keeps_one_zero_readiness_error_per_row(batch, length):
    receiver = nn.Module()
    receiver.feedback = FeedbackFixture()
    edge = torch.empty(batch, length, 3, dtype=torch.float64)
    valid = torch.ones(batch, length, dtype=torch.bool)
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.arange(batch), edge, valid) as incoming:
        LocalLearningPass.capture(receiver, incoming)
    ratio = learning.reconstruction_error()
    torch.testing.assert_close(ratio, edge.new_zeros(batch))
    assert not ratio.requires_grad
    learning.clear()


@pytest.mark.parametrize(
    ("source_dtype", "prediction_dtype", "signal"),
    [
        (torch.float32, torch.float64, 2.0**80),
        (torch.float64, torch.float32, 2.0**80),
        (torch.float16, torch.float16, 0.0),
    ],
)
def test_readiness_uses_common_precision_for_both_masked_operands(
    source_dtype, prediction_dtype, signal
):
    receiver = nn.Module()
    receiver.feedback = FeedbackFixture().to(prediction_dtype)
    with torch.no_grad():
        receiver.feedback.decoder.weight.copy_(torch.eye(3))
        receiver.feedback.decoder.bias.zero_()
    edge = torch.full((1, 2, 3), signal, dtype=source_dtype)
    edge[:, 1] = torch.finfo(source_dtype).max
    valid = torch.tensor([[True, False]])
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.tensor([1]), edge, valid) as incoming:
        LocalLearningPass.capture(receiver, incoming.to(prediction_dtype) * 2)
    ratio = learning.reconstruction_error()
    expected = torch.ones(1, dtype=torch.float64) if signal else torch.zeros(1)
    torch.testing.assert_close(ratio, expected)
    assert not ratio.requires_grad
    learning.clear()


@pytest.mark.parametrize(
    ("dtype", "value", "weight"),
    [
        (torch.float32, 3e38, 1e-40),
        (torch.float64, 1.5e308, 1e-311),
        (torch.float32, 1e-21, 1),
        (torch.float64, 1e-160, 1),
    ],
)
def test_feedback_means_keep_tiny_weights_and_opposite_signed_residuals(
    dtype, value, weight
):
    receiver = nn.Module()
    receiver.feedback = FeedbackFixture().to(dtype)
    receiver.feedback.cfg.reconstruction.weight = weight
    decoder = receiver.feedback.decoder
    with torch.no_grad():
        decoder.weight.copy_(-torch.eye(3))
        decoder.bias.zero_()
    edge = torch.full((1, 1, 3), value, dtype=dtype, requires_grad=True)
    learning = LocalLearningPass()
    with learning.visit(receiver, torch.tensor([1]), edge, torch.tensor([[True]])) as x:
        LocalLearningPass.capture(receiver, x * 1.0)
    objective = learning.finish()
    torch.testing.assert_close(
        objective, edge.new_tensor(4 * weight * value * value), atol=0, rtol=1e-6
    )
    objective.backward()
    expected = edge.new_full((3,), 4 * weight * value / 3)
    torch.testing.assert_close(decoder.bias.grad, -expected, atol=0, rtol=1e-6)
    torch.testing.assert_close(edge.grad[0, 0], expected, atol=0, rtol=1e-6)


def test_local_input_gradient_teaches_gate_without_exit_supervision():
    torch.manual_seed(101)
    receiver = nn.Module()
    receiver.feedback = FeedbackFixture()
    nucleus = nn.Linear(3, 3).double()
    signal = torch.randn(2, 4, 3, dtype=torch.float64)
    gate = torch.tensor([0.3, 0.6], dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False, False], [True] * 4])
    edge = gate[:, None, None] * signal
    direct = nucleus(edge)
    reconstruction = receiver.feedback.decoder(direct)
    local = 0.75 * (reconstruction[valid] - edge.detach()[valid]).square().mean()
    params = [gate, *nucleus.parameters(), *receiver.feedback.parameters()]
    expected = list(torch.autograd.grad(local, params, retain_graph=True))
    for index, gradient in enumerate(
        torch.autograd.grad(direct[0].sum(), tuple(nucleus.parameters())), start=1
    ):
        expected[index] += gradient

    learning = LocalLearningPass()
    with learning.visit(receiver, torch.arange(2), edge, valid) as x:
        output = nucleus(x)
        LocalLearningPass.capture(receiver, output)
    loss = learning.finish()
    torch.testing.assert_close(loss, local)
    (loss + output[0].sum()).backward()
    for parameter, reference in zip(params, expected, strict=True):
        torch.testing.assert_close(parameter.grad, reference, rtol=1e-7, atol=1e-9)


class SyntheticFixture(FeedbackFixture):
    def __init__(self, alpha, eta):
        super().__init__()
        self.cfg.synthetic = SimpleNamespace(injection_weight=alpha, return_weight=eta)
        self.shared = nn.Linear(3, 3).double()
        self.generator = nn.Linear(3, 3).double()

    def forward(self, h, valid, previous, overlap):
        features = self.shared(h)
        return SimpleNamespace(
            reconstruction=self.decoder(features),
            synthetic=self.generator(features),
            memory=None,
            auxiliary=None,
        )


def test_direct_synthetic_return_updates_generator_and_shared_projection_once():
    for alpha, eta in ((0.1, 0.6), (0.0, 0.6), (0.1, 0.0)):
        torch.manual_seed(234)
        receiver = nn.Module()
        feedback = SyntheticFixture(alpha, eta)
        receiver.feedback = feedback
        nucleus = nn.Linear(3, 3).double()
        edge = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[False, True, True, True], [True] * 4])
        direct = nucleus(edge)
        features = feedback.shared(direct)
        desired = feedback.decoder(features)
        synth = feedback.generator(feedback.shared(direct.detach()))
        local = 0.75 * (desired[valid] - edge.detach()[valid]).square().mean()
        local.backward(retain_graph=True)
        direct[valid].backward(alpha * synth.detach()[valid] / edge[valid].numel())
        if eta:
            synth.backward(eta * edge.grad.detach())
        params = [edge, *nucleus.parameters(), *feedback.parameters()]
        expected = [param.grad for param in params]
        for param in params:
            param.grad = None

        learning = LocalLearningPass()
        with learning.visit(receiver, torch.arange(2), edge, valid) as x:
            LocalLearningPass.capture(receiver, nucleus(x))
        learning.finish().backward()
        for parameter, reference in zip(params, expected, strict=True):
            torch.testing.assert_close(parameter.grad, reference, rtol=1e-7, atol=1e-9)


class MemoryFixture(FeedbackFixture):
    def __init__(self):
        super().__init__()
        self.cfg.memory = SimpleNamespace(weight=0.4)
        self.predictor = nn.Linear(3, 3).double()
        self.inputs = []

    def forward(self, h, valid, previous, overlap):
        result = super().forward(h, valid, previous, overlap)
        if previous is not None:
            self.inputs.append((previous, overlap))
            result.memory = self.predictor(previous)
        return result


def test_revisit_memory_is_indexed_by_image_and_neuron_and_detached():
    torch.manual_seed(121)
    receiver = nn.Module()
    feedback = MemoryFixture()
    receiver.feedback = feedback
    other = nn.Module()
    other.feedback = MemoryFixture()
    nucleus = nn.Linear(3, 3).double()
    a, b, c = [
        torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True) for _ in range(3)
    ]
    initial = torch.tensor([[False, True, True, True], [True] * 4])
    valid = torch.tensor([[True, True, True, False], [True] * 4])
    learning = LocalLearningPass()
    visits = [
        (receiver, [7, 2], a, initial),
        (other, [2, 7], c, valid),
        (receiver, [8, 7], b, valid),
    ]
    for neuron, ids, edge, mask in visits:
        with learning.visit(neuron, torch.tensor(ids), edge, mask) as x:
            LocalLearningPass.capture(neuron, nucleus(x))
    assert not other.feedback.inputs
    assert len(feedback.inputs) == 1
    packed, overlap = feedback.inputs[0]
    assert not packed.requires_grad
    assert not overlap[0].any()
    assert torch.equal(overlap[1], initial[0])
    torch.testing.assert_close(packed[overlap], (a[0] + b[1])[initial[0]])
    prediction = feedback.predictor((a[0] + b[1]).detach()[initial[0]])
    memory = 0.4 * (prediction - nucleus(b)[1, initial[0]]).square().mean()
    total = sum(mask.sum() * 3 for _, _, _, mask in visits)
    expected_loss = memory + sum(
        0.75
        * (neuron.feedback.decoder(nucleus(edge))[mask] - edge.detach()[mask])
        .square()
        .sum()
        / total
        for neuron, _, edge, mask in visits
    )
    params = [
        a,
        b,
        c,
        *nucleus.parameters(),
        *feedback.parameters(),
        *other.feedback.decoder.parameters(),
    ]
    expected = torch.autograd.grad(expected_loss, params)
    result = learning.finish()
    torch.testing.assert_close(result, expected_loss)
    result.backward()
    for parameter, reference in zip(params, expected, strict=True):
        torch.testing.assert_close(parameter.grad, reference, rtol=1e-7, atol=1e-9)
