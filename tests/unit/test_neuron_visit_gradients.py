import weakref

import pytest
import torch
from torch import nn

from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    IndependentFeedbackConfig,
    InputReconstructionConfig,
    LocalLearningBatch,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    PreviousVisitSumConfig,
)
from emperor.neuron._feedback import NeuronFeedback
from emperor.neuron._learning import LocalLearningPass


class GradientRecorder:
    def __init__(self):
        self.visits = []

    def visit(self, receiver, objective):
        if objective is None or not objective.requires_grad:
            self.visits.append({})
            return None
        gradients = torch.autograd.grad(
            objective,
            tuple(receiver.parameters()),
            retain_graph=True,
            allow_unused=True,
        )
        self.visits.append(
            {
                parameter: gradient
                for parameter, gradient in zip(
                    receiver.parameters(), gradients, strict=True
                )
                if gradient is not None
            }
        )
        return (
            torch.stack([g.square().sum() for g in self.visits[-1].values()])
            .sum()
            .sqrt()
        )


def receiver_for(option, injection=0.25, returned=0.6, reconstruction=0.75, memory=0.4):
    projection = LinearLayerConfig(bias_flag=False)
    receiver = nn.Module()
    receiver.updates = GradientRecorder()
    receiver.weight = nn.Parameter(
        torch.tensor([[0.7, -0.5], [0.2, 0.3]], dtype=torch.double)
    )
    receiver.feedback = NeuronFeedback(
        NeuronFeedbackConfig(
            feedback_option=option,
            projections=IndependentFeedbackConfig(
                reconstruction=projection if option.uses_reconstruction else None,
                memory=projection if option.uses_memory else None,
                synthetic=projection if option.uses_synthetic else None,
            ),
            reconstruction=InputReconstructionConfig(reconstruction)
            if option.uses_reconstruction
            else None,
            memory=PreviousVisitSumConfig(memory) if option.uses_memory else None,
            synthetic=DirectInputGradientConfig(injection, returned)
            if option.uses_synthetic
            else None,
        ),
        width=2,
    ).double()
    return receiver


@torch.no_grad()
def expected_gradients(receiver, x, valid, previous=None, overlap=None):
    heads = receiver.feedback.projections
    x = x[valid]
    y = x @ receiver.weight
    seed = torch.zeros_like(y)
    gradients = {}
    if heads.reconstruction:
        decoder = heads.reconstruction.layer.weight_params
        error = 2 * 0.75 * (y @ decoder - x) / y.numel()
        gradients[decoder] = y.T @ error
        seed += error @ decoder.T
    if heads.memory and previous is not None:
        memory = heads.memory.layer.weight_params
        matched = overlap[valid]
        combined = previous[overlap] + x[matched]
        error = 2 * 0.4 * (combined @ memory - y[matched]) / combined.numel()
        gradients[memory] = combined.T @ error
        seed[matched] -= error
    if heads.synthetic:
        generator = heads.synthetic.layer.weight_params
        seed += 0.25 * (y @ generator) / y.numel()
    if not gradients and not heads.synthetic:
        return {}, None
    gradients[receiver.weight] = x.T @ seed
    incoming = seed @ receiver.weight.T
    if heads.synthetic:
        gradients[generator] = 0.6 * (y.T @ incoming)
    return gradients, incoming


@pytest.mark.parametrize("option", list(NeuronFeedbackOptions)[1:])
def test_packed_signals_use_visit_denominators_and_return_once_to_sender(option):
    torch.manual_seed(935)
    receiver = receiver_for(option)
    learning = LocalLearningPass()
    first, second = [
        torch.randn(2, 4, 2, dtype=torch.double, requires_grad=True) for _ in range(2)
    ]
    first_valid = torch.tensor([[True, True, False, False], [True] * 4])
    second_valid = torch.tensor([[True, False, True, False], [True] * 4])
    previous = torch.stack([first[1], torch.zeros_like(first[1])])
    overlap = second_valid.clone()
    overlap[1] = False
    expected = [
        expected_gradients(receiver, first, first_valid),
        expected_gradients(receiver, second, second_valid, previous, overlap),
    ]
    with LocalLearningBatch.capture() as recording:
        for index, (ids, edge, valid) in enumerate(
            [([3, 7], first, first_valid), ([7, 9], second, second_valid)]
        ):
            with learning.visit(receiver, torch.tensor(ids), edge, valid) as x:
                LocalLearningPass.capture(receiver, x @ receiver.weight)
            assert not learning.visits
            gradients = receiver.updates.visits[index]
            assert gradients.keys() == expected[index][0].keys()
            for parameter, gradient in gradients.items():
                torch.testing.assert_close(gradient, expected[index][0][parameter])
            assert edge.grad is None
        learning.finish()
        loss = recording.loss()
    assert recording.metrics["visits"] == 2
    assert recording.metrics["local_steps"] == (
        1 if option is NeuronFeedbackOptions.MEMORY else 2
    )
    assert all(not value.requires_grad for value in recording.metrics.values())
    if option.uses_memory:
        assert recording.metrics["memory_elements"] == overlap.sum() * 2
        assert recording.metrics["memory_matches"] == 1
    loss.backward()
    for (edge, valid), (_, returned) in zip(
        [(first, first_valid), (second, second_valid)], expected, strict=True
    ):
        if returned is None:
            assert edge.grad is None
        else:
            torch.testing.assert_close(edge.grad[valid], returned)
            assert not edge.grad[~valid].count_nonzero()
    assert all(p.grad is None for p in receiver.parameters())


@pytest.mark.parametrize(
    "option", [NeuronFeedbackOptions.MEMORY, NeuronFeedbackOptions.SYNTHETIC]
)
def test_private_loss_can_train_without_a_signal_or_sender_gradient(option):
    receiver = receiver_for(option, injection=0.0)
    learning = LocalLearningPass()
    edge = torch.randn(3, 2, 2, dtype=torch.double, requires_grad=True)
    valid = torch.ones(3, 2, dtype=torch.bool)
    with LocalLearningBatch.capture() as recording:
        with learning.visit(receiver, torch.arange(3), edge, valid) as x:
            y = x @ receiver.weight
            private = y.square().sum() * 0.125
            report = LocalLearningPass.capture(receiver, y, private)
        torch.testing.assert_close(report, private)
        assert not report.requires_grad
        assert receiver.updates.visits[0].keys() == {receiver.weight}
        torch.testing.assert_close(
            receiver.updates.visits[0][receiver.weight],
            0.25 * (x.flatten(0, 1).T @ y.flatten(0, 1)),
        )
        learning.finish()
        loss = recording.loss()
    assert loss is None or not loss.requires_grad
    torch.testing.assert_close(recording.metrics["private_loss"], private)
    assert edge.grad is None


@pytest.mark.parametrize(
    ("injection", "returned", "reconstruction", "active"),
    [
        (0, 0.6, 0, set()),
        (0.25, 0, 0, {"weight"}),
        (0, 0.6, 0.75, {"weight", "reconstruction", "synthetic"}),
    ],
)
def test_inactive_heads_are_absent_from_gradients(
    injection, returned, reconstruction, active
):
    receiver = receiver_for(
        NeuronFeedbackOptions.ALL, injection, returned, reconstruction
    )
    learning = LocalLearningPass()
    edge = torch.randn(3, 2, 2, dtype=torch.double, requires_grad=True)
    valid = torch.ones(3, 2, dtype=torch.bool)
    with LocalLearningBatch.capture() as recording:
        with learning.visit(receiver, torch.arange(3), edge, valid) as x:
            LocalLearningPass.capture(receiver, x @ receiver.weight)
        learning.finish()
        recording.loss()
    heads = receiver.feedback.projections
    parameters = {
        "weight": receiver.weight,
        "reconstruction": heads.reconstruction.layer.weight_params,
        "synthetic": heads.synthetic.layer.weight_params,
    }
    assert receiver.updates.visits[0].keys() == {parameters[name] for name in active}
    assert recording.metrics["skipped_updates"] == int(not active)


def test_per_visit_sender_gradient_survives_resolution_without_diagnostics():
    receiver = receiver_for(NeuronFeedbackOptions.RECONSTRUCTION)
    learning = LocalLearningPass()
    edge = torch.randn(2, 3, 2, dtype=torch.double, requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, False, False]])
    _, expected = expected_gradients(receiver, edge, valid)
    with LocalLearningBatch.capture():
        with learning.visit(receiver, torch.arange(2), edge, valid) as x:
            LocalLearningPass.capture(receiver, x @ receiver.weight)
        objective = learning.resolve()
    objective.backward()
    torch.testing.assert_close(edge.grad[valid], expected)
    assert not edge.grad[~valid].count_nonzero()
    assert learning.resolve() is None


def test_consumed_graphs_are_released_while_sender_credits_remain_live():
    receiver = receiver_for(NeuronFeedbackOptions.ALL)
    learning = LocalLearningPass()
    edge = torch.randn(2, 3, 2, dtype=torch.double, requires_grad=True)
    valid = torch.ones(2, 3, dtype=torch.bool)
    with LocalLearningBatch.capture() as recording:
        for _ in range(16):
            with learning.visit(receiver, torch.arange(2), edge, valid) as x:
                restored = x @ receiver.weight
                reference = weakref.ref(restored)
                LocalLearningPass.capture(receiver, restored)
            del restored, x
            assert reference() is None
        learning.finish()
        loss = recording.loss()
    assert learning.memory is None
    assert recording.metrics["visits"] == 16
    loss.backward()
    assert edge.grad.count_nonzero()


def test_private_sampler_observation_does_not_retain_consumed_visit():
    from emperor.sampler import SamplerConfig, SamplerModel

    receiver = receiver_for(NeuronFeedbackOptions.MEMORY)
    receiver.nucleus = nn.Module()
    sampler = receiver.nucleus.sampler = SamplerModel(
        SamplerConfig(
            top_k=2,
            threshold=0.0,
            filter_above_threshold=False,
            num_topk_samples=0,
            normalize_probabilities_flag=False,
            noisy_topk_flag=False,
            num_experts=3,
            coefficient_of_variation_loss_weight=0.0,
            switch_loss_weight=0.0,
            zero_centred_loss_weight=0.3,
            mutual_information_loss_weight=0.0,
        )
    )
    learning = LocalLearningPass()
    edge = torch.randn(2, 3, 2, dtype=torch.double, requires_grad=True)
    valid = torch.ones(2, 3, dtype=torch.bool)
    with LocalLearningBatch.capture() as recording:
        with learning.visit(receiver, torch.arange(2), edge, valid) as x:
            version = receiver.weight.clone()
            reference = weakref.ref(version)
            y = x @ version
            logits = y.sum(-1)
            auxiliary = sampler.sample_probabilities_and_indices(logits)[-1]
            report = LocalLearningPass.capture(receiver, y, auxiliary)
        del x, y, logits, auxiliary, version
        assert reference() is None
        assert not sampler.get_auxiliary_loss().requires_grad
        torch.testing.assert_close(sampler.get_auxiliary_loss(), report)
        assert receiver.updates.visits[0][receiver.weight].count_nonzero()
        learning.finish()
        assert recording.loss() is None


def test_empty_visit_has_no_reconstruction_or_synthetic_step():
    receiver = receiver_for(NeuronFeedbackOptions.ALL)
    learning = LocalLearningPass()
    edge = torch.randn(2, 3, 2, dtype=torch.double, requires_grad=True)
    valid = torch.zeros(2, 3, dtype=torch.bool)
    with LocalLearningBatch.capture() as recording:
        with learning.visit(receiver, torch.arange(2), edge, valid) as x:
            LocalLearningPass.capture(receiver, x @ receiver.weight)
        learning.finish()
        assert recording.loss() is None
    assert receiver.updates.visits == [{}]
