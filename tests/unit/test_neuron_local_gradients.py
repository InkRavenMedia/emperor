from types import SimpleNamespace

import torch
from torch import nn

from emperor.neuron._learning import LocalLearningPass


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
