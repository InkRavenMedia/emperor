from dataclasses import replace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch

from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    DirectInputGradientConfig,
    FixedRoundsExitConfig,
    IndependentFeedbackConfig,
    InputReconstructionConfig,
    LocalLearningBatch,
    NeuronFeedbackConfig,
    NeuronFeedbackOptions,
    NeuronOptimizerOptions,
    NeuronUpdateOptions,
    PreviousVisitSumConfig,
    VisitOptimizerConfig,
)
from emperor.neuron._update import VisitOptimizer
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import ScriptedSampler
from unit.test_neuron_local_routing import (
    _branching_cluster,
    _local_cluster,
    _PerSampleEntry,
    _reconstruction,
    _ScalarGate,
    _Scale,
)


class Quadratic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.25, dtype=torch.double))
        self.versions = []
        self.live = []

    def forward(self, state):
        self.versions.append((self.weight.item(), len(state.hidden), ref(self.weight)))
        self.live.append(sum(version() is not None for _, _, version in self.versions))
        return replace(state, hidden=state.hidden * self.weight.square())


class SeparateDestinations(ScriptedSampler):
    def sample_probabilities_and_indices(self, input):
        return input.new_ones((2, 1)), self.indices[:, None], None, input.new_zeros(())


def visit_cluster(rounds=2, count=1):
    base = _local_cluster(
        FixedRoundsExitConfig(rounds=rounds), count=count, steps=rounds - 1
    ).cfg
    learning = replace(
        base.learning_config,
        update_option=NeuronUpdateOptions.PER_VISIT,
        optimizer_config=VisitOptimizerConfig(
            optimizer_option=NeuronOptimizerOptions.SGD, learning_rate=0.01
        ),
    )
    cluster = replace(base, learning_config=learning).build().train().double()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    for index, site in enumerate(cluster.cluster.values()):
        site.nucleus.model = Quadratic()
        head = site.feedback.projections.reconstruction.layer
        head.requires_grad_(False)
        with torch.no_grad():
            head.weight_params.copy_(torch.eye(4))
            head.bias_params.zero_()
        destination = (index + 1) % count + 1
        connections = site.terminal.neuron_connections.tolist()
        site.terminal.sampler = ScriptedSampler(
            [connections.index([destination, 1, 1])], [1.0]
        )
    return cluster


def sgd(weight, x):
    return weight - 0.01 * 4 * weight * (weight**2 - 1) * x.square().mean().item()


@pytest.mark.training
def test_both_receivers_credit_the_sender_once_independently_of_exit_labels():
    snapshots = []
    for label in (0, 1):
        torch.manual_seed(709)
        cluster, source, left, right, router, indices = _branching_cluster(
            2, update_option=NeuronUpdateOptions.PER_VISIT
        )
        hidden = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
        signal = (hidden * source.nucleus.model.gain).detach()
        logits = signal.mean(1) @ router.weight_params + router.bias_params
        selected = logits.softmax(1)[:, indices[:2]]
        gates = selected / (selected.sum(1, keepdim=True).detach() + 1e-6)
        contributions = []
        for slot, receiver in enumerate((left, right)):
            edge = signal * gates[:, slot, None, None]
            value = edge * receiver.nucleus.model.gain
            error = _reconstruction(receiver, value, edge) / edge.numel()
            (credit,) = torch.autograd.grad(
                error, router.bias_params, retain_graph=True
            )
            assert credit.abs().max() > 0
            contributions.append(credit)
        with LocalLearningBatch.capture() as recording:
            result = cluster(TransformerEncoderLayerState(hidden))
            sender = recording.loss()
        task = torch.nn.functional.cross_entropy(
            result.hidden[:, 0], torch.full((2,), label, dtype=torch.long)
        )
        (task + sender).backward()
        torch.testing.assert_close(router.bias_params.grad, sum(contributions))
        assert source.nucleus.model.gain.grad is right.nucleus.model.gain.grad is None
        assert recording.supervise() == 1
        snapshots.append(
            (
                hidden.grad,
                router.weight_params.grad,
                router.bias_params.grad,
                source.state_dict(),
                right.state_dict(),
                left.nucleus.model.gain,
            )
        )
    torch.testing.assert_close(snapshots[0][:-1], snapshots[1][:-1], rtol=0, atol=0)
    assert not torch.equal(snapshots[0][-1], snapshots[1][-1])


@pytest.mark.training
def test_escape_and_revisit_supervise_exact_versions_once():
    cluster = visit_cluster()
    (site,) = cluster.cluster.values()
    model = site.nucleus.model
    connections = site.terminal.neuron_connections.tolist()
    site.terminal.sampler = SeparateDestinations(
        [connections.index([0, 1, 1]), connections.index([1, 1, 1])], [1.0]
    )
    x = torch.tensor([1.0, 2.0], dtype=torch.double)[:, None, None].expand(-1, 4, 4)
    w0 = model.weight.item()
    first = x * w0**2
    w1 = sgd(w0, x)
    w2 = sgd(w1, first[1:])
    expected = torch.stack([first[0], first[1] * w1**2])
    with LocalLearningBatch.capture() as recording:
        result, trace = cluster(TransformerEncoderLayerState(x), return_trace=True)
        recording.loss()
    assert trace.exit_rounds.tolist() == [1, 2]
    assert [size for _, size, _ in model.versions] == [2, 1]
    assert [w for w, _, _ in model.versions] == pytest.approx([w0, w1], abs=1e-14)
    assert model.weight.item() == pytest.approx(w2, abs=1e-14)
    torch.testing.assert_close(result.hidden, expected, rtol=0, atol=1e-14)
    result.hidden.sum().backward()
    derivative = (2 * w0 * x[0] + 2 * w1 * first[1]).sum().item()
    assert model.weight.grad.item() == pytest.approx(derivative, abs=1e-12)
    site.updates.supervise(site)
    assert site.updates.supervised_steps == 1
    assert model.weight.item() == pytest.approx(w2 - 0.01 * derivative, abs=1e-14)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.training
def test_one_step_per_packed_visit_only_for_selected_receivers(count):
    cluster = visit_cluster(rounds=count + 1, count=count)
    x = torch.full((16, 4, 4), 0.5, dtype=torch.double)
    first, *others = cluster.cluster.values()
    w0 = first.nucleus.model.weight.item()
    w1 = sgd(w0, x)
    last_input = x * w0 ** (2 * count)
    with LocalLearningBatch.capture() as recording:
        result = cluster(TransformerEncoderLayerState(x))
        recording.loss()
    assert [size for _, size, _ in first.nucleus.model.versions] == [16, 16]
    assert first.updates.local_steps == 2
    assert first.nucleus.model.weight.item() == pytest.approx(
        sgd(w1, last_input), abs=1e-14
    )
    for other in others:
        assert other.updates.local_steps == 1
        assert other.nucleus.model.weight.item() == pytest.approx(
            sgd(w0, x * w0**2), abs=1e-14
        )
    torch.testing.assert_close(result.hidden, last_input * w1**2, rtol=0, atol=1e-14)


@pytest.mark.parametrize("rounds", [4, 24])
@pytest.mark.training
def test_superseded_versions_are_released_during_traversal(rounds):
    cluster = visit_cluster(rounds=rounds)
    (site,) = cluster.cluster.values()
    model = site.nucleus.model
    state = TransformerEncoderLayerState(torch.full((2, 4, 4), 0.5, dtype=torch.double))
    with LocalLearningBatch.capture() as recording:
        output = cluster(state)
        recording.loss()
    assert len(model.versions) == rounds
    assert max(model.live) == 2
    assert all(version() is None for _, _, version in model.versions[:-1])
    output.hidden.sum().backward()
    assert all(version() is None for _, _, version in model.versions)


def test_unrecorded_and_no_grad_forwards_do_not_consume_history():
    cluster = visit_cluster()
    (site,) = cluster.cluster.values()
    state = TransformerEncoderLayerState(torch.ones(2, 4, 4, dtype=torch.double))
    before = {name: value.clone() for name, value in cluster.state_dict().items()}
    with site.feedback.register_forward_pre_hook(
        lambda *_: pytest.fail("inspection attempted a local update")
    ):
        cluster(state)
        with torch.no_grad(), LocalLearningBatch.capture():
            cluster(state)
        cluster.eval()
        with torch.inference_mode():
            cluster(state)
    assert site.updates.optimizer is None
    torch.testing.assert_close(cluster.state_dict(), before, rtol=0, atol=0)


@pytest.mark.training
def test_shared_generator_advances_once_per_visit_across_restart():
    from emperor.augmentations.adaptive_parameters import LinearDecayConfig
    from support.adaptive_generation import weight_mixture_config
    from support.adaptive_grouping import linear_stack_config
    from unit.test_neuron_feedback import shared_config

    feedback = shared_config()
    trunk = feedback.projections.trunk
    trunk.adaptive_augmentation_config.weight_config = weight_mixture_config(
        input_dim=4,
        output_dim=4,
        model_config=linear_stack_config(4, 3),
        decay_config=LinearDecayConfig(decay_rate=0.1, decay_warmup_batches=0),
    )
    base = _local_cluster(
        FixedRoundsExitConfig(rounds=2), count=1, feedback=feedback
    ).cfg
    learning = replace(
        base.learning_config, update_option=NeuronUpdateOptions.PER_VISIT
    )
    cfg = replace(base, learning_config=learning)
    state = TransformerEncoderLayerState(torch.randn(2, 4, 4))
    checkpoint = None
    for batch in (1, 2):
        cluster = cfg.build().train()
        (site,) = cluster.cluster.values()
        site.nucleus.model = _Scale(1.3).float()
        cluster.entry_sampler = ScriptedSampler([0], [1.0])
        destination = site.terminal.neuron_connections.tolist().index([1, 1, 1])
        site.terminal.sampler = ScriptedSampler([destination], [1.0])
        if checkpoint is not None:
            cluster.load_state_dict(checkpoint, strict=True)
        layer = site.feedback.projections.trunk.layer
        decay = layer.adaptive_behaviour.weight_model._decay_policy.decay_step
        assert decay.item() == 2 * (batch - 1)
        calls = Mock(return_value=None)
        with layer.register_forward_hook(calls):
            with LocalLearningBatch.capture() as recording:
                result = cluster(state)
                sender = recording.loss()
            (result.hidden.sum() + sender).backward()
            assert recording.supervise() == 1
        assert calls.call_count == 3
        assert (
            decay.item() == site.updates.visits == site.updates.local_steps == 2 * batch
        )
        assert site.updates.supervised_steps == batch
        checkpoint = cluster.state_dict()


@pytest.mark.training
@pytest.mark.parametrize(
    ("option", "reason"),
    [
        (NeuronFeedbackOptions.ALL, "no_match"),
        (NeuronFeedbackOptions.MEMORY, "no_match"),
        (NeuronFeedbackOptions.ALL, "escape"),
        (NeuronFeedbackOptions.ALL, "eval"),
    ],
)
def test_ineligible_senders_have_no_gradient(option, reason):
    reconstruction = reason != "no_match"
    layer = LinearLayerConfig(bias_flag=True)
    feedback = NeuronFeedbackConfig(
        feedback_option=option,
        projections=IndependentFeedbackConfig(
            reconstruction=layer if option.uses_reconstruction else None,
            memory=layer,
            synthetic=layer if option.uses_synthetic else None,
        ),
        reconstruction=InputReconstructionConfig(weight=float(reconstruction))
        if option.uses_reconstruction
        else None,
        memory=PreviousVisitSumConfig(),
        synthetic=DirectInputGradientConfig(injection_weight=0, return_weight=0)
        if option.uses_synthetic
        else None,
    )
    base = _local_cluster(FixedRoundsExitConfig(), count=3, feedback=feedback).cfg
    learning = replace(
        base.learning_config, update_option=NeuronUpdateOptions.PER_VISIT
    )
    cluster = replace(base, learning_config=learning).build().train().double()
    cluster.entry_sampler = _PerSampleEntry([0], [1.0])
    first, second, third = cluster.cluster.values()
    for site, destination in zip((first, second, third), (1, 3, 3), strict=True):
        site.nucleus.model = _Scale(1.0)
        choices = site.terminal.neuron_connections.tolist()
        z = 0 if reason == "escape" and site is second else 1
        site.terminal.sampler = _ScalarGate(choices.index([destination, 1, z]))
    if reason == "eval":
        third.eval()
    state = TransformerEncoderLayerState(torch.randn((2, 4, 4), dtype=torch.double))
    with LocalLearningBatch.capture() as recording:
        result = cluster(state)
        sender = recording.loss()
    (result.hidden.sum() + sender).backward()
    assert first.terminal.sampler.weight.grad.abs().item() > 0
    assert second.terminal.sampler.weight.grad is None
    assert recording.metrics["memory_matches"] == 1
    assert recording.metrics["visits"] == (3 if reconstruction else 4)
    assert recording.metrics["local_steps"] == (3 if reconstruction else 1)
    assert recording.metrics["skipped_updates"] == (0 if reconstruction else 3)
    if reason == "eval":
        assert third.nucleus.model.gain.grad is None
    assert recording.supervise() == (1 if reason == "eval" else 2)


class MatrixProcessor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4) * 0.3)

    def forward(self, state):
        return replace(state, hidden=state.hidden @ self.weight)


@pytest.mark.training
@pytest.mark.parametrize("option", list(NeuronFeedbackOptions)[1:])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_packed_updates_match_independent_matrix_calculation(option, dtype):
    from copy import deepcopy
    from types import SimpleNamespace

    from unit.test_neuron_visit_gradients import expected_gradients, receiver_for

    torch.manual_seed(48)
    feedback = receiver_for(option).feedback.cfg
    base = _local_cluster(FixedRoundsExitConfig(), count=1, feedback=feedback).cfg
    learning = replace(
        base.learning_config,
        update_option=NeuronUpdateOptions.PER_VISIT,
        optimizer_config=VisitOptimizerConfig(
            optimizer_option=NeuronOptimizerOptions.SGD,
            learning_rate=0.1,
            gradient_clip_val=0.2,
        ),
    )
    cluster = replace(base, learning_config=learning).build().train()
    (site,) = cluster.cluster.values()
    site.nucleus.model = MatrixProcessor()
    cluster.entry_sampler = ScriptedSampler([0], [1.0])
    destination = site.terminal.neuron_connections.tolist().index([1, 1, 1])
    site.terminal.sampler = ScriptedSampler([destination], [1.0])
    cluster.to(dtype=dtype)
    values = torch.randn(3, 4, 4, dtype=dtype, requires_grad=True)
    valid = torch.tensor(
        [[True, False, True, False], [True] * 4, [True, True, True, False]]
    )
    state = TransformerEncoderLayerState(values, key_padding_mask=~valid)
    reference = SimpleNamespace(
        weight=site.nucleus.model.weight.detach().clone(),
        feedback=deepcopy(site.feedback),
    )
    with torch.no_grad():
        x = values.masked_fill(~valid[..., None], 0)
        previous = None
        for index in range(2):
            gradients, returned = expected_gradients(
                reference, x, valid, previous, valid
            )
            if index == 0:
                entry_gradient = torch.zeros_like(x) if returned is not None else None
                if returned is not None:
                    entry_gradient[valid] = returned
            previous, x = x, x @ reference.weight
            if gradients:
                norm = torch.cat([g.flatten() for g in gradients.values()]).norm()
                factor = min(1.0, 0.2 / (norm.item() + 1.0e-6))
                for parameter, derivative in gradients.items():
                    parameter.sub_(derivative * (0.1 * factor))
    with LocalLearningBatch.capture() as recording:
        result = cluster(state)
        outer = recording.loss()
    torch.testing.assert_close(result.hidden, x)
    torch.testing.assert_close(site.nucleus.model.weight, reference.weight)
    torch.testing.assert_close(
        site.feedback.state_dict(), reference.feedback.state_dict()
    )
    assert site.updates.local_steps == (
        1 if option is NeuronFeedbackOptions.MEMORY else 2
    )
    assert all(p.grad is None for p in site.parameters())
    (result.hidden.sum() + outer).backward()
    torch.testing.assert_close(values.grad, entry_gradient)
    assert recording.supervise() == 1


def test_visit_config_dispatches_before_numeric_checks():
    class RejectingValidator(VisitOptimizerConfig.VALIDATOR):
        @staticmethod
        def validate_optimizer_option(option):
            raise RuntimeError("substituted optimizer option")

    class RejectingConfig(VisitOptimizerConfig):
        VALIDATOR = RejectingValidator

    with pytest.raises(RuntimeError, match="substituted optimizer option"):
        RejectingConfig(learning_rate=-1).validate()
    with pytest.raises(ValueError, match="warmup_steps"):
        VisitOptimizerConfig(learning_rate=-1, warmup_steps=-1).validate()
    assert (
        VisitOptimizerConfig(learning_rate=0, gradient_clip_val=None).validate() is None
    )


def test_visit_moment_validation_preserves_the_checkpoint_and_dispatches():
    parameter = torch.nn.Parameter(torch.ones(2))
    state = {
        "step": torch.tensor(1.0),
        "exp_avg": torch.ones(2),
        "exp_avg_sq": torch.ones(2),
    }
    owned = {"signal": parameter}
    incoming = {"signal": state}
    validator = VisitOptimizer.VALIDATOR
    assert validator.validate_optimizer_state(owned, incoming, 1) is None

    class RejectingValidator(validator):
        @staticmethod
        def validate_optimizer_moments(name, mean, variance):
            raise RuntimeError(f"substituted moments for {name}")

    with pytest.raises(RuntimeError, match="substituted moments for signal"):
        RejectingValidator.validate_optimizer_state(owned, incoming, 1)
    state["exp_avg_sq"][0] = -1
    original = {key: value.clone() for key, value in state.items()}
    with pytest.raises(
        RuntimeError, match="Incompatible Neuron optimizer checkpoint for signal"
    ):
        validator.validate_optimizer_state(owned, incoming, 1)
    assert all(torch.equal(value, original[key]) for key, value in state.items())
