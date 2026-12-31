"""Autograd lifetimes and storage ownership across optional learning policies."""

import gc
import math
import pickle
from copy import deepcopy
from dataclasses import replace
from weakref import ref

import pytest
import torch

from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_promotion import new_config
from unit.test_neuron_region_branches import two_branches
from unit.test_neuron_region_memory import memory_cluster
from unit.test_neuron_region_updates import routed_cluster


def fail_hook(*_):
    raise RuntimeError("interrupted")


@pytest.mark.parametrize("interrupt", ["stop-at-output", "hook-exception"])
def test_unfinished_backward_can_be_retried_before_promotion(interrupt):
    site = NeuronTestCase().neuron_config().build()
    teacher = site.nucleus
    student = site.attach_student(new_config())
    source = torch.ones(2, 4, requires_grad=True)
    hidden = site.process_signal(source)
    if interrupt == "stop-at-output":
        torch.autograd.grad(hidden.sum(), hidden)
    else:
        with (
            hidden.register_hook(fail_hook),
            pytest.raises(RuntimeError, match="interrupted"),
        ):
            hidden.sum().backward()
    assert teacher.model.weight.grad is None
    with pytest.raises(RuntimeError, match="backward"):
        site.promote_student(probe=source)
    assert site.nucleus is teacher and site.student is student
    hidden.sum().backward()
    torch.testing.assert_close(teacher.model.weight.grad, torch.full((4, 4), 2.0))
    site.zero_grad(set_to_none=True)
    assert site.promote_student(probe=source) is teacher
    assert site.nucleus is student


def test_failure_after_output_node_does_not_finish_an_interrupted_graph():
    site = NeuronTestCase().neuron_config().build()
    site.attach_student(new_config())
    source = torch.ones(2, 4, requires_grad=True)
    hidden = site.process_signal(source)
    with (
        source.register_hook(fail_hook),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        hidden.sum().backward()
    site.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="backward"):
        site.discard_student()
    # The failing backward may have already freed the saved matrix. Drop the
    # failed result and start a fresh operation instead of retrying it.
    del hidden
    gc.collect()
    site.discard_student()


def test_terminal_probabilities_are_an_independent_pending_output():
    site = NeuronTestCase().neuron_config().build()
    site.attach_student(new_config())
    site.nucleus.requires_grad_(False)
    # Only the terminal probabilities need gradients. The hidden output is
    # constant, and the zero-weight auxiliary loss has been discarded.
    probabilities = site(torch.ones(2, 4))[1]
    assert probabilities.requires_grad
    with pytest.raises(RuntimeError, match="backward"):
        site.discard_student()
    probabilities[:, 0].sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().any() for p in site.terminal.parameters()
    )
    site.zero_grad(set_to_none=True)
    site.discard_student()


def test_cluster_boundary_follows_copy_and_pickle_without_retaining_owner():
    cluster = two_branches(detach=False)
    for replica in (cluster, deepcopy(cluster), pickle.loads(pickle.dumps(cluster))):
        assert all(site.boundary.owner is replica for site in replica.cluster.values())
    site = next(iter(replica.cluster.values()))
    owner = ref(replica)
    del replica
    gc.collect()
    assert owner() is None and site.boundary.owner is None


@pytest.mark.parametrize("alias", ["same", "transpose", "student", "entry"])
def test_full_freeze_rejects_storage_shared_with_other_owners_before_mutation(alias):
    cluster, first, second = routed_cluster()
    second.processed_batches.fill_(1)
    weight = first.nucleus.model.weight
    if alias == "same":
        second.nucleus.model.weight_params = weight
    elif alias == "transpose":
        second.nucleus.model.weight_params = torch.nn.Parameter(weight.detach().T)
    else:
        weight = second.nucleus.model.weight_params
        other = (
            second.attach_student(new_config())
            if alias == "student"
            else cluster.entry_sampler
        )
        other.register_parameter("alias", torch.nn.Parameter(weight.detach()[1:]))
    flags = [p.requires_grad for p in cluster.parameters()]
    gradient = weight.grad = torch.ones_like(weight)
    with pytest.raises(ValueError, match="shar"):
        cluster(torch.ones(2, 4))
    assert second.processed_batches.item() == 1
    assert [p.requires_grad for p in cluster.parameters()] == flags
    assert weight.grad is gradient


def test_previously_frozen_memory_view_cannot_drift_via_its_trainable_owner():
    cluster, _, site, memory = memory_cluster()
    site.processed_batches.fill_(1)
    weight = memory.model.weight_params
    alias = torch.nn.Parameter(weight.detach()[0], requires_grad=False)
    memory.register_parameter("disabled_row", alias)
    with pytest.raises(ValueError, match="shar"):
        cluster(TransformerEncoderLayerState(torch.randn(2, 5, 8)))
    assert site.processed_batches.item() == 1
    assert weight.requires_grad and not alias.requires_grad


def test_failed_protected_visit_preserves_prior_gradients_including_frozen_bias():
    cluster, _, site = routed_cluster(detach_frozen_output=True)
    site.processed_batches.fill_(1)
    site.nucleus.model.bias_params.requires_grad_(False)
    flags = {p: p.requires_grad for p in site.parameters()}
    gradients = {p: torch.ones_like(p) for p in site.parameters()}
    for p, gradient in gradients.items():
        p.grad = gradient
    with (
        site.nucleus.register_forward_pre_hook(fail_hook),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        cluster(torch.ones(2, 4))
    assert not site.detach_output and site.processed_batches.item() == 1
    assert all(
        p.grad is gradients[p] and p.requires_grad == flags[p]
        for p in site.parameters()
    )
    cluster(torch.ones(2, 4))
    assert all(p.grad is None for p in site.parameters())


def test_mixed_branches_match_finite_difference_with_signal_dependent_auxiliary():
    cluster = two_branches(detach=False).double()
    frozen, sender, trainable = cluster.cluster.values()
    old_sampler = sender.terminal.sampler
    sampler = replace(old_sampler.cfg, zero_centred_loss_weight=0.5).build().double()
    sampler.load_state_dict(old_sampler.state_dict())
    sender.terminal.sampler = sampler
    slot = sender.terminal.neuron_connections.tolist().index([1, 1, 1])
    projection = sampler.router.model.layers[0].model
    with torch.no_grad():
        projection.weight_params[0, slot] = 1.0
    # At x[0] = 0 the frozen branch has mass 3/4, the other 1/4. Varying
    # this coordinate changes both the combined signal and the router loss.
    x = torch.tensor([[0.0, 0.5, 1.5, -1.0]], dtype=torch.double, requires_grad=True)
    output, auxiliary = cluster(x)
    torch.testing.assert_close(output, 2.75 * x)
    assert auxiliary.item() == pytest.approx(0.5 * math.log(4) ** 2)
    (output.sum() + auxiliary).backward()
    assert all(p.grad is None for p in frozen.parameters())
    assert trainable.nucleus.model.weight_params.grad.abs().any()
    expected = 2.75 + 0.75 * 0.25 + 0.75 * math.log(4)
    assert x.grad[0, 0].item() == pytest.approx(expected)
    perturbation = torch.zeros_like(x)
    perturbation[0, 0] = 1e-4
    with torch.no_grad():
        plus, plus_aux = cluster(x + perturbation)
        minus, minus_aux = cluster(x - perturbation)
    difference = (plus.sum() + plus_aux - minus.sum() - minus_aux) / 2e-4
    assert difference.item() == pytest.approx(expected, rel=1e-6)


def test_split_signal_penalty_blocks_promotion_until_its_own_backward():
    class PenalizedProjection(torch.nn.Linear):
        def get_auxiliary_loss(self):
            return self.weight.square().sum()

    site = NeuronTestCase().neuron_config().build()
    teacher = site.nucleus
    teacher.model = PenalizedProjection(4, 4)
    student = site.attach_student(new_config())
    inputs = torch.ones(2, 4, requires_grad=True)
    state = site.process_signal_state(inputs)
    assert state.loss is not None
    state.hidden.sum().backward()
    site.zero_grad(set_to_none=True)
    with pytest.raises(RuntimeError, match="backward"):
        site.promote_student(probe=inputs)
    assert site.nucleus is teacher and site.student is student
    state.loss.backward()
    torch.testing.assert_close(teacher.model.weight.grad, 2 * teacher.model.weight)
    site.zero_grad(set_to_none=True)
    assert site.promote_student(probe=inputs) is teacher


def test_direct_sequence_nucleus_call_also_protects_the_active_processor():
    from unit.test_neuron_expert_introduction import introduction

    _, cluster = introduction(promoted=False)
    site = cluster.cluster["neuron_2_1_1"]
    probe = TransformerEncoderLayerState(
        hidden=torch.randn(2, 5, 8, requires_grad=True)
    )
    output = site.process_sequence_nucleus(probe)
    with pytest.raises(RuntimeError, match="backward"):
        cluster.discard_student(2, 1, 1)
    output.hidden.square().sum().backward()
    del output
    site.zero_grad(set_to_none=True)
    cluster.discard_student(2, 1, 1)
