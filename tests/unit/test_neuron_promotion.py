"""Explicit processor swaps, with no training loop or optimizer step."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from emperor.layers import RecurrentCompressionConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import LocalLearningBatch, NucleusConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase
from unit.test_transformer import encoder_stack


def new_config(width=4):
    return NucleusConfig(
        LinearLayerConfig(input_dim=4, output_dim=width, bias_flag=True)
    )


def task_optimizer(site):
    names = {p: "model.site." + key for key, p in site.named_parameters()}
    retired = set(site.nucleus.parameters())
    if site.sequence_compressor is not None:
        retired.update(site.sequence_compressor.parameters())
    parameters = list(LocalLearningBatch.outer_parameters(site))
    groups = []
    for own, lr in [(True, 0.02), (False, 0.003)]:
        members = [p for p in parameters if (p in retired) == own]
        groups.append(
            dict(params=members, param_names=[names[p] for p in members], lr=lr)
        )
    optimizer = torch.optim.AdamW(groups)
    for p in parameters:
        optimizer.state[p] = dict(
            step=torch.tensor(5.0),
            exp_avg=torch.ones_like(p),
            exp_avg_sq=torch.ones_like(p),
        )
    return optimizer


def assert_unchanged(optimizer, saved):
    current = optimizer.state_dict()
    assert current["param_groups"] == saved["param_groups"]
    torch.testing.assert_close(current["state"], saved["state"], rtol=0, atol=0)


def test_direct_swap_keeps_the_trained_instance_and_unrelated_optimizer_state():
    site = NeuronTestCase().neuron_config().build().eval()
    old = site.nucleus
    terminal = site.terminal
    optimizer = task_optimizer(site)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 4)
    schedule = deepcopy(scheduler.state_dict())
    retained = {p: optimizer.state[p] for p in terminal.parameters()}
    replacement = new_config().build()
    with torch.no_grad():
        replacement.model.weight_params.copy_(torch.eye(4))
        replacement.model.bias_params.fill_(3)
    probe = torch.randn(2, 4, requires_grad=True)
    random_state = torch.random.get_rng_state()
    retired = site.replace_nucleus(
        replacement, probe=probe, optimizers=(optimizer,), schedulers=(scheduler,)
    )
    assert retired is old and site.nucleus is replacement and not replacement.training
    assert site.cfg.nucleus_config == replacement.cfg
    assert site.terminal is terminal and site.batch_counter.item() == 0
    assert torch.equal(random_state, torch.random.get_rng_state())
    assert scheduler.state_dict() == schedule
    assert set(optimizer.state) == set(retained)
    assert all(optimizer.state[p] is saved for p, saved in retained.items())
    group = optimizer.param_groups[0]
    assert list(map(id, group["params"])) == list(map(id, replacement.parameters()))
    assert group["param_names"] == [
        "model.site.nucleus." + name for name, _ in replacement.named_parameters()
    ]
    assert [g["lr"] for g in optimizer.param_groups] == [0.02, 0.003]
    result = site.process_signal(probe)
    torch.testing.assert_close(result, probe + 3)
    result.sum().backward()
    assert all(p.grad is not None for p in replacement.parameters())
    assert all(p.grad is None for p in old.parameters())


def test_promotion_reproduces_the_uncompressed_student_and_retires_both_owners():
    template = NeuronTestCase().full_sampler_neuron_config(
        model_config=encoder_stack(4, num_layers=1)
    )
    template.sequence_compression_config = RecurrentCompressionConfig(max_slots=2)
    site = template.build().eval()
    retired = set(site.sequence_compressor.parameters()) | set(
        site.nucleus.parameters()
    )
    student = site.attach_student(NucleusConfig(encoder_stack(4, num_layers=2)))
    task = task_optimizer(site)
    dedicated = torch.optim.Adam(student.parameters())
    dedicated.state[next(student.parameters())]["step"] = torch.tensor(5.0)
    source = TransformerEncoderLayerState(
        torch.randn(2, 5, 4),
        key_padding_mask=torch.tensor([[False] * 5, [False] * 3 + [True] * 2]),
    )
    with torch.no_grad():
        expected = student(deepcopy(source)).hidden
    old = site.nucleus
    assert (
        site.promote_student(
            probe=source, optimizers=(task,), student_optimizer=dedicated
        )
        is old
    )
    assert site.nucleus is student and site.student is site.sequence_compressor is None
    assert site.cfg.nucleus_config == student.cfg
    assert site.cfg.sequence_compression_config is None
    assert not dedicated.state and not dedicated.param_groups[0]["params"]
    assert set(task.param_groups[0]["params"]) == set(student.parameters())
    assert [id(p) for g in task.param_groups for p in g["params"]] == [
        id(p) for p in site.parameters()
    ]
    assert retired.isdisjoint(task.state)
    with torch.no_grad():
        torch.testing.assert_close(site(source).hidden, expected)
        fresh = site.cfg.build().eval()
        fresh.load_state_dict(site.state_dict(), strict=True)
        restored = task_optimizer(fresh)
        restored.load_state_dict(task.state_dict())
        assert [p.shape for p in restored.param_groups[0]["params"]] == [
            p.shape for p in student.parameters()
        ]
        torch.testing.assert_close(fresh(source).hidden, expected)


def test_discard_retires_only_the_dedicated_optimizer():
    site = NeuronTestCase().neuron_config().build()
    active = site.nucleus
    student = site.attach_student(new_config())
    optimizer = torch.optim.Adam(student.parameters())
    optimizer.state[next(student.parameters())]["step"] = torch.tensor(3.0)
    with pytest.raises((ValueError, RuntimeError), match="student"):
        site.discard_student(student_optimizer=torch.optim.SGD(site.parameters(), lr=1))
    assert site.student is student
    site.discard_student(student_optimizer=optimizer)
    assert site.student is None and site.nucleus is active
    assert not optimizer.state and not optimizer.param_groups[0]["params"]


def test_no_mutation_for_bad_candidate_probe_or_unfinished_gradients():
    site = NeuronTestCase().neuron_config().build()
    old = site.nucleus
    sample = torch.ones(2, 4)
    replacement = new_config().build()
    with pytest.raises((ValueError, RuntimeError)):
        site.replace_nucleus(new_config(1).build(), probe=sample)
    with pytest.raises((ValueError, RuntimeError)):
        site.replace_nucleus(replacement, probe=sample[:0])
    with pytest.raises((ValueError, RuntimeError)):
        site.replace_nucleus(old, probe=sample)
    shared = new_config().build()
    shared.model.weight_params = old.model.weight
    with pytest.raises((ValueError, RuntimeError)):
        site.replace_nucleus(shared, probe=sample)
    replacement.model.bias_params.grad = torch.ones(4)
    with pytest.raises((ValueError, RuntimeError), match="grad"):
        site.replace_nucleus(replacement, probe=sample)
    assert site.nucleus is old and site.batch_counter.item() == 0


def test_probe_rejects_changed_masks_and_isolates_buffers_and_random_state():
    template = NeuronTestCase().full_sampler_neuron_config(
        model_config=encoder_stack(4, num_layers=1)
    )
    site = template.build().eval()
    active = site.nucleus
    replacement = template.nucleus_config.build()
    replacement.register_buffer("calls", torch.zeros(()))
    probe = TransformerEncoderLayerState(
        torch.randn(2, 4, 4), attention_mask=torch.zeros(4, 4, dtype=torch.bool)
    )
    random_state = torch.random.get_rng_state()

    def alter_mask(module, _, output):
        torch.rand(3)
        module.calls.add_(1)
        return replace(output, attention_mask=~output.attention_mask)

    with (
        replacement.register_forward_hook(alter_mask),
        pytest.raises(ValueError, match="mask"),
    ):
        site.replace_nucleus(replacement, probe=probe)
    assert replacement.training and replacement.calls.item() == 0
    assert site.nucleus is active and not probe.attention_mask.any()
    assert torch.equal(random_state, torch.random.get_rng_state())


def test_wrong_owner_and_scheduler_are_rejected_before_removing_state():
    site = NeuronTestCase().neuron_config().build()
    old = site.nucleus
    optimizer = task_optimizer(site)
    before = deepcopy(optimizer.state_dict())
    unrelated = torch.optim.SGD(site.terminal.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(unrelated, 2)
    for optimizers, schedulers in (
        ((unrelated,), ()),
        ((optimizer, optimizer), ()),
        ((optimizer,), (scheduler,)),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            site.replace_nucleus(
                new_config().build(),
                probe=torch.ones(2, 4),
                optimizers=optimizers,
                schedulers=schedulers,
            )
        assert site.nucleus is old
        assert_unchanged(optimizer, before)


def test_failed_promotion_restores_membership_state_labels_and_scheduler():
    site = NeuronTestCase().neuron_config().build().eval()
    old = site.nucleus
    student = site.attach_student(new_config()).train()
    task = task_optimizer(site)
    dedicated = torch.optim.Adam(student.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(task, 2)
    members = task.param_groups[0]["params"]
    labels = task.param_groups[0]["param_names"]
    before = deepcopy(task.state_dict())
    before_student = deepcopy(dedicated.state_dict())
    schedule = deepcopy(scheduler.state_dict())
    original_config = site.cfg

    def fail_commit(*args):
        assert site.nucleus is student
        assert set(task.param_groups[0]["params"]) == set(student.parameters())
        scheduler.base_lrs[0] = 999
        raise RuntimeError("injected finalization failure")

    with (
        patch(
            "emperor.neuron._optimizer_transaction.NeuronOptimizerLoadTransaction.commit",
            side_effect=fail_commit,
        ),
        pytest.raises(RuntimeError, match="injected finalization"),
    ):
        site.promote_student(
            probe=torch.ones(2, 4),
            optimizers=(task,),
            schedulers=(scheduler,),
            student_optimizer=dedicated,
        )
    assert site.nucleus is old and site.student is student and student.training
    assert site.cfg is original_config
    assert task.param_groups[0]["params"] is members
    assert task.param_groups[0]["param_names"] is labels
    assert_unchanged(task, before)
    assert_unchanged(dedicated, before_student)
    assert scheduler.state_dict() == schedule
