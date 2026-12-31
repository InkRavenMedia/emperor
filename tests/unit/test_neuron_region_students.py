"""Exercise per-neuron student preparation and freezing in routed ViT batches."""

from dataclasses import replace

import pytest
import torch

from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.neuron import NeuronRegionConfig, NucleusConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_region_encoders import expert_counts, vit_config


def encoder(layers: int, experts: int) -> NucleusConfig:
    config = vit_config(experts=experts, stack_num_layers=layers)
    return config.experiment_config.encoder_config.neuron_config.nucleus_config


def choose_route(sampler, index: int) -> None:
    projection = sampler.router.model.layers[0].model
    projection.weight_params.zero_()
    projection.bias_params.fill_(-20)
    projection.bias_params[index] = 20


@pytest.mark.parametrize("student_layers, student_experts", [(2, 2), (1, 4)])
def test_one_a_neuron_can_prepare_a_student_with_more_layers_or_experts(
    student_layers: int, student_experts: int
) -> None:
    config = vit_config(
        experts=4,
        cluster_x_axis_total_neurons=3,
        cluster_max_steps=2,
        cluster_halting_flag=False,
    )
    grid = config.experiment_config.encoder_config
    grid.nucleus_regions = (
        NeuronRegionConfig(
            minimum=(2, 1, 1),
            maximum=(3, 1, 1),
            nucleus_config=encoder(layers=1, experts=2),
            student_after_batches=1_000_000,
            student_config=encoder(layers=student_layers, experts=student_experts),
        ),
    )
    cluster = grid.build().train()
    core = cluster.cluster["neuron_1_1_1"]
    selected = cluster.cluster["neuron_2_1_1"]
    neighbor = cluster.cluster["neuron_3_1_1"]
    active = selected.nucleus
    assert len(active.model.layers) == 1 and expert_counts(selected) == {2}
    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    visits = []

    with torch.no_grad():
        # Route both rows from C to A and visit that same A again in one batch.
        choose_route(cluster.entry_sampler, 0)
        for site in (core, selected):
            route = site.terminal.neuron_connections.tolist().index([2, 1, 1])
            choose_route(site.terminal.sampler, route)
        core.batch_counter.fill_(999_998)
        selected.processed_batches.fill_(999_998)
        neighbor.processed_batches.fill_(999_999)
        with selected.register_forward_pre_hook(lambda _, args: visits.append(args[0])):
            before = cluster(state)
        assert len(visits) == 2
        assert selected.processed_batches.item() == 999_999
        assert cluster.prepare_student(2, 1, 1) is None
        cluster(state)
        assert selected.processed_batches.item() == 1_000_000
        assert selected.student is None
        assert core.batch_counter.item() == 1_000_000
        assert not hasattr(core, "processed_batches")

    student = cluster.prepare_student(2, 1, 1)
    assert student is selected.student and student is not None
    assert cluster.prepare_student(2, 1, 1) is None
    assert len(student.model.layers) == student_layers
    mixture = SoftMixtureOfExpertsConfig().registry_owner()
    counts = {m.num_experts for m in student.modules() if isinstance(m, mixture)}
    assert counts == {student_experts}
    probe = replace(visits[0], hidden=visits[0].hidden.detach().requires_grad_())
    with torch.no_grad():
        torch.testing.assert_close(cluster(state).hidden, before.hidden)
        expected = active(replace(probe)).hidden
        prediction = student(replace(probe)).hidden
    assert selected.nucleus is active
    assert cluster.prepare_student(2, 1, 1) is None
    assert neighbor.processed_batches.item() == 999_999
    assert cluster.prepare_student(1, 1, 1) is None
    assert cluster.prepare_student(3, 1, 1) is None
    assert core.student is None and neighbor.student is None
    assert len(core.nucleus.model.layers) == 2 and expert_counts(core) == {4}

    loss = selected.imitation_loss(probe)
    torch.testing.assert_close(loss, (prediction - expected).square().mean())
    loss.backward()
    assert probe.hidden.grad is None
    trainable = set(student.parameters())
    assert any(p.grad is not None and p.grad.abs().any() for p in trainable)
    assert all(p.grad is None for p in cluster.parameters() if p not in trainable)


def has_gradient(module: torch.nn.Module) -> bool:
    return any(p.grad is not None and p.grad.abs().any() for p in module.parameters())


@pytest.mark.parametrize("detach", [False, True])
def test_frozen_a_preserves_core_gradients_unless_detached_and_can_imitate(
    detach: bool,
) -> None:
    config = vit_config(
        experts=2,
        stack_num_layers=1,
        cluster_x_axis_total_neurons=2,
        cluster_max_steps=2,
        cluster_halting_flag=False,
    )
    grid = config.experiment_config.encoder_config
    grid.nucleus_regions = (
        NeuronRegionConfig(
            minimum=(2, 1, 1),
            maximum=(2, 1, 1),
            nucleus_config=encoder(layers=1, experts=2),
            freeze_after_batches=1,
            detach_frozen_output=detach,
            student_after_batches=1,
            student_config=encoder(layers=2, experts=2),
        ),
    )
    cluster = grid.build().train()
    core = cluster.cluster["neuron_1_1_1"]
    site = cluster.cluster["neuron_2_1_1"]
    active_parameters = tuple(site.parameters())
    with torch.no_grad():
        # A self-hop also exercises A's terminal before and after the freeze.
        choose_route(cluster.entry_sampler, 0)
        for sender in (core, site):
            route = sender.terminal.neuron_connections.tolist().index([2, 1, 1])
            choose_route(sender.terminal.sampler, route)

    state = TransformerEncoderLayerState(torch.randn(2, 5, 8))
    first = cluster(state)
    first.hidden.square().mean().backward()
    assert site.processed_batches.item() == 1
    assert has_gradient(site.nucleus) and has_gradient(core.nucleus)
    assert all(p.grad is not None for p in site.terminal.parameters())

    cluster.zero_grad(set_to_none=True)
    student = cluster.prepare_student(2, 1, 1)
    assert student is not None
    frozen = cluster(state)
    torch.testing.assert_close(frozen.hidden, first.hidden)
    frozen.hidden.square().mean().backward()
    assert all(p.grad is None for p in site.parameters())
    # Constant routing scores isolate the hidden path from routing gradients.
    assert has_gradient(core.nucleus) is not detach

    cluster.zero_grad(set_to_none=True)
    site.imitation_loss(state).backward()
    assert has_gradient(student)
    assert all(p.grad is None for p in active_parameters)

    cluster.zero_grad(set_to_none=True)
    cluster.resume_updates(2, 1, 1)
    cluster(state).hidden.square().mean().backward()
    assert has_gradient(site.nucleus) and has_gradient(core.nucleus)
    assert all(p.grad is not None for p in site.terminal.parameters())
    assert all(p.grad is None for p in student.parameters())
