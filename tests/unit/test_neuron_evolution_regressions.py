"""Use the public lifecycle on two independently routed sites in one region."""

from dataclasses import replace
from io import BytesIO

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    LocalLearningBatch,
    NeuronClusterConfig,
    NeuronEvolutionStage,
    NeuronRegionConfig,
    NucleusConfig,
)
from unit.test_neuron import NeuronTestCase
from unit.test_neuron_region_students import choose_route
from unit.test_transformer import linear_stack

LEFT = (1, 1, 1)
RIGHT = (2, 1, 1)
PROBE = torch.tensor([[1.0, -0.5, 0.3, 0.1], [1.5, 0.5, 0.25, -0.75]])


def grid_config(*, imitation_batches=None, frozen=False):
    fixtures = NeuronTestCase()
    neuron = fixtures.neuron_config()
    neuron.terminal_config.sampler_config = fixtures.sampler_config(top_k=1)
    linear = LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=True)
    adaptive = AdaptiveLinearLayerConfig(
        input_dim=4,
        output_dim=4,
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=MatrixWeightsMixtureConfig(
                input_dim=4,
                output_dim=4,
                num_experts=3,
                model_config=linear_stack(4, 3),
            )
        ),
    )
    stages = (
        NeuronEvolutionStage(
            2, NucleusConfig(linear), imitation_batches=imitation_batches
        ),
        NeuronEvolutionStage(4, NucleusConfig(adaptive)),
    )
    return NeuronClusterConfig(
        x_axis_total_neurons=2,
        y_axis_total_neurons=1,
        z_axis_total_neurons=1,
        neuron_config=neuron,
        max_steps=1,
        nucleus_regions=(
            NeuronRegionConfig(
                LEFT,
                RIGHT,
                neuron.nucleus_config,
                evolution_stages=stages,
                freeze_after_batches=1 if frozen else None,
            ),
        ),
    )


@torch.no_grad()
def choose_site(cluster, coordinate):
    # One entry and a self-hop give two visits to this site, none to its neighbor.
    index = cluster.entry_coordinates.tolist().index(list(coordinate))
    site = cluster.cluster[f"neuron_{coordinate[0]}_1_1"]
    hop = site.terminal.neuron_connections.tolist().index(list(coordinate))
    choose_route(cluster.entry_sampler, index)
    choose_route(site.terminal.sampler, hop)
    return site


def round_trip(**states):
    stream = BytesIO()
    torch.save(states, stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


@torch.no_grad()
def test_cumulative_thresholds_are_per_receiver_and_discard_does_not_skip_stages():
    config = grid_config()
    cluster = config.build()
    left = choose_site(cluster, LEFT)
    cluster(PROBE)
    assert left.batch_counter.item() == 2 and left.processed_batches.item() == 1
    assert cluster.prepare_student(*LEFT) is None
    cluster(PROBE)
    right = choose_site(cluster, RIGHT)
    cluster(PROBE)
    first = cluster.prepare_student(*LEFT)
    assert first is not None and cluster.prepare_student(*RIGHT) is None
    cluster.discard_student(*LEFT)
    assert left.student is None and int(left.evolution_stage) == 0
    assert left.processed_batches.item() == 2 and right.processed_batches.item() == 1

    restarted = config.build()
    restarted.load_state_dict(
        round_trip(model=cluster.state_dict())["model"], strict=True
    )
    left, right = restarted.cluster.values()
    assert left.student is right.student is None
    retry = restarted.prepare_student(*LEFT)
    assert retry is not None and retry is not first
    assert retry.model.bias_params is not None
    restarted.promote_student(*LEFT, probe=PROBE)
    assert left.nucleus is retry and int(left.evolution_stage) == 1
    restarted(PROBE)  # The entry is still on the right after restore.
    assert restarted.prepare_student(*RIGHT) is not None
    choose_site(restarted, LEFT)
    restarted(PROBE)
    assert restarted.prepare_student(*LEFT) is None
    restarted(PROBE)
    final = restarted.prepare_student(*LEFT)
    assert final is not None and isinstance(
        final.model_config, AdaptiveLinearLayerConfig
    )
    assert right.student.model.bias_params is not None
    assert int(right.evolution_stage) == 0 and int(right.processed_batches) == 2
    restarted.promote_student(*LEFT, probe=PROBE)
    assert restarted.prepare_student(*LEFT) is None
    assert (int(left.evolution_stage), int(left.processed_batches)) == (2, 4)


@pytest.mark.parametrize("bias", [True, False], ids=["same-size", "smaller"])
@torch.no_grad()
def test_scheduled_target_must_be_larger_than_the_current_stage(bias):
    config = grid_config()
    region = config.nucleus_regions[0]
    first, second = region.evolution_stages
    target = NucleusConfig(LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=bias))
    region.evolution_stages = (first, replace(second, nucleus_config=target))
    cluster = config.build()
    site = choose_site(cluster, LEFT)
    cluster(PROBE)
    cluster(PROBE)
    active = cluster.prepare_student(*LEFT)
    cluster.promote_student(*LEFT, probe=PROBE)
    cluster(PROBE)
    cluster(PROBE)
    random_state = torch.random.get_rng_state()
    with pytest.raises(ValueError):
        cluster.prepare_student(*LEFT)
    assert site.nucleus is active and site.student is None
    assert int(site.evolution_stage) == 1 and int(site.processed_batches) == 4
    assert torch.equal(random_state, torch.random.get_rng_state())


def test_pending_student_and_task_graphs_both_block_ownership_changes():
    cluster = grid_config().build()
    site = choose_site(cluster, LEFT)
    with torch.no_grad():
        cluster(PROBE)
        cluster(PROBE)
    student = cluster.prepare_student(*LEFT)
    task_loss = cluster(PROBE)[0].square().sum()
    imitation_loss = site.imitation_loss(PROBE)
    for loss in (task_loss, imitation_loss):
        with pytest.raises(RuntimeError, match="backward"):
            cluster.discard_student(*LEFT)
        with pytest.raises(RuntimeError, match="backward"):
            cluster.promote_student(*LEFT, probe=PROBE)
        assert site.student is student and int(site.evolution_stage) == 0
        loss.backward()
        cluster.zero_grad(set_to_none=True)
    cluster.discard_student(*LEFT)
    assert site.student is None


@torch.no_grad()
def test_impossible_progress_fails_before_either_site_is_reconstructed():
    config = grid_config()
    live = config.build()
    for position in (LEFT, RIGHT):
        choose_site(live, position)
        live(PROBE)
        live(PROBE)
        live.prepare_student(*position)
    live.promote_student(*LEFT, probe=PROBE)
    saved = round_trip(model=live.state_dict())["model"]
    # Left is promoted, right is ready with a prepared first-stage candidate.
    for key, invalid in (
        ("cluster.neuron_1_1_1.processed_batches", 1),
        ("cluster.neuron_1_1_1.evolution_stage", 3),
        ("cluster.neuron_2_1_1.processed_batches", 1),
        ("cluster.neuron_2_1_1.evolution_stage", 1),
    ):
        fresh = config.build()
        original = round_trip(model=fresh.state_dict())["model"]
        before = tuple(fresh.parameters())
        corrupt = saved | {key: torch.tensor(invalid)}
        with pytest.raises((RuntimeError, ValueError)):
            fresh.load_state_dict(corrupt, strict=True)
        assert all(p is q for p, q in zip(before, fresh.parameters(), strict=True))
        torch.testing.assert_close(original, fresh.state_dict(), rtol=0, atol=0)


@torch.no_grad()
def test_direct_replacement_rejects_storage_shared_with_another_site():
    config = replace(grid_config(), nucleus_regions=())
    live = config.build()
    left, right = live.cluster.values()
    old = left.nucleus
    proposal = NucleusConfig(
        LinearLayerConfig(input_dim=4, output_dim=4, bias_flag=True)
    )
    live.register_replacement(proposal)
    candidate = proposal.build()
    candidate.model.weight_params = torch.nn.Parameter(
        right.nucleus.model.weight.detach()
    )
    assert candidate.model.weight_params is not right.nucleus.model.weight
    with pytest.raises(ValueError, match="shar"):
        live.replace_nucleus(*LEFT, candidate, probe=PROBE)
    assert left.nucleus is old
    independent = proposal.build()
    live.replace_nucleus(*LEFT, independent, probe=PROBE)
    saved = round_trip(model=live.state_dict())["model"]
    restored = config.build()
    restored.register_replacement(proposal)
    restored.load_state_dict(saved, strict=True)
    torch.testing.assert_close(restored.state_dict(), saved, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.cluster["neuron_1_1_1"].process_signal(PROBE), independent(PROBE)
    )


@pytest.mark.training
def test_discard_resets_imitation_credit_but_keeps_frozen_teacher_and_usage():
    cluster = grid_config(imitation_batches=1, frozen=True).build()
    site = choose_site(cluster, LEFT)
    with torch.no_grad():
        cluster(PROBE)
        cluster(PROBE)
    student = cluster.prepare_student(*LEFT)
    original = site.nucleus.model.weight.detach().clone()
    candidate = student.model.weight_params.detach().clone()
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.01)
    site.train_student(PROBE, optimizer)
    assert not torch.equal(student.model.weight_params, candidate)
    assert int(site.imitation_steps) == 1 and int(site.processed_batches) == 2
    assert torch.equal(original, site.nucleus.model.weight)
    cluster.discard_student(*LEFT, student_optimizer=optimizer)
    assert not optimizer.state and not optimizer.param_groups[0]["params"]
    assert int(site.imitation_steps) == 0
    new = cluster.prepare_student(*LEFT)
    assert new is not student and new is not None
    with pytest.raises(RuntimeError, match="imitation"):
        cluster.promote_student(*LEFT, probe=PROBE)
    assert torch.equal(original, site.nucleus.model.weight)
    assert int(site.evolution_stage) == 0 and int(site.processed_batches) == 2


def task_state(cluster):
    named = {p: name for name, p in cluster.named_parameters()}
    parameters = list(LocalLearningBatch.outer_parameters(cluster))
    optimizer = torch.optim.AdamW(
        [dict(params=parameters, param_names=[named[p] for p in parameters])],
        lr=0.02,
    )
    return optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)


@pytest.mark.training
def test_strict_resume_matches_uninterrupted_adamw_and_schedule_after_promotion():
    config = grid_config()
    live = config.build()
    site = choose_site(live, LEFT)
    optimizer, scheduler = task_state(live)

    def update(cluster, task, schedule, inputs):
        output, loss = cluster(inputs)
        (output.square().mean() + loss).backward()
        task.step()
        schedule.step()
        task.zero_grad(set_to_none=True)
        return output.detach()

    update(live, optimizer, scheduler, PROBE)
    update(live, optimizer, scheduler, PROBE + 0.2)
    student = live.prepare_student(*LEFT)
    dedicated = torch.optim.Adam(student.parameters(), lr=0.01)
    site.train_student(PROBE, dedicated)
    retired = live.promote_student(
        *LEFT,
        probe=PROBE,
        optimizers=(optimizer,),
        schedulers=(scheduler,),
        student_optimizer=dedicated,
    )
    assert not dedicated.state and not dedicated.param_groups[0]["params"]
    assert site.nucleus is student and set(retired.parameters()).isdisjoint(
        optimizer.state
    )
    assert optimizer.param_groups[0]["param_names"] == list(
        dict(live.named_parameters())
    )
    update(live, optimizer, scheduler, PROBE - 0.1)
    assert all(optimizer.state[p]["step"].item() == 1 for p in student.parameters())
    checkpoint = round_trip(
        model=live.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
    )
    resumed = config.build()
    resumed.load_state_dict(checkpoint["model"], strict=True)
    restored_task, restored_schedule = task_state(resumed)
    assert (
        restored_task.param_groups[0]["param_names"]
        == optimizer.param_groups[0]["param_names"]
    )
    restored_task.load_state_dict(checkpoint["optimizer"])
    restored_schedule.load_state_dict(checkpoint["scheduler"])
    expected = update(live, optimizer, scheduler, PROBE + 0.7)
    actual = update(resumed, restored_task, restored_schedule, PROBE + 0.7)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_dict(), live.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        restored_task.state_dict()["state"],
        optimizer.state_dict()["state"],
        rtol=0,
        atol=0,
    )
    assert (
        restored_task.state_dict()["param_groups"]
        == optimizer.state_dict()["param_groups"]
    )
    assert scheduler.state_dict() == restored_schedule.state_dict()
    assert resumed.prepare_student(*LEFT) is not None
