"""Atomic processor recovery and a deterministic continuation after failed promotion."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from emperor.neuron import NeuronEvolutionStage, NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron_evolution_regressions import (
    LEFT,
    PROBE,
    RIGHT,
    choose_site,
    grid_config,
    round_trip,
    task_state,
)
from unit.test_neuron_region_encoders import encoder_template


@torch.no_grad()
def incoming(config, promoted):
    live = config.build()
    for pos in (LEFT, RIGHT):
        choose_site(live, pos)
        live(PROBE)
        live(PROBE)
        live.prepare_student(*pos)
        if promoted:
            live.promote_student(*pos, probe=PROBE)
    return deepcopy(live.state_dict())


def identities(cluster):
    return (
        tuple(cluster.cluster.items()),
        tuple(cluster.named_modules()),
        tuple((name, id(value)) for name, value in cluster.named_parameters()),
        tuple((name, id(value)) for name, value in cluster.named_buffers()),
        tuple(
            (id(site.cfg), site.retired_processor_roles)
            for site in cluster.cluster.values()
        ),
        cluster.boundary.replaced,
        frozenset(cluster.checkpoint_removed_parameter_ids),
        cluster.growth_counters_are_global,
    )


@pytest.mark.parametrize("promoted", [False, True])
@pytest.mark.parametrize(
    "failure", ["missing", "extra", "registration", "sparse", "meta", "quantized"]
)
def test_failed_processor_reconstruction_preserves_the_live_cluster(promoted, failure):
    config = grid_config()
    saved = incoming(config, promoted)
    dest = config.build()
    before = identities(dest)
    weights = deepcopy(dest.state_dict())
    task, schedule = task_state(dest)
    membership = tuple(task.param_groups[0]["params"])
    right = dest.cluster["neuron_2_1_1"]
    rng = torch.get_rng_state()
    if failure == "registration":

        def reject(module, name, child):
            if module is right and name in ("student", "nucleus") and child is not None:
                raise RuntimeError("injected late registration failure")

        with (
            torch.nn.modules.module.register_module_module_registration_hook(reject),
            pytest.raises(RuntimeError, match="injected late registration"),
        ):
            dest.load_state_dict(saved, strict=True)
    else:
        corrupt = saved.copy()
        if failure == "missing":
            del corrupt[
                "cluster.neuron_2_1_1.terminal.sampler.sampler_model.default_loss"
            ]
        elif failure == "extra":
            corrupt["cluster.neuron_2_1_1.spurious"] = torch.ones(())
        else:
            role = "nucleus" if promoted else "student"
            key = f"cluster.neuron_2_1_1.{role}.model.weight_params"
            value = saved[key]
            if failure == "sparse":
                corrupt[key] = value.to_sparse()
            elif failure == "meta":
                corrupt[key] = value.to("meta")
            else:
                corrupt[key] = torch.quantize_per_tensor(value, 0.1, 0, torch.qint8)
        with pytest.raises(RuntimeError, match="Missing|Unexpected|copy|layout"):
            dest.load_state_dict(corrupt, strict=True)
    assert identities(dest) == before
    assert tuple(task.param_groups[0]["params"]) == membership
    assert schedule.get_last_lr() == [0.02]
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close(dest.state_dict(), weights, rtol=0, atol=0)
    dest.load_state_dict(saved, strict=True)
    torch.testing.assert_close(dest.state_dict(), saved, rtol=0, atol=0)


@pytest.mark.parametrize("promoted", [False, True])
def test_processor_reconstruction_cannot_invalidate_a_live_backward(promoted):
    config = grid_config()
    saved = incoming(config, promoted)
    dest = config.build()
    choose_site(dest, LEFT)
    sample = PROBE.clone().requires_grad_()
    pending = dest(sample)[0].square().sum()
    before = identities(dest)
    weights = deepcopy(dest.state_dict())
    with pytest.raises(RuntimeError, match="backward"):
        dest.load_state_dict(saved)
    assert identities(dest) == before
    torch.testing.assert_close(dest.state_dict(), weights, rtol=0, atol=0)
    pending.backward()
    assert sample.grad is not None and sample.grad.abs().any()
    dest.zero_grad(set_to_none=True)
    dest.load_state_dict(saved)


@pytest.mark.parametrize("promoted", [False, True])
@torch.no_grad()
def test_reconstructed_recurrent_processor_preserves_the_existing_key_migration(
    promoted,
):
    config = encoder_template(
        experts=2, stack_num_layers=1, cluster_max_steps=1, cluster_halting_flag=False
    )
    target = encoder_template(
        experts=3,
        stack_num_layers=2,
        recurrent_flag=True,
        recurrent_max_steps=5,
        recurrent_initial_iterations=2,
        recurrent_stack_halting_flag=True,
        recurrent_min_steps=1,
    ).neuron_config.nucleus_config
    config.nucleus_regions = (
        NeuronRegionConfig(
            LEFT,
            LEFT,
            config.neuron_config.nucleus_config,
            evolution_stages=(NeuronEvolutionStage(1, target),),
        ),
    )
    live = config.build()
    sample = TransformerEncoderLayerState(torch.randn(1, 5, 8))
    live(sample)
    live.prepare_student(*LEFT)
    if promoted:
        live.promote_student(*LEFT, probe=sample)
    old = {
        k.replace(".model.step.", ".model."): v for k, v in live.state_dict().items()
    }
    assert old.keys() != live.state_dict().keys()
    dest = config.build()
    before = identities(dest)
    weights = deepcopy(dest.state_dict())
    progress = next(
        key
        for key in old
        if key.endswith("recurrent_iteration_schedule.forward_call_progress")
    )
    corrupt = old | {progress: torch.tensor(-1)}
    with pytest.raises((ValueError, RuntimeError), match="progress"):
        dest.load_state_dict(corrupt, strict=True)
    assert identities(dest) == before
    torch.testing.assert_close(dest.state_dict(), weights, rtol=0, atol=0)
    dest.load_state_dict(old, strict=True)
    torch.testing.assert_close(dest.state_dict(), live.state_dict(), rtol=0, atol=0)


def task_update(model, optimizer, schedule, data):
    output, auxiliary = model(data)
    (output.square().mean() + auxiliary).backward()
    optimizer.step()
    schedule.step()
    optimizer.zero_grad(set_to_none=True)
    return output.detach()


def assert_optimizer_state(optimizer, expected):
    observed = optimizer.state_dict()
    assert observed["param_groups"] == expected["param_groups"]
    torch.testing.assert_close(observed["state"], expected["state"], rtol=0, atol=0)


@pytest.mark.training
def test_scenario_e_pending_backward_failed_promotion_and_exact_continuation():
    config = grid_config(imitation_batches=1)
    model = config.build()
    site = choose_site(model, LEFT)
    task, schedule = task_state(model)
    task_update(model, task, schedule, PROBE)
    task_update(model, task, schedule, PROBE + 0.1)
    student = model.prepare_student(*LEFT)
    dedicated = torch.optim.Adam(student.parameters(), lr=0.01)
    site.train_student(PROBE, dedicated)

    def promote():
        return model.promote_student(
            *LEFT,
            probe=PROBE,
            optimizers=(task,),
            schedulers=(schedule,),
            student_optimizer=dedicated,
        )

    output, auxiliary = model(PROBE + 0.25)
    pending = output.square().mean() + auxiliary
    original = identities(model)
    with pytest.raises(RuntimeError, match="backward"):
        promote()
    assert identities(model) == original
    pending.backward()
    task.step()
    schedule.step()
    task.zero_grad(set_to_none=True)
    baseline = round_trip(
        model=model.state_dict(),
        task=task.state_dict(),
        schedule=schedule.state_dict(),
        dedicated=dedicated.state_dict(),
    )
    active = site.nucleus

    def interrupt(*args, **kwargs):
        assert site.nucleus is student
        schedule.base_lrs[0] = 100
        raise RuntimeError("injected transaction failure")

    for owner in (
        "_optimizer_transaction.NeuronOptimizerLoadTransaction",
        "_optimizer_scheduler.NeuronSchedulerMutationTransaction",
    ):
        with (
            patch(f"emperor.neuron.{owner}.commit", side_effect=interrupt),
            pytest.raises(RuntimeError, match="injected transaction"),
        ):
            promote()
        assert identities(model) == original
        assert site.student is student and site.nucleus is active
        assert schedule.state_dict() == baseline["schedule"]
        torch.testing.assert_close(
            model.state_dict(), baseline["model"], rtol=0, atol=0
        )
        assert_optimizer_state(task, baseline["task"])
        assert_optimizer_state(dedicated, baseline["dedicated"])

    assert promote() is active
    assert site.nucleus is student and site.student is None
    assert not dedicated.state and not dedicated.param_groups[0]["params"]
    assert set(active.parameters()).isdisjoint(task.state)
    saved = round_trip(
        model=model.state_dict(),
        task=task.state_dict(),
        schedule=schedule.state_dict(),
    )
    resumed = config.build()
    resumed.load_state_dict(saved["model"], strict=True)
    resumed_task, resumed_schedule = task_state(resumed)
    resumed_task.load_state_dict(saved["task"])
    resumed_schedule.load_state_dict(saved["schedule"])

    # A separate branch from before both injected failures takes the same legal step.
    control = config.build()
    control.load_state_dict(baseline["model"], strict=True)
    clean_task, clean_schedule = task_state(control)
    clean_task.load_state_dict(baseline["task"])
    clean_schedule.load_state_dict(baseline["schedule"])
    control.promote_student(
        *LEFT,
        probe=PROBE,
        optimizers=(clean_task,),
        schedulers=(clean_schedule,),
    )
    expected = task_update(control, clean_task, clean_schedule, PROBE - 0.2)
    actual = task_update(resumed, resumed_task, resumed_schedule, PROBE - 0.2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.state_dict(), control.state_dict(), rtol=0, atol=0
    )
    assert_optimizer_state(resumed_task, clean_task.state_dict())
    assert resumed_schedule.state_dict() == clean_schedule.state_dict()
