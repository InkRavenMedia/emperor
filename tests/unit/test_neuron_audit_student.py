"""Cross-site isolation and rollback through the public student lifecycle."""

from copy import deepcopy
from io import BytesIO

import pytest
import torch

from unit.test_neuron_evolution_regressions import LEFT, PROBE, choose_site, grid_config


def prepared_pair():
    model = grid_config().build()
    choose_site(model, LEFT)
    with torch.no_grad():
        model(PROBE)
        model(PROBE)
    assert model.prepare_student(*LEFT) is not None
    return model


@pytest.mark.training
@pytest.mark.parametrize("transfer", ["original", "deepcopy", "pickle"])
def test_student_cannot_update_an_unvisited_neighbor_via_storage(transfer):
    model = prepared_pair()
    if transfer == "deepcopy":
        model = deepcopy(model)
    if transfer == "pickle":
        stream = BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        model = torch.load(stream, weights_only=False)
    left, right = model.cluster.values()
    weight = right.nucleus.model.weight
    left.student.model.weight_params = torch.nn.Parameter(weight.detach().T)
    optimizer = torch.optim.AdamW(left.student.parameters(), lr=0.1)
    before = weight.detach().clone()
    with pytest.raises(ValueError, match="share"):
        left.train_student(PROBE, optimizer)
    torch.testing.assert_close(weight, before, atol=0, rtol=0)
    assert left.imitation_steps.item() == 0 and not optimizer.state
    with pytest.raises(ValueError, match="share"):
        left.imitation_loss(PROBE)


@pytest.mark.training
@pytest.mark.parametrize("warm", [False, True])
def test_failed_after_student_step_restores_moments_buffers_rng_and_next_update(warm):
    model = prepared_pair()
    site, _ = model.cluster.values()
    site.student.register_buffer("ticks", torch.tensor(0))
    optimizer = torch.optim.AdamW(site.student.parameters(), lr=0.01)
    if warm:
        site.train_student(PROBE, optimizer)
    control = deepcopy(model)
    peer, _ = control.cluster.values()
    reference = torch.optim.AdamW(peer.student.parameters(), lr=0.01)
    reference.load_state_dict(deepcopy(optimizer.state_dict()))
    before = deepcopy(model.state_dict())
    moments = deepcopy(optimizer.state_dict())
    rng = torch.get_rng_state()

    def fail_after_step(*args):
        site.student.ticks.add_(1)
        torch.rand(3)
        raise RuntimeError("interrupted student optimizer")

    with optimizer.register_step_post_hook(fail_after_step):
        with pytest.raises(RuntimeError, match="interrupted student"):
            site.train_student(PROBE, optimizer)
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), moments, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.grad is None for p in site.student.parameters())
    site.train_student(PROBE, optimizer)
    peer.train_student(PROBE, reference)
    torch.testing.assert_close(control.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), reference.state_dict())


def test_empty_evaluation_has_no_mean_and_cannot_qualify_a_student():
    model = prepared_pair()
    site, _ = model.cluster.values()
    with pytest.raises(ValueError, match="nonempty"):
        site.evaluate_student(PROBE[:0])


def test_manual_attachment_cannot_create_inference_parameters():
    model = grid_config().build()
    site, _ = model.cluster.values()
    standalone = site.cfg.build()
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference"):
        standalone.attach_student(site.nucleus.cfg)
    assert standalone.student is None


def test_direct_replacement_rejects_an_inference_only_processor_before_probing():
    site = grid_config().build().cluster["neuron_1_1_1"].cfg.build()
    with torch.inference_mode():
        proposal = site.nucleus.cfg.build()
    original = site.nucleus
    with pytest.raises(ValueError, match="inference"):
        site.replace_nucleus(proposal, probe=PROBE)
    assert site.nucleus is original


@pytest.mark.training
@pytest.mark.parametrize("bad_update", ["weight", "moment", "default_adamw"])
def test_nonfinite_post_step_state_cannot_earn_credit(bad_update):
    torch.manual_seed(55)
    model = prepared_pair().half()
    left, _ = model.cluster.values()
    with torch.no_grad():
        for p in left.student.parameters():
            p.fill_(4)
    inputs = PROBE.half()
    if bad_update == "default_adamw":
        model = prepared_pair().half()
        left, _ = model.cluster.values()
        optimizer = torch.optim.AdamW(left.student.parameters())
        inputs = torch.zeros_like(inputs)
    elif bad_update == "weight":
        optimizer = torch.optim.SGD(left.student.parameters(), lr=40000.0)
    else:
        optimizer = torch.optim.AdamW(left.student.parameters(), lr=0.01)

        def overflow(opt, *args):
            next(iter(opt.state.values()))["exp_avg_sq"].fill_(torch.inf)

        optimizer.register_step_post_hook(overflow)
    before = deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="finite"):
        left.train_student(inputs, optimizer)
    torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    assert not optimizer.state
    assert all(p.grad is None for p in left.student.parameters())


@pytest.mark.training
@pytest.mark.parametrize("operation", ["promote", "discard", "redirect"])
def test_persistent_registration_failure_keeps_candidate_and_optimizer(operation):
    from unit.test_neuron_evolution_regressions import task_state

    model = prepared_pair()
    site, _ = model.cluster.values()
    student, active = site.student, site.nucleus
    task, schedule = task_state(model)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.005)
    site.train_student(PROBE, optimizer)
    objects = (model, task, schedule, optimizer)
    before = [deepcopy(obj.state_dict()) for obj in objects]
    rng = torch.get_rng_state()

    def reject(module, name, child):
        if module is site and name == (
            "student" if operation == "discard" else "nucleus"
        ):
            if operation == "redirect":
                return active
            raise RuntimeError("persistent registration failure")

    with torch.nn.modules.module.register_module_module_registration_hook(reject):
        with pytest.raises(RuntimeError, match="registration"):
            if operation != "discard":
                model.promote_student(
                    *LEFT,
                    probe=PROBE,
                    optimizers=(task,),
                    schedulers=(schedule,),
                    student_optimizer=optimizer,
                )
            else:
                model.discard_student(*LEFT, student_optimizer=optimizer)
    assert site.student is student and site.nucleus is active
    assert torch.equal(torch.get_rng_state(), rng)
    from unit.test_neuron_audit_recovery import assert_optimizer_state

    torch.testing.assert_close(model.state_dict(), before[0], rtol=0, atol=0)
    assert_optimizer_state(task, before[1])
    assert schedule.state_dict() == before[2]
    assert_optimizer_state(optimizer, before[3])
    grid_config().build().load_state_dict(model.state_dict(), strict=True)
    model.promote_student(
        *LEFT,
        probe=PROBE,
        optimizers=(task,),
        schedulers=(schedule,),
        student_optimizer=optimizer,
    )
    assert site.nucleus is student
