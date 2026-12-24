import warnings
from contextlib import ExitStack

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.halting import HaltingUsageTrackerManager, SoftHaltingConfig
from emperor.layers import LayerState
from emperor.monitoring import MonitorMethodBindings
from emperor.nn import ForwardSchedule
from unit import test_recurrent_layer as recurrent
from unit import test_recurrent_layer_act_windows as windows
from unit.test_halting_stopping import act


def _build(*, branched=False, stochastic=False, controller=None):
    options = (
        {"gradient_transition_count": 2}
        if branched
        else {"no_gradient_transition_count": 0}
    )
    config = recurrent.TestRecurrentLayer().recurrent_config(
        dim=1,
        initial_iterations=2,
        max_steps=4,
        forward_calls_before_iteration_increment=4,
        smooth_iteration_growth_flag=True,
        block_config=(
            recurrent.StochasticStateBlockConfig(input_dim=1, output_dim=1)
            if stochastic
            else None
        ),
        halting_config=controller or act(2, 0.999).cfg,
        **options,
    )
    with warnings.catch_warnings():
        if branched:
            warnings.filterwarnings("ignore", message=".*ACT predictor.*")
        model = config.build().eval()
    if controller is None:
        projection = model.pipeline.halting.model.halting_gate_model.layers[0].model
        with torch.no_grad():
            projection.weight_params.fill_(1)
            projection.bias_params.fill_(-5)
    return model


@pytest.mark.parametrize("branched", [False, True])
def test_handoff_publishes_only_the_completed_path(branched):
    model = _build(branched=branched)
    schedule = model.recurrent_iteration_schedule
    gate = model.pipeline.halting.model
    initial_keys = tuple(model.state_dict())
    manager = HaltingUsageTrackerManager()
    tracker = manager.attach(gate)
    assert manager.attach(gate) is tracker
    published = []
    bindings = MonitorMethodBindings(tracker)

    def observe(original, *args, **kwargs):
        original(*args, **kwargs)
        published.append(tracker.last_survival.tolist())

    bindings.observe("record_final", observe)
    blocks = []
    try:
        for progress, cap in [(3, 2), (4, 3), (5, 3), (6, 3), (8, 4), (9, 4), (10, 4)]:
            schedule.forward_call_progress.fill_(progress)
            blocks.clear()
            published.clear()
            with model.step.block_model.register_forward_pre_hook(
                lambda *_: blocks.append(1)
            ):
                model(LayerState(hidden=torch.zeros(1, 1)))
            handoff = progress in (4, 5, 8, 9)
            assert len(blocks) == cap + int(branched and handoff)
            updates = 2 if branched else cap
            assert published == [[1.0] * (updates - 1) + [0.0]]
            assert tracker.last_step_count.item() == updates
            assert tracker.last_halted_fraction.item() == 1
            assert tracker._survival_stage == []
            assert schedule.forward_call_progress.item() == min(10, progress + 1)
    finally:
        bindings.restore()
        manager.detach(gate)
    assert tuple(model.state_dict()) == initial_keys


@pytest.mark.parametrize("variant", [windows.TRM, windows.HRM])
@pytest.mark.parametrize("branched", [False, True])
def test_cycle_handoff_reports_only_tracked_answers(variant, branched):
    config = windows._config(
        variant,
        2,
        initial_iterations=2,
        gradient_transition_count=4 if branched else None,
        no_gradient_transition_count=None if branched else 0,
        smooth_iteration_growth_flag=True,
        forward_calls_before_iteration_increment=4,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = config.build()
    assert len(caught) == int(branched)
    if branched:
        assert "reachable_updates=2" in str(caught[0].message)
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    tracker = HaltingUsageTrackerManager().attach(model.pipeline.halting.model)
    blocks = (
        [model.block_model]
        if variant is windows.TRM
        else [model.high_model, model.low_model]
    )
    calls = []
    with ExitStack() as stack:
        for block in blocks:
            stack.enter_context(
                block.register_forward_pre_hook(lambda *_: calls.append(1))
            )
        windows._probe(model, 0 if branched else 1)
    # Three cycles of three transitions. The separate source shares its
    # first three transitions with the target and executes three more.
    assert len(calls) == (12 if branched else 9)
    assert tracker.last_survival.tolist() == ([1, 0] if branched else [1, 1, 0])
    assert tracker.last_step_count.item() == len(tracker.last_survival)


@pytest.mark.parametrize(
    ("inputs", "padding", "survival", "gate_rows"),
    [
        ([20.0, 0.0, 20.0], [False, False, True], [1, 0.5, 0.5, 0], [2, 1]),
        ([20.0, 0.0, 20.0], [False, True, False], [1, 0], [2]),
        ([0.0, 0.0, 0.0], [True, True, True], [0], []),
    ],
)
def test_nested_growth_preserves_masked_history_and_source_only_exits(
    inputs, padding, survival, gate_rows
):
    model = _build()
    model.recurrent_iteration_schedule.forward_call_progress.fill_(8)
    gate = model.pipeline.halting.model
    tracker = HaltingUsageTrackerManager().attach(gate)
    rows = []
    blocks = []
    with (
        gate.halting_gate_model.register_forward_pre_hook(
            lambda _, args: rows.append(args[0].hidden.size(0))
        ),
        model.step.block_model.register_forward_pre_hook(lambda *_: blocks.append(1)),
    ):
        model(
            AttentionLayerState(
                hidden=torch.tensor(inputs).view(1, -1, 1),
                key_padding_mask=torch.tensor([padding]),
            )
        )
    assert rows == gate_rows
    assert len(blocks) == tracker.last_step_count.item() == len(survival)
    assert tracker.last_survival.tolist() == survival
    assert tracker.last_halted_fraction.item() == int(not all(padding))


@pytest.mark.parametrize("branched", [False, True])
@pytest.mark.parametrize("fail_at", [2, 3, "schedule", "publish"])
def test_failed_handoff_discards_staging_and_keeps_last_observation(branched, fail_at):
    model = _build(branched=branched, stochastic=True)
    gate = model.pipeline.halting.model
    tracker = HaltingUsageTrackerManager().attach(gate)
    model(LayerState(hidden=torch.zeros(2, 1)))
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    before = {key: value.clone() for key, value in model.named_buffers()}
    rng = torch.get_rng_state()
    calls = 0

    def fail(*_):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise RuntimeError("interrupted handoff")

    def interrupt_commit(*_):
        raise RuntimeError("interrupted handoff")

    bindings = MonitorMethodBindings(
        model.recurrent_iteration_schedule if fail_at == "schedule" else tracker
    )
    if fail_at == "publish":
        bindings.observe("record_final", interrupt_commit)
    if fail_at == "schedule":
        bindings.observe("record_successful_forward", interrupt_commit)
    try:
        # A caller may handle the exception within its current schedule group.
        with ForwardSchedule.grouped_calls() as group, group():
            with (
                model.step.block_model.register_forward_hook(fail),
                pytest.raises(RuntimeError, match="interrupted handoff"),
            ):
                model(LayerState(hidden=torch.zeros(2, 1, requires_grad=True)))
            assert (
                model.recurrent_iteration_schedule.snapshot().forward_call_progress == 4
            )
    finally:
        bindings.restore()
    assert tracker._survival_stage == []
    torch.testing.assert_close(dict(model.named_buffers()), before)
    assert torch.equal(torch.get_rng_state(), rng)
    model(LayerState(hidden=torch.zeros(2, 1)))
    assert tracker.last_survival.tolist() == ([1, 0] if branched else [1, 1, 0])


@pytest.mark.parametrize("branched", [False, True])
def test_tracking_preserves_stochastic_execution_and_checkpoint_keys(branched):
    model = _build(branched=branched, stochastic=True)
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    other = _build(branched=branched, stochastic=True)
    other.load_state_dict(model.state_dict(), strict=True)
    manager = HaltingUsageTrackerManager()
    tracker = manager.attach(other.pipeline.halting.model)
    rng = torch.get_rng_state()
    results = []
    for owner in (model, other):
        torch.set_rng_state(rng)
        x = torch.zeros(2, 1, requires_grad=True)
        result = owner(LayerState(hidden=x, loss=torch.tensor(5.0)))
        assert result.loss.item() == 5
        result.hidden.sum().backward()
        results.append(
            (
                result.hidden,
                x.grad,
                [p.grad for p in owner.parameters()],
                torch.get_rng_state(),
            )
        )
    torch.testing.assert_close(*results, atol=0, rtol=0)
    assert tracker._survival_stage == []
    assert all(t.grad_fn is None for t in tracker.buffers())
    restored = manager.attach(model.pipeline.halting.model)
    model.load_state_dict(other.state_dict(), strict=True)
    torch.testing.assert_close(restored.last_survival, tracker.last_survival)


@pytest.mark.parametrize("soft", [False, True])
def test_nested_growth_retains_other_controllers_history(soft):
    config = recurrent.TestRecurrentLayer().halting_config(
        dim=1, gate_threshold=100, min_steps=2
    )
    if soft:
        config = SoftHaltingConfig(
            input_dim=1,
            threshold=0.99,
            min_steps=2,
            ponder_cost_weight=1.0,
            dropout_probability=0.0,
            hidden_state_mode=config.hidden_state_mode,
            halting_gate_config=config.halting_gate_config,
        )
    model = _build(controller=config)
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    tracker = HaltingUsageTrackerManager().attach(model.pipeline.halting.model)
    model(LayerState(hidden=torch.zeros(1, 1)))
    assert tracker.last_step_count.item() == tracker.last_survival.numel() == 3
