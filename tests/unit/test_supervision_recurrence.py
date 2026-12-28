"""Exercise supervision against real recurrent schedules, answer phases and halting."""

from dataclasses import replace

import pytest
import torch

from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    FrequencyOptions,
    MaskingConfig,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    SupervisionContext,
    SupervisionPlan,
    TeacherConfig,
    TeacherOptions,
)
from emperor.supervision import (
    FuturePredictionSupervisionConfig as Future,
)
from emperor.supervision import (
    ReductionOptions as Reduction,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from emperor.supervision import (
    SupervisionSite as Site,
)
from emperor.supervision import (
    TargetOptions as Target,
)
from tests.unit.test_hrm_transition_contract import hrm
from tests.unit.test_recurrent_composition_tiny_recursive_model import _config as trm
from tests.unit.test_recurrent_composition_tiny_recursive_model import (
    _RecordingBlockConfig,
)
from tests.unit.test_supervision_engine import Chain, batch, run, standard
from unit.test_transformer import linear_stack


def _handoff(*, truncated):
    cfg = replace(
        standard(3),
        initial_iterations=2,
        smooth_iteration_growth_flag=True,
        forward_calls_before_iteration_increment=4,
        gradient_transition_count=2 if truncated else None,
        no_gradient_transition_count=None if truncated else 0,
    )
    model = Chain(cfg)
    model.encoder.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    with torch.no_grad():
        model.encoder.step.block_model.scale.fill_(2)
    return model


def _branches(result, path="encoder.step"):
    return {
        stream.branch: events
        for stream, events in result.context.events.items()
        if stream.path == path
    }


@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize("reduction", [Reduction.MEAN, Reduction.LAST, Reduction.SUM])
def test_smooth_handoff_weights_each_depth_without_counting_shared_prefix_twice(
    truncated, reduction
):
    model = _handoff(truncated=truncated)
    x = torch.ones(2, 3, 2, requires_grad=True)
    term = Embedding(weight=1.0, loss=Loss.MSE, reduction=reduction)
    result = run(model, term, x, x.detach() + 1)
    assert model.encoder.recurrent_iteration_schedule.forward_call_progress == 5
    assert len(model.encoder.step.block_model.inputs) == (4 if truncated else 3)
    branches = _branches(result)
    assert set(branches) == {1, 2}
    assert [index for index, event in branches[1].items() if event.tracked] == [1, 2]
    suffix = [2, 3] if truncated else [1, 2, 3]
    assert [index for index, event in branches[2].items() if event.tracked] == suffix
    assert all(
        event.branch_weight == 0.5
        for events in branches.values()
        for event in events.values()
    )
    torch.testing.assert_close(result.output.hidden, torch.full_like(x, 11.0))
    # h_i=2*h_(i-1)+1. Student outputs are 3, 7, 15, teacher outputs 5, 11, 23.
    # A truncated target's first tracked derivative is 3 after detaching h_1.
    source_losses = [4.0, 16.0]
    source_grads = [-4.0, -40.0]
    target_losses = [16.0, 64.0] if truncated else [4.0, 16.0, 64.0]
    target_grads = [-24.0, -208.0] if truncated else [-4.0, -40.0, -272.0]

    def reduced(values):
        if reduction is Reduction.MEAN:
            return sum(values) / len(values)
        if reduction is Reduction.LAST:
            return values[-1]
        return sum(values)

    loss = result.loss()
    torch.testing.assert_close(
        loss, torch.tensor(0.5 * (reduced(source_losses) + reduced(target_losses)))
    )
    loss.backward()
    expected = 0.5 * (reduced(source_grads) + reduced(target_grads))
    torch.testing.assert_close(
        model.encoder.step.block_model.scale.grad, torch.tensor(expected)
    )
    assert SupervisionContext.current() is None


def _answer_model(kind, **updates):
    if kind == "trm":
        return Chain(trm(model_dim=2, **updates))
    block = _RecordingBlockConfig(input_dim=2, output_dim=2, increment=1.0)
    return Chain(
        hrm(high_block_config=block, low_block_config=block, high_cycles=2, **updates)
    )


@pytest.mark.parametrize("kind", ["trm", "hrm"])
def test_only_completed_answers_are_recorded_including_nested_layers(kind):
    model = _answer_model(kind, no_gradient_transition_count=0)
    step = model.encoder.step
    high = step.block_model if kind == "trm" else step.high_model
    high.supervision_site = "BLOCK"
    if kind == "hrm":
        step.low_model.supervision_site = "BLOCK"
    x = torch.ones(2, 4, 2, requires_grad=True)
    term = Embedding(weight=1.0, loss=Loss.MSE)
    result = run(model, term, x, x.detach() + 1, site=Site.BLOCK)
    observed = {
        s.path: len(items) for s, items in result.context.events.items() if s.path
    }
    assert observed == {
        "encoder.step." + ("block_model" if kind == "trm" else "high_model"): 2
    }
    torch.testing.assert_close(result.loss(), torch.tensor(52.0))
    assert len(high.inputs) == (6 if kind == "trm" else 2)
    result.loss().backward()
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["trm", "hrm"])
def test_only_last_answer_in_default_gradient_window(kind):
    model = _answer_model(kind)
    x = torch.ones(2, 3, 2, requires_grad=True)
    result = run(model, Embedding(weight=1.0, loss=Loss.MSE), x, x.detach() + 1)
    assert [e.tracked for e in _branches(result)[0].values()] == [False, True]
    torch.testing.assert_close(result.loss(), torch.tensor(100.0))
    result.loss().backward()
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", ["trm", "hrm"])
def test_local_mask_on_shared_answer_keeps_initial_buffers_and_schedule(kind):
    model = _answer_model(
        kind,
        gradient_transition_count=1,
        smooth_iteration_growth_flag=True,
        initial_iterations=1,
        forward_calls_before_iteration_increment=4,
    )
    model.encoder.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    x = torch.ones(2, 5, 2, requires_grad=True)
    term = Embedding(
        weight=1.0,
        loss=Loss.MSE,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.4),
    )
    result = run(model, term, x)
    assert model.encoder.recurrent_iteration_schedule.forward_call_progress == 5
    assert set(_branches(result)) == {1, 2}
    assert result.loss() > 0
    assert not result.context.events


@pytest.mark.parametrize("site", [Site.RECURRENT, Site.BLOCK])
def test_halted_positions_and_rows_do_not_dilute_active_positions(site):
    act = AdaptiveComputationTimeConfig(
        input_dim=2,
        halting_gate_config=linear_stack(2, 1),
        threshold=0.99,
        min_steps=1,
        ponder_cost_weight=0.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    model = Chain(standard(3, halting_config=act))
    model.encoder.step.block_model.supervision_site = "BLOCK"
    model.encoder.step.pipeline.halting.model.score = lambda hidden: hidden[:, 0] * 8
    with torch.no_grad():
        model.encoder.step.block_model.scale.fill_(2.0)
    x = torch.tensor(
        [[[2.0, 2.0], [-20.0, -20.0]], [[2.0, 2.0], [2.0, 2.0]]], requires_grad=True
    )
    result = run(
        model, Embedding(weight=1.0, loss=Loss.MSE), x, x.detach() + 1, site=site
    )
    events = _branches(
        result, "encoder.step" if site == Site.RECURRENT else "encoder.step.block_model"
    )[0]
    assert len(events) == 3
    for event in [events[2], events[3]]:
        assert torch.equal(event.active, torch.tensor([[False, True], [False, False]]))
    # Example 0 contributes (4+16+64)/3 and example 1 only contributes 4.
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(16.0))
    loss.backward()
    torch.testing.assert_close(x.grad[1], torch.full((2, 2), -1.0))
    torch.testing.assert_close(x.grad[0, 0], torch.full((2,), -1.0 / 3))


def test_early_halt_stops_every_selected_step():
    act = AdaptiveComputationTimeConfig(
        input_dim=2,
        halting_gate_config=linear_stack(2, 1),
        threshold=0.99,
        min_steps=1,
        ponder_cost_weight=0.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    model = Chain(standard(3, halting_config=act))
    model.encoder.step.pipeline.halting.model.score = lambda hidden: hidden.new_full(
        (hidden.shape[0],), 10.0
    )
    x = torch.ones(1, 3, 2, requires_grad=True)
    result = run(
        model,
        Embedding(weight=1.0, loss=Loss.MSE, frequency=FrequencyOptions.LAST),
        x,
        x.detach() + 2,
    )
    assert len(_branches(result)[0]) == 1
    torch.testing.assert_close(result.loss(), torch.tensor(4.0))


def test_local_mask_cannot_recover_accumulated_hidden_from_halting_state():
    act = AdaptiveComputationTimeConfig(
        input_dim=2,
        halting_gate_config=linear_stack(2, 1),
        threshold=0.99,
        min_steps=1,
        ponder_cost_weight=0.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.ACCUMULATED,
    )
    model = Chain(standard(2, halting_config=act))
    model.encoder.step.pipeline.halting.model.score = lambda hidden: hidden.new_zeros(
        (hidden.shape[0],)
    )
    x = torch.full((1, 3, 2), 3.0, requires_grad=True)
    term = Embedding(
        weight=1.0,
        loss=Loss.MSE,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0),
    )
    result = run(model, term, x)
    # Live updates are 0.5*4 and 0.5*4+0.5*3. Reset the hidden histories of
    # masked positions before local replay, giving 0.5*1 then 1*1.
    torch.testing.assert_close(result.output.hidden, torch.full_like(x, 3.5))
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(4.25))
    loss.backward()
    assert torch.count_nonzero(x.grad) == 0


@pytest.mark.parametrize("site", [Site.RECURRENT, Site.BLOCK])
@pytest.mark.parametrize(
    "term",
    [
        Future(
            prediction_horizons=(4,), frequency=FrequencyOptions.SELECTED, steps=(5,)
        ),
        Future(prediction_horizons=(1, 5)),
        Future(
            target=Target.WEIGHTED_FUTURE,
            prediction_horizons=(1, 5),
            future_weights=(0.0, 1.0),
        ),
        Future(frequency=FrequencyOptions.INTERVAL, interval=5),
        Embedding(reduction=Reduction.WEIGHTED_MEAN, event_weights=(1.0, 2.0, 3.0)),
        Embedding(
            reduction=Reduction.WEIGHTED_MEAN,
            event_weights=(1.0, 2.0, 0.0, 0.0, 0.0),
            frequency=FrequencyOptions.SELECTED,
            steps=(3, 5),
        ),
    ],
)
def test_unreachable_sources_rejected_before_head_initialization(site, term):
    model = Chain(standard())
    model.encoder.step.block_model.supervision_site = "BLOCK"
    initial = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="gradient|horizon|event_weights"):
        SupervisionPlan.for_model(model, hidden_dim=2, settings={site: [term]})
    assert torch.equal(torch.random.get_rng_state(), initial)


def test_skipped_warmup_depth_cannot_supply_a_gradient():
    cfg = replace(
        standard(5),
        initial_iterations=2,
        iteration_increment=3,
        gradient_transition_count=1,
    )
    model = Chain(cfg)
    term = Embedding(frequency=FrequencyOptions.SELECTED, steps=(3,))
    with pytest.raises(ValueError, match="gradient"):
        SupervisionPlan.for_model(
            model, hidden_dim=2, settings={Site.RECURRENT: [term]}
        )


def test_only_available_warmup_sources_contribute_without_widening_the_window():
    cfg = replace(
        standard(5),
        initial_iterations=2,
        iteration_increment=3,
        gradient_transition_count=2,
    )
    model = Chain(cfg)
    term = Future(
        weight=1.0,
        loss=Loss.MSE,
        diagnostics_flag=True,
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [term]}
    )
    x = torch.ones(2, 3, 2, requires_grad=True)
    first = plan(model, x, batch=batch(x))
    torch.testing.assert_close(first.loss(), torch.tensor(1.0))
    assert next(v for k, v in plan.diagnostics.items() if k.endswith(".coverage")) == 1
    second = plan(model, x, batch=batch(x))
    assert second.loss() == 0
    assert next(v for k, v in plan.diagnostics.items() if k.endswith(".coverage")) == 0
    assert model.encoder.step.block_model.grad_modes == [
        True,
        True,
        False,
        False,
        False,
        True,
        True,
    ]


def test_explicit_pair_is_available_at_one_tracked_answer():
    model = Chain(standard(3, gradient_transition_count=1))
    layers = [
        _RecordingBlockConfig(input_dim=2, output_dim=2, increment=1.0).build()
        for _ in range(2)
    ]
    for layer in layers:
        layer.supervision_site = "BLOCK"
    model.encoder.step.block_model = torch.nn.Sequential(*layers)
    cfg = Future(
        weight=1.0,
        loss=Loss.MSE,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
        path="encoder.step.block_model.0",
        target_path="encoder.step.block_model.1",
    )
    x = torch.ones(2, 3, 2, requires_grad=True)
    result = run(model, cfg, x, site=Site.BLOCK)
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert layers[0].scale.grad != 0 and layers[1].scale.grad is None


def test_named_low_state_is_excluded_before_model_use():
    model = _answer_model("hrm", no_gradient_transition_count=0)
    model.encoder.step.low_model.supervision_site = "BLOCK"
    with pytest.raises(ValueError, match="low"):
        SupervisionPlan.for_model(
            model,
            hidden_dim=2,
            settings={Site.BLOCK: [Embedding(path="encoder.step.low_model")]},
        )


def test_later_low_state_is_excluded_as_an_explicit_target():
    model = _answer_model("hrm", no_gradient_transition_count=0)
    model.encoder.step.low_model.supervision_site = "BLOCK"
    model.encoder.step.high_model.supervision_site = "BLOCK"
    with pytest.raises(ValueError, match="low"):
        SupervisionPlan.for_model(
            model,
            hidden_dim=2,
            settings={
                Site.BLOCK: [
                    Future(
                        path="encoder.step.high_model",
                        target_path="encoder.step.low_model",
                    )
                ]
            },
        )


@pytest.mark.parametrize("source_recurrent", [True, False])
def test_cross_block_pair_requires_matching_step_coordinates(source_recurrent):
    single = _RecordingBlockConfig(input_dim=2, output_dim=2, increment=1.0).build()
    repeated = standard(3).build()
    single.supervision_site = "BLOCK"
    repeated.step.block_model.supervision_site = "BLOCK"
    if source_recurrent:
        model = torch.nn.Sequential(repeated, single)
        source, target = "0.step.block_model", "1"
    else:
        model = torch.nn.Sequential(single, repeated)
        source, target = "0", "1.step.block_model"
    with pytest.raises(ValueError, match="same recurrent"):
        SupervisionPlan.for_model(
            model,
            hidden_dim=2,
            settings={Site.BLOCK: [Future(path=source, target_path=target)]},
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_failed_handoff_releases_observers_and_retry_commits_once(truncated):
    model = _handoff(truncated=truncated)
    term = Future(
        weight=1.0,
        loss=Loss.MSE,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [term]}
    )
    x = torch.ones(2, 3, 2, requires_grad=True)
    observed = []

    def fail_when_advancing_target(module, args):
        context = SupervisionContext.current()
        if context is not None and [
            branch.index for branch in context.recurrence.branches
        ] == [2]:
            observed.append(context.recurrence)
            raise RuntimeError("interrupted handoff")

    block = model.encoder.step.block_model
    with (
        block.register_forward_pre_hook(fail_when_advancing_target),
        pytest.raises(RuntimeError, match="interrupted handoff"),
    ):
        plan(model, x, batch=batch(x))
    assert SupervisionContext.current() is None
    assert len(observed) == 1
    frame = observed[0]
    assert frame.before is None and frame.after is None and frame.active is None
    assert [(b.index, b.weight, b.tracked) for b in frame.branches] == [(0, 1.0, True)]
    assert model.encoder.recurrent_iteration_schedule.forward_call_progress == 4
    result = plan(model, x, batch=batch(x))
    assert model.encoder.recurrent_iteration_schedule.forward_call_progress == 5
    # h = [3, 7, 15]. The shorter branch only pairs 3 with 7. A truncated
    # longer branch pairs 7 with 15 while the full branch contributes both.
    expected = 0.5 * (16 + (64 if truncated else 40))
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    assert block.scale.grad.abs() > 0


@pytest.mark.parametrize("truncated", [False, True])
def test_settling_handoff_never_contributes_zero_weight_source(truncated):
    model = _handoff(truncated=truncated)
    model.encoder.recurrent_iteration_schedule.forward_call_progress.fill_(5)
    x = torch.ones(2, 3, 2, requires_grad=True)
    term = Embedding(weight=1.0, loss=Loss.MSE)
    result = run(model, term, x, x.detach() + 1)
    assert set(_branches(result)) == {2}
    expected = 40 if truncated else 28
    torch.testing.assert_close(result.loss(), torch.tensor(float(expected)))
    result.loss().backward()
    derivative = (-24 - 208) / 2 if truncated else (-4 - 40 - 272) / 3
    torch.testing.assert_close(
        model.encoder.step.block_model.scale.grad, torch.tensor(derivative)
    )


def test_ema_uses_live_handoff_depth_but_keeps_its_own_stopped_weights():
    model = _handoff(truncated=True)
    schedule = model.encoder.recurrent_iteration_schedule
    scale = model.encoder.step.block_model.scale
    with torch.no_grad():
        scale.fill_(1)
        schedule.forward_call_progress.zero_()
    config = Embedding(
        weight=1.0,
        loss=Loss.MSE,
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.75),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [config]}
    )
    with torch.no_grad():
        scale.fill_(2)
        schedule.forward_call_progress.fill_(4)
    student = torch.ones(2, 3, 2, requires_grad=True)
    clean = torch.full_like(student, 2, requires_grad=True)
    result = plan(model, student, clean, batch=batch(student))
    assert schedule.forward_call_progress == 5
    # Student [3, 7, 15], teacher [3, 4, 5]. Source trains updates 1 and 2,
    # target trains updates 2 and 3 with update 1 detached.
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor((0 + 9 + 9 + 100) / 4))
    loss.backward()
    torch.testing.assert_close(scale.grad, torch.tensor((0 + 30 + 18 + 260) / 4))
    torch.testing.assert_close(
        student.grad, torch.full_like(student, 6 / student.numel())
    )
    assert clean.grad is None


def test_empty_supervision_preserves_legacy_recurrent_checkpoint_identity():
    config = standard(3)
    checkpoint = Chain(config).state_dict()
    key = "emperor_recurrent_v1"
    before = checkpoint._metadata["encoder"][key]
    for absent in (None, (), []):
        model = Chain(replace(config, supervision_configs=absent))
        assert SupervisionPlan.for_model(model, hidden_dim=2) is None
        model.load_state_dict(checkpoint, strict=True)
        assert model.state_dict()._metadata["encoder"][key] == before
    enabled = Chain(replace(config, supervision_configs=(Embedding(),)))
    assert enabled.state_dict()._metadata["encoder"][key] != before
