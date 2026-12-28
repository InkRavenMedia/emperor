"""Temporal objectives follow committed answers, row identity and invocation order."""

from collections.abc import Generator
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentLayer,
    RecurrentLayerConfig,
)
from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    LossConfig,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
    SupervisionBatch,
    SupervisionContext,
    SupervisionLossOptions,
    SupervisionPlan,
    SupervisionSite,
    TargetOptions,
)
from tests.unit.test_supervision_schedule import halting_fixture
from tests.unit.test_transformer import linear_stack


@pytest.fixture(autouse=True)
def restore_rng() -> Generator[None]:
    state = torch.random.get_rng_state()
    try:
        yield
    finally:
        torch.random.set_rng_state(state)


def _standard(steps: int) -> RecurrentLayerConfig:
    return RecurrentLayerConfig(
        input_dim=2,
        output_dim=2,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        block_config=linear_stack(2, 2),
        max_steps=steps,
        initial_iterations=steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
    )


class _Encoder(nn.Module):
    def __init__(
        self, config: RecurrentLayerConfig, block: nn.Module | None = None
    ) -> None:
        super().__init__()
        self.encoder = RecurrentLayer(config)
        if block is not None:
            self.encoder.set_submodule("step.block_model", block)
        else:
            with torch.no_grad():
                weight, bias = self.encoder.step.block_model.parameters()
                weight.copy_(torch.eye(2))
                bias.fill_(1)

    def forward(self, inputs: Tensor) -> LayerState:
        return self.encoder(LayerState(hidden=inputs))


def _batch(inputs: Tensor) -> SupervisionBatch:
    return SupervisionBatch(
        support=inputs.new_ones(inputs.shape[:2]),
        valid=torch.ones_like(inputs[..., 0], dtype=torch.bool),
    )


def _projection(scale: float = 1.0) -> nn.Linear:
    linear = nn.Linear(2, 2)
    with torch.no_grad():
        linear.weight.copy_(scale * torch.eye(2))
        linear.bias.fill_(1)
    return linear


class _ConditionalBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.early = _projection()
        self.late = _projection()

    def forward(self, state: LayerState) -> LayerState:
        features = self.early(state.hidden)
        if features[0, 0, 0] >= 2:
            features = self.late(features)
        return replace(state, hidden=features)


class _TiedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = _projection(2.0)

    def forward(self, state: LayerState) -> LayerState:
        return replace(state, hidden=self.shared(self.shared(state.hidden)))


def _direct_prediction() -> FuturePredictionSupervisionConfig:
    return FuturePredictionSupervisionConfig(
        weight=1.0,
        loss=SupervisionLossOptions.MSE,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
        diagnostics_flag=True,
    )


def _event_count(plan: SupervisionPlan) -> int:
    (count,) = (v for k, v in plan.diagnostics.items() if k.endswith(".events"))
    return int(count.item())


@pytest.mark.parametrize("paired", [True, False])
def test_conditional_projection_keeps_the_answer_number_when_step_one_skips_it(
    paired: bool,
) -> None:
    model = _Encoder(_standard(3), _ConditionalBlock())
    prefix = "encoder.step.block_model."
    # Early produces 1, 2, 4. Late is absent, then produces 3 and 5.
    if paired:
        term = replace(
            _direct_prediction(), path=prefix + "early", target_path=prefix + "late"
        )
    else:
        term = replace(
            _direct_prediction(),
            path=prefix + "late",
            frequency=FrequencyOptions.SELECTED,
            steps=(2,),
        )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.LINEAR: [term]}
    )
    assert plan is not None
    inputs = torch.zeros(1, 2, 2, requires_grad=True)
    loss = plan(model, inputs, batch=_batch(inputs)).loss()
    # Compare 2→3 and 4→5 for the pair, or 3→5 across committed answers.
    distance = 1.0 if paired else 2.0
    torch.testing.assert_close(loss, torch.tensor(distance**2))
    assert _event_count(plan) == (2 if paired else 1)
    (gradient,) = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(
        gradient, torch.full_like(inputs, -2 * distance / inputs.numel())
    )


def test_tied_projection_matches_each_invocation_to_its_next_answer() -> None:
    model = _Encoder(_standard(2), _TiedBlock())
    term = replace(
        _direct_prediction(),
        path="encoder.step.block_model.shared",
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.LINEAR: [term]}
    )
    assert plan is not None
    inputs = torch.zeros(1, 2, 2, requires_grad=True)
    loss = plan(model, inputs, batch=_batch(inputs)).loss()
    # h ↦ 2h+1 twice per answer. Pair 1→7 and 3→15 with stopped targets.
    torch.testing.assert_close(loss, torch.tensor((6.0**2 + 12.0**2) / 2))
    assert _event_count(plan) == 2
    (gradient,) = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(
        gradient, torch.full_like(inputs, -(6 * 2 + 12 * 4) / inputs.numel())
    )


def test_interval_and_weighted_horizons_after_short_warmup() -> None:
    model = _Encoder(replace(_standard(6), initial_iterations=1, iteration_increment=5))
    term = replace(
        _direct_prediction(),
        target=TargetOptions.WEIGHTED_FUTURE,
        prediction_horizons=(1, 2, 4),
        future_weights=(0.0, 1.0, 3.0),
        frequency=FrequencyOptions.INTERVAL,
        interval=2,
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.RECURRENT: [term]}
    )
    assert plan is not None
    first = torch.zeros(1, 2, 2, requires_grad=True)
    warmup = plan(model, first, batch=_batch(first)).loss()
    torch.testing.assert_close(warmup, torch.tensor(0.0))
    assert _event_count(plan) == 0
    assert next(iter(plan.coverage.values())) == 0
    (inactive,) = torch.autograd.grad(warmup, first)
    assert not inactive.count_nonzero()

    inputs = torch.zeros_like(first, requires_grad=True)
    loss = plan(model, inputs, batch=_batch(inputs)).loss()
    # Answer 2 predicts (4 + 3*6)/4. Answer 4 has only horizon 2 left.
    # At answer 5 the remaining horizon carries no weight.
    torch.testing.assert_close(loss, torch.tensor((3.5**2 + 2.0**2) / 2))
    assert _event_count(plan) == 2 and next(iter(plan.coverage.values())) == 1
    (gradient,) = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(
        gradient, torch.full_like(inputs, -(3.5 + 2.0) / inputs.numel())
    )


@pytest.mark.parametrize("scale", [1.0, 1.0e-14, 1.0e38])
def test_weighted_mean_is_invariant_to_a_common_event_scale(scale: float) -> None:
    model = _Encoder(_standard(3))
    term = replace(
        _direct_prediction(),
        target=TargetOptions.FINAL,
        reduction=ReductionOptions.WEIGHTED_MEAN,
        event_weights=(2 * scale, scale),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.RECURRENT: [term]}
    )
    assert plan is not None
    inputs = torch.zeros(1, 2, 2, requires_grad=True)
    loss = plan(model, inputs, batch=_batch(inputs)).loss()
    # Distances 2 and 1 retain their 2:1 ratio at every common scale.
    torch.testing.assert_close(loss, torch.tensor((2 * 4.0 + 1.0) / 3))
    (gradient,) = torch.autograd.grad(loss, inputs)
    slope = -2 * (2 * 2.0 + 1.0) / 3
    torch.testing.assert_close(
        gradient, torch.full_like(inputs, slope / inputs.numel())
    )


def _interrupt(module: nn.Module, inputs: tuple[object, ...]) -> None:
    raise RuntimeError("interrupted during the shared update")


@pytest.mark.parametrize("interrupt", [False, True])
def test_smooth_truncated_handoff_preserves_an_enclosing_observation_context(
    interrupt: bool,
) -> None:
    model = _Encoder(
        replace(
            _standard(3),
            initial_iterations=2,
            smooth_iteration_growth_flag=True,
            forward_calls_before_iteration_increment=4,
            gradient_transition_count=2,
        )
    )
    model.encoder.recurrent_iteration_schedule.record_successful_forward(4)
    control = deepcopy(model)
    inputs = torch.ones(2, 3, 2, requires_grad=True)
    context = SupervisionContext(torch.arange(2))
    with SupervisionContext.bind(context):
        if interrupt:
            block = model.encoder.step.block_model
            with (
                block.register_forward_pre_hook(_interrupt),
                pytest.raises(RuntimeError, match="shared update"),
            ):
                model(inputs)
            assert context.recurrence.answers == ()
        observed = model(inputs).hidden
        assert SupervisionContext.current() is context and not context.events
    expected = control(inputs).hidden
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(
        torch.autograd.grad(observed.sum(), tuple(model.parameters())),
        torch.autograd.grad(expected.sum(), tuple(control.parameters())),
    )
    assert SupervisionContext.current() is None


class _RoutedUpdate(nn.Module):
    """A user-defined recurrent site with row routing and no built-in schedule."""

    supervision_site = "RECURRENT"

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + 1


class _RoutedEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.update = _RoutedUpdate()

    def forward(self, inputs: Tensor) -> Tensor:
        context = SupervisionContext.current()
        scores = inputs[:, 0, 0]
        routes = (
            torch.arange(inputs.size(0)),
            (scores > 10).nonzero().flatten(),
            (scores >= 0).nonzero().flatten().flip(0),
        )
        for rows in routes:
            selection = context.select_rows(rows, visit=0) if context else nullcontext()
            with selection:
                updates = self.update(inputs.index_select(0, rows))
            inputs = inputs.index_copy(0, rows, updates)
        return inputs


@pytest.mark.parametrize("weighted", [False, True])
def test_empty_route_and_reordered_future_rows_keep_identity_and_mass(
    weighted: bool,
) -> None:
    model = _RoutedEncoder()
    term = replace(
        _direct_prediction(),
        target=TargetOptions.WEIGHTED_FUTURE if weighted else TargetOptions.FUTURE,
        prediction_horizons=(1, 2),
        future_weights=(0.9, 0.1) if weighted else None,
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.RECURRENT: [term]}
    )
    assert plan is not None
    inputs = torch.tensor(
        [[[1.0, 1.0]], [[4.0, 4.0]], [[-1.0, -1.0]]], requires_grad=True
    )
    result = plan(model, inputs, batch=_batch(inputs))
    torch.testing.assert_close(result.output, model(inputs))
    loss = result.loss()
    # No row visits the second update. At the third only rows 1 and 0 return.
    # Both remaining comparisons have unit error and all future mass.
    torch.testing.assert_close(loss, torch.tensor(2.0 / 3))
    assert _event_count(plan) == 1
    torch.testing.assert_close(
        next(iter(plan.coverage.values())), torch.tensor(2.0 / 3)
    )
    (gradient,) = torch.autograd.grad(loss, inputs)
    expected = torch.full_like(inputs, -1.0 / 3)
    expected[2].zero_()
    torch.testing.assert_close(gradient, expected)


def _readout(
    model: nn.Module, term: ClassificationConsistencySupervisionConfig
) -> tuple[SupervisionPlan, nn.Linear]:
    classifier = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        classifier=classifier,
        num_classes=2,
        settings={SupervisionSite.RECURRENT: [term]},
    )
    assert plan is not None
    return plan, classifier


def test_final_classification_targets_respect_per_example_halting() -> None:
    model = halting_fixture()
    term = ClassificationConsistencySupervisionConfig(
        weight=1.0,
        frequency=FrequencyOptions.LAST,
        target=TargetOptions.FINAL,
        diagnostics_flag=True,
    )
    plan, head = _readout(model, term)
    inputs = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]], requires_grad=True)
    loss = plan(model, inputs, batch=_batch(inputs), classifier=head).loss()
    # Row 0 halts on update 2, row 1 on update 3. Their respective final
    # comparisons are 1→2 and 2→3. Halted rows never receive frozen copies.
    source = torch.tensor([[2.0, 0.0], [1.0, 0.0]])
    teacher = torch.tensor([[3.0, 0.0], [2.0, 0.0]]).softmax(-1)
    expected = F.kl_div(source.log_softmax(-1), teacher, reduction="batchmean")
    torch.testing.assert_close(loss, expected)
    assert _event_count(plan) == 2
    (gradient,) = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(
        gradient[:, 0, 0], (source.softmax(-1) - teacher)[:, 0] / 2
    )


@pytest.mark.parametrize("final_weight", [1.0, 0.0])
def test_last_readout_keeps_the_last_positive_weight_before_early_halting(
    final_weight: float,
) -> None:
    model = halting_fixture()
    term = ClassificationConsistencySupervisionConfig(
        weight=1.0,
        target=TargetOptions.LABELS,
        frequency=FrequencyOptions.LAST,
        reduction=ReductionOptions.WEIGHTED_MEAN,
        event_weights=(1.0, 0.0, final_weight),
        diagnostics_flag=True,
    )
    plan, head = _readout(model, term)
    inputs = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]], requires_grad=True)
    labels = torch.tensor([0, 1])
    batch = replace(_batch(inputs), labels=labels)
    loss = plan(model, inputs, batch=batch, classifier=head).loss()
    # Row 0 halts on zero-weight update 2, leaving update 1. Row 1 reaches
    # update 3 and falls back to update 1 only when 3 has zero weight.
    scores = torch.tensor([[2.0, 0.0], [2.0 if final_weight else 0.0, 0.0]])
    torch.testing.assert_close(loss, F.cross_entropy(scores, labels))
    assert _event_count(plan) == (2 if final_weight else 1)
    assert next(iter(plan.coverage.values())) == 1
    (gradient,) = torch.autograd.grad(loss, inputs)
    expected = (scores.softmax(-1)[:, 0] - (labels == 0).float()) / 2
    torch.testing.assert_close(gradient[:, 0, 0], expected)


def test_mixed_temperatures_ignore_unlabeled_rows_and_zero_loss_terms() -> None:
    model = _Encoder(_standard(3))
    term = ClassificationConsistencySupervisionConfig(
        weight=1.0,
        target=TargetOptions.WEIGHTED_FUTURE,
        prediction_horizons=(1, 2),
        future_weights=(1.0, 3.0),
        frequency=FrequencyOptions.SELECTED,
        steps=(1,),
        loss=LossConfig(
            terms=(
                LossConfig(
                    option=SupervisionLossOptions.KL_DIVERGENCE,
                    temperature=0.5,
                    weight=0.3,
                ),
                LossConfig(option=SupervisionLossOptions.JS_DIVERGENCE, weight=0.0),
                LossConfig(
                    option=SupervisionLossOptions.KL_DIVERGENCE,
                    temperature=2.0,
                    weight=0.7,
                ),
            )
        ),
    )
    plan, head = _readout(model, term)
    inputs = torch.zeros(2, 2, 2, requires_grad=True)
    batch = replace(_batch(inputs), labels=torch.tensor([0, -1]))
    loss = plan(model, inputs, batch=batch, classifier=head).loss()
    expected = torch.zeros(())
    slope = torch.zeros_like(inputs)
    for weight, temperature in ((0.3, 0.5), (0.7, 2.0)):
        live = torch.tensor([1.0, 0.0]) / temperature
        future = torch.tensor([[2.0, 0.0], [3.0, 0.0]]) / temperature
        teacher = torch.tensor([0.25, 0.75]) @ future.softmax(-1)
        divergence = F.kl_div(live.log_softmax(-1), teacher, reduction="sum")
        expected += weight * temperature**2 * divergence / 2
        slope[0, 0, 0] += weight * temperature * (live.softmax(-1)[0] - teacher[0]) / 2
    torch.testing.assert_close(loss, expected)
    (gradient,) = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(gradient, slope)
    assert next(iter(plan.coverage.values())) == 0.5


def test_a_handed_off_branch_records_only_its_own_later_unavailable_answers() -> None:
    context = SupervisionContext(torch.tensor([0]))
    phase = context.recurrence
    with phase.handoff(0.25), phase.advancing(2, None, None):
        phase.continue_target()
        context.record_halt("outer.step")
        context.observe("outer.step", torch.ones(1, 1, 2))
    (target,) = context.events
    assert context.halted_before(target, 3)
    assert not context.halted_before(target, 2)
    assert not context.halted_before(replace(target, branch=1), 3)
    assert not context.halted_before(replace(target, visit=1), 3)
    assert not context.halted_before(replace(target, path="outer.stepper"), 3)
    # Inner handoffs continue with branches 5 and 6 on answer 3 of parent
    # branch 2. Neither inner loop runs once the parent has halted.
    child = replace(target, path="outer.step.inside.step", branch=6, trajectory=(3,))
    assert context.halted_before(child, 1)
    assert not context.halted_before(replace(child, trajectory=(2,)), 1)
    assert not context.halted_before(replace(child, branch=4), 1)
