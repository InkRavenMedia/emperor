"""Independent expectations for per-example event reductions and sparse readouts."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from emperor.supervision import (
    ClassificationConsistencySupervisionConfig as Classification,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    FrequencyOptions as Frequency,
)
from emperor.supervision import (
    FuturePredictionSupervisionConfig as Future,
)
from emperor.supervision import (
    ImprovementPredictionSupervisionConfig as Improvement,
)
from emperor.supervision import (
    LossConfig,
    PredictorConfig,
    PredictorOptions,
    RelationalDistillationSupervisionConfig,
    RelationOptions,
    SupervisionPlan,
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
from tests.unit.test_supervision_engine import Chain, batch, standard


def classifier_fixture(*terms, steps=5):
    model = Chain(standard(steps))
    classifier = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        classifier.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        settings={Site.RECURRENT: terms},
        classifier=classifier,
        num_classes=2,
    )
    x = torch.zeros(2, 4, 2, requires_grad=True)
    inputs = replace(batch(x), labels=torch.tensor([0, 1]))
    return model, classifier, plan, x, inputs


def test_each_class_representation_is_read_once_including_task_logits():
    cfg = Classification(target=Target.NEXT, weight=0.3)
    model, classifier, plan, x, inputs = classifier_fixture(
        cfg, replace(cfg, weight=0.5), Improvement()
    )
    calls = []
    with classifier.register_forward_hook(
        lambda _, args, out: calls.append(
            (args[0][0, 0].item(), torch.is_grad_enabled())
        )
    ):
        result = plan(model, x, batch=inputs, classifier=classifier)
        logits = classifier(result.output.hidden[:, 0])
        loss = result.loss(logits=logits)
        assert result.loss(logits=logits) is loss
    assert sorted(calls) == [(float(i), True) for i in range(1, 6)]
    loss.backward()
    assert torch.isfinite(classifier.weight.grad).all()
    assert plan.objectives[2].predictor.weight.grad.abs().sum() > 0


def test_classification_last_reads_only_last_source_and_stopped_final_target():
    cfg = Classification(target=Target.FINAL, frequency=Frequency.LAST, weight=1.0)
    model, classifier, plan, x, inputs = classifier_fixture(cfg)
    calls = []
    with classifier.register_forward_hook(
        lambda _, args, out: calls.append(
            (args[0][0, 0].item(), torch.is_grad_enabled())
        )
    ):
        result = plan(model, x, batch=inputs, classifier=classifier)
        loss = result.loss()
    assert sorted(calls) == [(4.0, True), (5.0, False)]
    target = torch.tensor([5.0, 0.0]).softmax(0)
    expected = F.kl_div(
        torch.tensor([4.0, 0.0]).log_softmax(0), target, reduction="sum"
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(
        x.grad[:, 0, 0],
        (torch.tensor([4.0, 0.0]).softmax(0)[0] - target[0]).expand(2) / 2,
    )


@pytest.mark.parametrize("target", [Target.LAST_K_AVERAGE, Target.WEIGHTED_FUTURE])
def test_future_classification_averages_tempered_probabilities(target):
    weights = (0.5, 0.5) if target is Target.LAST_K_AVERAGE else (0.1, 0.9)
    options = (
        {"last_k": 2}
        if target is Target.LAST_K_AVERAGE
        else {"prediction_horizons": (1, 2), "future_weights": weights}
    )
    config = Classification(
        target=target,
        frequency=Frequency.SELECTED,
        steps=(1,),
        weight=1.0,
        loss=LossConfig(option=Loss.KL_DIVERGENCE, temperature=0.5),
        **options,
    )
    model, classifier, plan, x, inputs = classifier_fixture(config, steps=3)
    loss = plan(model, x, batch=inputs, classifier=classifier).loss()
    probabilities = sum(
        torch.tensor([t / 0.5, 0.0]).softmax(0) * w
        for t, w in zip((2, 3), weights, strict=True)
    )
    expected = (
        F.kl_div(
            torch.tensor([2.0, 0.0]).log_softmax(0), probabilities, reduction="sum"
        )
        * 0.25
    )
    torch.testing.assert_close(loss, expected, rtol=1.0e-5, atol=1.0e-7)


@pytest.mark.parametrize(
    ("reduction", "expected"),
    [
        (Reduction.MEAN, 7.5),
        (Reduction.SUM, 30.0),
        (Reduction.LAST, 1.0),
        (Reduction.WEIGHTED_MEAN, (16.0 + 2 * 9.0 + 3 * 4.0 + 4) / 10),
    ],
)
def test_event_reduction_precedes_one_objective_weight(reduction, expected):
    weights = (
        (1.0, 2.0, 3.0, 4.0, 0.0) if reduction is Reduction.WEIGHTED_MEAN else None
    )
    # From step k to final step five, the distance is (5-k)^2.
    cfg = Future(
        weight=0.5,
        loss=Loss.MSE,
        target=Target.FINAL,
        reduction=reduction,
        event_weights=weights,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
    )
    model = Chain(standard())
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [cfg]}
    )
    x = torch.ones(3, 4, 2)
    result = plan(model, x, batch=batch(x))
    torch.testing.assert_close(result.loss(), torch.tensor(expected * 0.5))


def test_random_selection_preserves_primary_rng_and_resume_counter():
    cfg = Embedding(frequency=Frequency.RANDOM, random_probability=0.4)
    model = Chain(standard())
    x = torch.ones(1, 4, 2)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [cfg]}
    )
    initial = torch.random.get_rng_state()
    plan(model, x, x + 1, batch=batch(x)).loss()
    assert torch.equal(torch.random.get_rng_state(), initial)
    assert "0x" not in repr(plan.get_extra_state())
    clone = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [cfg]}
    )
    clone.load_state_dict(plan.state_dict(), strict=True)
    torch.testing.assert_close(
        plan(model, x, x + 1, batch=batch(x)).loss(),
        clone(model, x, x + 1, batch=batch(x)).loss(),
    )


def test_inactive_random_schedule_has_safe_zero_for_learned_head():
    cfg = Future(
        frequency=Frequency.RANDOM, random_probability=1.0e-10, diagnostics_flag=True
    )
    model = Chain(standard())
    x = torch.ones(1, 4, 2, requires_grad=True)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [cfg]}
    )
    loss = plan(model, x, batch=batch(x)).loss()
    assert loss == 0 and loss.requires_grad
    loss.backward()
    assert any(k.endswith(".coverage") and v == 0 for k, v in plan.diagnostics.items())
    for p in plan.parameters():
        assert p.grad is not None and not p.grad.count_nonzero()


def halting_fixture():
    from emperor.halting import (
        AdaptiveComputationTimeConfig,
        HaltingHiddenStateModeOptions,
    )
    from unit.test_transformer import linear_stack

    act = AdaptiveComputationTimeConfig(
        input_dim=2,
        halting_gate_config=linear_stack(2, 1),
        threshold=0.99,
        min_steps=1,
        ponder_cost_weight=0.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    model = Chain(standard(3, halting_config=act))
    model.encoder.step.pipeline.halting.model.score = (
        lambda hidden: (hidden[:, 0] - 2.0) * 9.0
    )
    return model


@pytest.mark.parametrize(
    ("target", "options", "expected"),
    [
        (Target.FINAL, {}, 2.5),
        (Target.LAST_K_AVERAGE, {"last_k": 2}, 1.625),
        (
            Target.WEIGHTED_FUTURE,
            {"prediction_horizons": (1, 2), "future_weights": (0.5, 0.5)},
            1.625,
        ),
    ],
)
def test_each_row_chooses_only_its_available_future_after_halting(
    target, options, expected
):
    model = halting_fixture()
    values = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]], requires_grad=True)
    cfg = Future(
        weight=1.0,
        loss=Loss.MSE,
        frequency=Frequency.SELECTED,
        steps=(1,),
        target=target,
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
        **options,
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: [cfg]}
    )
    loss = plan(model, values, batch=batch(values)).loss()
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    assert values.grad[0].abs().sum() > 0 and values.grad[1].abs().sum() > 0
    assert next(iter(plan.coverage.values())) == 1


def test_last_classification_readout_per_sample_ends_on_its_own_final_update():
    model = halting_fixture()
    values = torch.tensor([[[1.0, 1.0]], [[-1.0, -1.0]]], requires_grad=True)
    cfg = Classification(weight=1.0, frequency=Frequency.LAST, target=Target.LABELS)
    head = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        settings={Site.RECURRENT: [cfg]},
        classifier=head,
        num_classes=2,
    )
    labels = torch.tensor([0, 1])
    calls = []
    with head.register_forward_hook(lambda _, args, out: calls.append(1)):
        result = plan(
            model, values, batch=replace(batch(values), labels=labels), classifier=head
        )
        loss = result.loss()
    assert len(calls) == 2
    torch.testing.assert_close(
        loss, F.cross_entropy(torch.tensor([[3.0, 0.0], [2.0, 0.0]]), labels)
    )
    assert next(iter(plan.coverage.values())) == 1
    loss.backward()
    assert values.grad[0].abs().sum() > 0


@pytest.mark.parametrize("relation", list(RelationOptions))
def test_last_relational_event_skips_single_remaining_token(relation):
    model = halting_fixture()
    values = torch.tensor([[[1.0, 0.0], [1.0, 2.0], [-1.0, 4.0]]], requires_grad=True)
    target = torch.tensor([[[1.0, 3.0], [1.0, 1.0], [-1.0, 0.0]]])
    cfg = RelationalDistillationSupervisionConfig(
        weight=1.0, frequency=Frequency.LAST, relation=relation, loss=Loss.MSE
    )
    # At steps one and two there are three active tokens, at three only one.
    reference = replace(cfg, frequency=Frequency.SELECTED, steps=(2,))
    losses = []
    for term in (cfg, reference):
        plan = SupervisionPlan.for_model(
            model, hidden_dim=2, settings={Site.RECURRENT: [term]}
        )
        value = plan(model, values, target, batch=batch(values)).loss()
        assert next(iter(plan.coverage.values())) == 1
        losses.append(value)
    torch.testing.assert_close(losses[0], losses[1])
    left, right = [torch.autograd.grad(loss, values)[0] for loss in losses]
    torch.testing.assert_close(left, right)
    assert left.abs().sum() > 0
