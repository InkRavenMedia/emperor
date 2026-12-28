"""Reproduce the supervised signals and their gradient paths on small examples."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    ClassificationConsistencySupervisionConfig,
    Comparison,
    DifficultyPredictionSupervisionConfig,
    ImprovementPredictionSupervisionConfig,
    LossConfig,
    NeuronCooperationSupervisionConfig,
    RelationalDistillationSupervisionConfig,
    RelationOptions,
    SimilarityPreservingRoutingSupervisionConfig,
    SupervisionContext,
    TargetOptions,
)
from emperor.supervision import SupervisionLossOptions as Loss


def _batch(student, **kwargs):
    return Comparison(
        student=student,
        weights=kwargs.pop("weights", torch.ones(student.shape[:2])),
        valid=kwargs.pop("valid", torch.ones(student.shape[:2], dtype=torch.bool)),
        **kwargs,
    )


def test_classification_filters_before_temperature_kl_and_respects_joint_targets():
    criterion = ClassificationConsistencySupervisionConfig(
        loss=LossConfig(option=Loss.KL_DIVERGENCE, temperature=2)
    ).build()
    student = torch.tensor([[0.0, 0.0], [math.nan, math.nan]], requires_grad=True)
    teacher = torch.tensor(
        [[2 * math.log(3), 0.0], [math.nan, math.nan]], requires_grad=True
    )
    batch = _batch(
        torch.ones(2, 1, 1),
        logits=student,
        target_logits=teacher,
        labels=torch.tensor([1, -1]),
    )
    scores = criterion(batch)
    expected = 3 * math.log(1.5) + math.log(0.5)
    torch.testing.assert_close(scores.values, torch.tensor([expected, 0.0]))
    assert scores.eligible.tolist() == [True, False]
    scores.values.sum().backward()
    torch.testing.assert_close(student.grad, torch.tensor([[-0.5, 0.5], [0.0, 0.0]]))
    assert teacher.grad[0, 0] > 0 and teacher.grad[1].abs().sum() == 0
    teacher.grad = None
    criterion(replace(batch, target_logits=teacher.detach())).values.sum().backward()
    assert teacher.grad is None


def test_labeled_deep_supervision_and_all_ignored_rows():
    criterion = ClassificationConsistencySupervisionConfig(
        target=TargetOptions.LABELS
    ).build()
    logits = torch.tensor([[0.0, math.log(3)], [4.0, 2.0]], requires_grad=True)
    batch = _batch(torch.ones(2, 1, 1), logits=logits, labels=torch.tensor([1, -1]))
    scores = criterion(batch)
    torch.testing.assert_close(scores.values, torch.tensor([math.log(4 / 3), 0.0]))
    skipped = criterion(replace(batch, labels=torch.tensor([-1, -1])))
    assert not skipped.eligible.any() and skipped.values.sum() == 0
    skipped.values.sum().backward()
    assert logits.grad.abs().sum() == 0


def test_distribution_consistency_accepts_a_task_without_labels():
    criterion = ClassificationConsistencySupervisionConfig().build()
    logits = torch.tensor([[0.0, math.log(3)]], requires_grad=True)
    batch = _batch(
        torch.ones(1, 1, 2), logits=logits, target_logits=torch.zeros_like(logits)
    )
    scores = criterion(batch)
    assert scores.eligible.tolist() == [True]
    torch.testing.assert_close(scores.values, torch.tensor([math.log(4 / 3) / 2]))
    scores.values.sum().backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.25]]))


@pytest.mark.parametrize(
    ("relation", "student", "teacher", "expected"),
    [
        (
            RelationOptions.COSINE,
            [[1, 0], [0, 1], [1, 0]],
            [[1, 0], [1, 0], [1, 0]],
            0.5,
        ),
        (
            RelationOptions.DISTANCE,
            [[0, 0], [2, 0], [0, 4]],
            [[0, 0], [1, 0], [0, 1]],
            1 / 9,
        ),
        (
            RelationOptions.ANGLE,
            [[0, 0], [2, 0], [0, 4]],
            [[0, 0], [1, 0], [1, 1]],
            0.5,
        ),
    ],
)
def test_relations_preserve_distinct_partners_and_exclude_non_tokens(
    relation, student, teacher, expected
):
    objective = RelationalDistillationSupervisionConfig(
        relation=relation, loss=Loss.MSE
    ).build()
    padding = [math.nan, math.nan]
    prediction = torch.tensor([[padding, *student, padding]], requires_grad=True)
    target = torch.tensor([[padding, *teacher, padding]], requires_grad=True)
    batch = _batch(
        prediction,
        target=target,
        weights=torch.tensor([[1.0, 1.0, 0.0, 0.0, 1.0]]),
        valid=torch.tensor([[False, True, True, True, False]]),
    )
    scores = objective(batch)
    torch.testing.assert_close(scores.values, torch.tensor([expected]))
    assert scores.eligible.tolist() == [True]
    scores.values.sum().backward()
    assert prediction.grad.isfinite().all() and prediction.grad.abs().sum() > 0
    assert prediction.grad[0, [0, 4]].abs().sum() == 0
    assert target.grad.isfinite().all()


@pytest.mark.parametrize("relation", list(RelationOptions))
def test_relation_samples_are_bounded_and_do_not_advance_the_primary_rng(relation):
    objective = RelationalDistillationSupervisionConfig(
        relation=relation, max_pairs=5
    ).build()
    vectors = torch.randn(2, 1024, 3, requires_grad=True)
    batch = _batch(vectors, target=torch.randn_like(vectors))
    state = torch.get_rng_state()
    scores = objective(batch)
    assert scores.eligible.all()
    torch.testing.assert_close(scores.values, objective(batch).values)
    assert torch.equal(state, torch.get_rng_state())
    scores.values.sum().backward()
    participating = (vectors.grad.abs().sum(-1) != 0).sum(-1)
    assert ((participating > 0) & (participating <= 15)).all()


@pytest.mark.parametrize("relation", list(RelationOptions))
def test_relation_empty_rows_insufficient_support_and_zero_norms(relation):
    objective = RelationalDistillationSupervisionConfig(relation=relation).build()
    vectors = torch.zeros(3, 3, 3, requires_grad=True)
    batch = _batch(
        vectors,
        target=torch.zeros_like(vectors),
        valid=torch.tensor([[True, True, True], [False] * 3, [True, False, False]]),
    )
    scores = objective(batch)
    assert scores.values.isfinite().all() and not scores.eligible[1:].any()
    scores.values.sum().backward()
    assert vectors.grad.isfinite().all()
    for shape in [(2, 0, 3), (0, 2, 3)]:
        empty = torch.empty(shape, requires_grad=True)
        skipped = objective(_batch(empty, target=empty.detach()))
        assert skipped.values.shape == shape[:1] and not skipped.eligible.any()
        skipped.values.sum().backward()
        assert empty.grad is not None


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        (Loss.MSE, 14 / 3),
        (Loss.MARGIN_RANKING, 3.0),
        (Loss.BINARY_CROSS_ENTROPY, (math.log1p(math.e) + math.log1p(math.exp(3))) / 2),
    ],
)
def test_difficulty_regression_and_rankings_use_only_masked_detached_task_errors(
    option, expected
):
    objective = DifficultyPredictionSupervisionConfig(input_dim=1, loss=option).build()
    with torch.no_grad():
        objective.predictor.weight.fill_(1)
        if objective.predictor.bias is not None:
            objective.predictor.bias.zero_()
    tokens = torch.tensor([[[1.0], [2.0], [4.0], [math.nan]]], requires_grad=True)
    errors = torch.tensor([[3.0, 1.0, 1.0, math.nan]], requires_grad=True)
    batch = _batch(tokens, errors=errors, weights=torch.tensor([[1.0, 1.0, 1.0, 0.0]]))
    values = objective(batch).values
    torch.testing.assert_close(values, torch.tensor([expected]))
    values.sum().backward()
    assert errors.grad is None and objective.predictor.weight.grad.abs().sum() > 0
    assert tokens.grad.isfinite().all() and tokens.grad[0, 0, 0] != 0
    assert tokens.grad[0, -1, 0] == 0
    if option is not Loss.MSE:
        ties = objective(replace(batch, errors=torch.ones_like(errors)))
        assert ties.values.sum() == 0 and not ties.eligible.any()


def test_difficulty_handles_uneven_support_and_fractional_visibility():
    objective = DifficultyPredictionSupervisionConfig(input_dim=1, loss=Loss.L1).build()
    with torch.no_grad():
        objective.predictor.weight.zero_()
        objective.predictor.bias.zero_()
    batch = _batch(
        torch.ones(2, 3, 1),
        weights=torch.tensor([[0.25, 0.75, 0.5], [0.0, 0.0, 0.0]]),
        valid=torch.tensor([[True, True, False], [True, True, True]]),
        errors=torch.tensor([[1.0, 3.0, 1000.0], [0.0, 0.0, 0.0]]),
    )
    scores = objective(batch)
    torch.testing.assert_close(scores.values, torch.tensor([2.5, 0.0]))
    assert scores.eligible.tolist() == [True, False]


def test_improvement_retains_negative_gains_and_excludes_both_classifier_graphs():
    objective = ImprovementPredictionSupervisionConfig(
        input_dim=1, loss=Loss.MSE
    ).build()
    with torch.no_grad():
        objective.predictor.weight.fill_(1.0)
        objective.predictor.bias.zero_()
    features = torch.tensor([[[0.25]], [[0.5]], [[math.nan]]], requires_grad=True)
    current = torch.tensor(
        [[0.0, math.log(3)], [math.log(3), 0.0], [0, 0]], requires_grad=True
    )
    later = current.detach().flip(-1).requires_grad_()
    batch = _batch(
        features, logits=current, target_logits=later, labels=torch.tensor([0, 0, -1])
    )
    scores = objective(batch)
    errors = torch.tensor([0.25 - math.log(3), 0.5 + math.log(3), 0.0])
    torch.testing.assert_close(scores.values, errors.square())
    assert scores.eligible.tolist() == [True, True, False]
    scores.values.sum().backward()
    torch.testing.assert_close(features.grad[:, 0, 0], 2 * errors)
    assert current.grad is None and later.grad is None
    assert objective.predictor.weight.grad.abs().sum() > 0


def test_discovery_updates_generator_only_from_the_disjoint_query_loss():
    objective = AuxiliaryTaskDiscoverySupervisionConfig(
        input_dim=2, num_classes=2, meta_step=2
    ).build()
    with torch.no_grad():
        objective.generator.weight.zero_()
        objective.generator.bias.zero_()
    features = torch.tensor(
        [[[1.0, 0.0]], [[math.nan, math.nan]], [[1.0, 1.0]]], requires_grad=True
    )
    logits = torch.tensor(
        [[math.log(3), 0.0], [math.nan, math.nan], [0.0, 0.0]], requires_grad=True
    )
    batch = _batch(features, logits=logits, labels=torch.tensor([1, -1, 0]))
    before = {name: value.clone() for name, value in objective.state_dict().items()}
    optimizer = torch.optim.Adam([*objective.parameters(), logits])
    scores = objective(batch)
    # Virtual support step gives residual logits (-1/2, +1/2) for the query.
    expected = torch.tensor([0.5 * math.log(16 / 3), 0.0, math.log1p(math.e)])
    torch.testing.assert_close(scores.values, expected)
    assert scores.eligible.tolist() == [True, False, True]
    scores.values[0].backward(retain_graph=True)
    assert objective.generator.weight.grad.abs().sum() == 0
    torch.testing.assert_close(logits.grad[0], torch.tensor([0.25, -0.25]))
    assert logits.grad[1:].abs().sum() == 0
    scores.values[2].backward()
    derivative = math.e / (1 + math.e)
    torch.testing.assert_close(
        objective.generator.weight.grad,
        torch.tensor([[-derivative, 0.0], [derivative, 0.0]]),
    )
    assert features.grad is None and logits.grad[1:].abs().sum() == 0
    torch.testing.assert_close(objective.state_dict(), before)
    assert not optimizer.state
    unlabeled = objective(replace(batch, labels=torch.tensor([1, -1, -1])))
    assert unlabeled.values.sum() == 0 and not unlabeled.eligible.any()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (DifficultyPredictionSupervisionConfig(), "input_dim"),
        (ImprovementPredictionSupervisionConfig(), "input_dim"),
        (AuxiliaryTaskDiscoverySupervisionConfig(input_dim=1), "classes"),
    ],
)
def test_head_shapes_checked_before_allocation(config, message):
    state = torch.get_rng_state()
    with pytest.raises(ValueError, match=message):
        config.build()
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (ClassificationConsistencySupervisionConfig(), "logits"),
        (RelationalDistillationSupervisionConfig(), "target"),
        (DifficultyPredictionSupervisionConfig(input_dim=2), "errors"),
        (ImprovementPredictionSupervisionConfig(input_dim=2), "labels"),
        (AuxiliaryTaskDiscoverySupervisionConfig(input_dim=2, num_classes=2), "labels"),
    ],
)
def test_objectives_report_missing_runtime_inputs(config, message):
    objective = config.build()
    assert isinstance(objective, nn.Module)
    with pytest.raises(ValueError, match=message):
        objective(_batch(torch.ones(2, 3, 2)))


def test_distance_sampling_budget_cannot_be_spent_on_two_reversed_copies():
    criterion = RelationalDistillationSupervisionConfig(
        relation=RelationOptions.DISTANCE, max_pairs=2
    ).build()
    student = torch.tensor([[[0.0], [1.0], [3.0]]], requires_grad=True)
    target = torch.tensor([[[0.0], [2.0], [3.0]]])
    scores = criterion(_batch(student, target=target))
    assert scores.values.item() > 0
    scores.values.sum().backward()
    assert student.grad.abs().sum() > 0


def test_live_router_scores_match_stopped_input_similarity_on_aligned_pairs():
    objective = SimilarityPreservingRoutingSupervisionConfig().build()
    logits = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [math.nan, math.nan]]], requires_grad=True
    )
    inputs = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [1.0, 0.0, 1.0]]],
        requires_grad=True,
    )
    batch = _batch(
        logits,
        target=inputs,
        valid=torch.tensor([[True, True, False]]),
        weights=torch.tensor([[0.5, 0.0, 1.0]]),
    )
    scores = objective(batch)
    torch.testing.assert_close(scores.values, torch.ones(1))
    scores.values.sum().backward()
    assert inputs.grad is None
    torch.testing.assert_close(
        logits.grad, torch.tensor([[[0.0, -2.0], [-2.0, 0.0], [0.0, 0.0]]])
    )
    none = objective(replace(batch, weights=torch.zeros(1, 3)))
    assert not none.eligible.any() and none.values.sum() == 0


def test_router_gradients_reach_projection_and_stay_within_examples():
    objective = SimilarityPreservingRoutingSupervisionConfig(max_pairs=3).build()
    router = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        router.weight.copy_(torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    inputs = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
    )
    scores = objective(_batch(router(inputs), target=inputs))
    torch.testing.assert_close(scores.values, torch.tensor([0.5, 0.0]))
    scores.values.sum().backward()
    assert router.weight.grad.abs().sum() > 0


class _MessageTokens:
    def __init__(self, tensor):
        self.hidden = tensor

    def pad_to(self, width):
        assert self.hidden.size(1) == width
        return self


def _branch(rows, slots, messages):
    return SimpleNamespace(
        rows=torch.tensor(rows),
        slots=torch.tensor(slots),
        tokens=_MessageTokens(messages),
    )


@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_leave_one_out_mixture_utility_respects_slots_escapes_weights_and_stops(scale):
    objective = NeuronCooperationSupervisionConfig().build()
    # Row 0 has messages in slots 0 and 1, plus a zero-valued escape in slot 2.
    # Row 1 has one message and row 2 has zero support.
    logits = torch.tensor([[0.0, math.log(3), 0.0]] * 3, requires_grad=True)
    gates = logits.softmax(-1) * scale
    messages = torch.tensor([[[1.0], [12.0]], [[5.0], [-4.0]]], requires_grad=True)
    branches = [
        _branch([2, 0], [1, 0], messages[[1, 0]]),
        _branch([0, 1, 2], [1, 1, 0], messages[[1, 0, 0]]),
    ]
    full = torch.tensor(
        [[[3.2], [0.0]], [[0.6], [7.2]], [[3.2], [0.0]]], requires_grad=True
    )
    teacher = torch.tensor([[[scale], [math.nan]]] * 3, requires_grad=True)
    support = torch.tensor([[0.5, 0.0], [1.0, 0.0], [0.0, 0.0]])
    frame = SupervisionContext(rows=torch.arange(3), collect_cooperation=True)
    frame.mixture(full * scale, gates, branches)
    observed = []
    hook = objective.register_forward_pre_hook(
        lambda module, args: observed.append(args[0])
    )
    scores = objective.contributions(frame.mixtures[0], teacher, support)
    hook.remove()
    assert len(observed) == 1
    # Without the first message the survivor is 3.75. Without the second it is 0.5.
    expected = torch.tensor([(3.75 - 1) ** 2 - 2.2**2, 0.5**2 - 2.2**2]) * scale**2
    torch.testing.assert_close(observed[0].target[0, :2], expected)
    assert not observed[0].target.requires_grad and not observed[0].valid[0, 2]
    assert scores.eligible.tolist() == [True, False, False]
    torch.testing.assert_close(scores.values, torch.tensor([math.log(4), 0.0, 0.0]))
    scores.values.sum().backward()
    assert teacher.grad is None and messages.grad is None and full.grad is None
    torch.testing.assert_close(logits.grad[0], torch.tensor([-0.75, 0.75, 0.0]))
    assert logits.grad[1:].abs().sum() == 0


def test_cooperation_skips_ties_nonpositive_utility_single_and_unavailable_routes():
    objective = NeuronCooperationSupervisionConfig().build()
    gates = torch.tensor(
        [[0.8, 0.2], [0.4, 0.6], [1.0, 0.0], [0.0, 0.0]], requires_grad=True
    )
    utilities = torch.tensor([[2.0, 2.0], [-1.0, -2.0], [1.0, 2.0], [0.0, 1.0]])
    scores = objective(_batch(gates, target=utilities))
    assert not scores.eligible.any() and scores.values.sum() == 0
    scores.values.sum().backward()
    assert gates.grad.abs().sum() == 0
    one = objective(_batch(gates[:, :1], target=utilities[:, :1]))
    assert not one.eligible.any() and one.values.sum() == 0


@pytest.mark.parametrize(
    ("config", "inputs", "message"),
    [
        (
            ClassificationConsistencySupervisionConfig(),
            {"student": torch.ones(1, 3, 2)},
            "student rows",
        ),
        (
            ClassificationConsistencySupervisionConfig(),
            {"labels": torch.tensor([0, 2])},
            "class range",
        ),
        (
            ImprovementPredictionSupervisionConfig(input_dim=2),
            {"student": torch.empty(2, 0, 2)},
            "class token",
        ),
        (
            AuxiliaryTaskDiscoverySupervisionConfig(input_dim=2, num_classes=3),
            {},
            "3 classes",
        ),
    ],
)
def test_invalid_readout_identities_and_widths(config, inputs, message):
    task = _batch(
        torch.ones(2, 3, 2),
        labels=torch.tensor([0, 1]),
        logits=torch.ones(2, 2),
        target_logits=torch.ones(2, 2),
    )
    with pytest.raises(ValueError, match=message):
        config.build()(replace(task, **inputs))


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"valid": torch.ones(1, 3)}, "boolean"),
        ({"valid": torch.ones(1, 3, dtype=torch.bool, device="meta")}, "device"),
        ({"weights": -torch.ones(1, 3)}, "nonnegative"),
        ({"student": torch.ones(1, 3, 4)}, "width"),
        ({"errors": torch.ones(1, 3, dtype=torch.long)}, "floating task errors"),
        ({"errors": torch.tensor([[0.0, 1.0, math.inf]])}, "finite task errors"),
    ],
)
def test_invalid_difficulty_signals_are_rejected_before_projection(inputs, message):
    objective = DifficultyPredictionSupervisionConfig(input_dim=2).build()
    example = _batch(torch.ones(1, 3, 2), errors=torch.ones(1, 3))
    with pytest.raises(ValueError, match=message):
        objective(replace(example, **inputs))


@pytest.mark.parametrize(
    ("scores", "inputs", "message"),
    [
        (torch.ones(1, 2, 2), torch.ones(1, 3, 1), "align"),
        (torch.ones(1, 2, 1), torch.ones(1, 2, 2), "destinations"),
        (torch.ones(1, 2, 2), torch.ones(1, 2, 2, dtype=torch.long), "floating point"),
    ],
)
def test_router_rejects_invalid_input_layout_and_destination_count(
    scores, inputs, message
):
    objective = SimilarityPreservingRoutingSupervisionConfig().build()
    with pytest.raises((TypeError, ValueError), match=message):
        objective(_batch(scores, target=inputs))


@pytest.mark.parametrize(
    ("gates", "utilities", "message"),
    [
        (torch.tensor([[0.5, -0.5]]), torch.ones(1, 2), "nonnegative"),
        (torch.ones(1, 2), torch.ones(1, 1), "one utility"),
        (torch.ones(1, 2), torch.tensor([[0.0, math.nan]]), "finite"),
    ],
)
def test_cooperation_rejects_incompatible_targets(gates, utilities, message):
    objective = NeuronCooperationSupervisionConfig().build()
    with pytest.raises(ValueError, match=message):
        objective(_batch(gates, target=utilities))


def test_cooperation_handles_empty_mixtures_and_rejects_ambiguous_routes():
    objective = NeuronCooperationSupervisionConfig().build()
    frame = SupervisionContext(rows=torch.arange(1), collect_cooperation=True)
    hidden = torch.zeros(1, 1, 2)
    gates = torch.tensor([[0.2, 0.8]], requires_grad=True)
    support = torch.ones(1, 1)
    frame.mixture(hidden, gates, [])
    empty = frame.mixtures[0]
    scores = objective.contributions(empty, hidden, support)
    assert not scores.eligible.any() and scores.values.sum() == 0
    with pytest.raises(ValueError, match="align"):
        objective.contributions(empty, hidden[:, :0], support)
    with pytest.raises(ValueError, match="nonnegative"):
        objective.contributions(empty, hidden, -support)
    for branch, message in (
        (_branch([0], [1], hidden[..., :1]), "hidden vectors"),
        (_branch([0], [2], hidden), "outside"),
        (_branch([0, 0], [1, 1], hidden.expand(2, 1, 2)), "Duplicate"),
    ):
        frame.mixture(hidden, gates, [branch])
        with pytest.raises(ValueError, match=message):
            objective.contributions(frame.mixtures[-1], hidden, support)
