"""Verify that EMA updates are all-or-nothing across encoders, heads and decays."""

import pytest
import torch
from torch import nn

from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    GradientOptions,
    SupervisionBatch,
    SupervisionLossOptions,
    SupervisionPlan,
    SupervisionSite,
    TeacherConfig,
    TeacherOptions,
)


def classification_plan():
    encoder = nn.Linear(2, 2)
    classifier = nn.Linear(2, 3)
    terms = [
        ClassificationConsistencySupervisionConfig(
            teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=decay)
        )
        for decay in (0.25, 0.75)
    ]
    plan = SupervisionPlan.for_model(
        encoder,
        hidden_dim=2,
        classifier=classifier,
        num_classes=3,
        settings={SupervisionSite.OUTPUT: terms},
    )
    with torch.no_grad():
        for live in (encoder, classifier):
            for value in live.parameters():
                value.add_(2)
    return plan, encoder, classifier


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("absent", "classifier"),
        ("names", "names"),
        ("shape", "shape"),
        ("dtype", "dtype"),
        ("device", "device"),
        ("sparse", "dense"),
        ("second_decay", "shape"),
        ("live_nan", "finite"),
        ("teacher_inf", "finite"),
    ],
)
def test_invalid_last_head_preserves_every_encoder_and_classifier_weight(fault, reason):
    plan, encoder, classifier = classification_plan()
    if fault == "absent":
        classifier = None
    elif fault == "names":
        classifier = nn.Linear(2, 3, bias=False)
    elif fault == "shape":
        # Broadcastable but the stored head has two input columns.
        classifier = nn.Linear(1, 3)
    elif fault == "dtype":
        classifier.double()
    elif fault == "device":
        classifier.to("meta")
    elif fault == "sparse":
        classifier.weight = nn.Parameter(classifier.weight.to_sparse())
    elif fault == "second_decay":
        plan.class_averages[1].weight_1 = torch.ones(4)
    elif fault == "live_nan":
        with torch.no_grad():
            classifier.bias[-1] = torch.nan
    elif fault == "teacher_inf":
        plan.class_averages[1].weight_1[-1] = torch.inf
    initial = [value.clone() for value in plan.buffers()]
    random_state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=reason):
        plan.update_teacher(encoder, classifier)
    for before, current in zip(initial, plan.buffers(), strict=True):
        assert torch.equal(before, current)
    assert torch.equal(random_state, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_finite_opposite_extremes_remain_finite(dtype):
    plan, encoder, classifier = classification_plan()
    plan.to(dtype)
    encoder.to(dtype)
    classifier.to(dtype)
    maximum = torch.finfo(dtype).max
    smallest = torch.nextafter(
        torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)
    )
    plan.class_averages[1].weight_1[0] = smallest
    plan.class_averages[1].weight_1[-1] = maximum
    with torch.no_grad():
        classifier.bias[0] = smallest
        classifier.bias[-1] = -maximum
    plan.update_teacher(encoder, classifier)
    assert plan.class_averages[1].weight_1[0] == smallest
    assert plan.class_averages[1].weight_1[-1] == maximum / 2


def test_both_teachers_commit_each_decay_once_and_preserve_registered_buffers():
    plan, encoder, classifier = classification_plan()
    original = list(plan.buffers())
    snapshots = [value.clone() for value in original]
    plan.update_teacher(encoder, classifier)
    shifts = [1.5, 1.5, 0.5, 0.5] * 2
    for saved, owned, current, increment in zip(
        snapshots, original, plan.buffers(), shifts, strict=True
    ):
        assert current is owned
        torch.testing.assert_close(current, saved + increment)
        assert current.grad_fn is None and not current.requires_grad
    assert not list(plan.parameters())


def test_last_teacher_uses_its_own_validator_before_any_commit():
    plan, encoder, classifier = classification_plan()
    initial = [value.clone() for value in plan.buffers()]
    last = plan.class_averages[-1]

    class RejectFinite(last.VALIDATOR):
        @staticmethod
        def validate_finite(magnitudes: list[float], role: str) -> None:
            raise ValueError(f"{role} veto")

    last.VALIDATOR = RejectFinite
    with pytest.raises(ValueError, match="classifier veto"):
        plan.update_teacher(encoder, classifier)
    for before, current in zip(initial, plan.buffers(), strict=True):
        assert torch.equal(before, current)


def test_queued_losses_keep_their_own_targets_across_ema_updates():
    encoder = nn.Linear(1, 1, bias=False)
    encoder.register_parameter("empty", nn.Parameter(torch.empty(0)))
    with torch.no_grad():
        encoder.weight.fill_(1)
    term = EmbeddingReconstructionSupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.5),
        weight=1.0,
        loss=SupervisionLossOptions.MSE,
    )
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=1, settings={SupervisionSite.OUTPUT: [term]}
    )
    with torch.no_grad():
        encoder.weight.fill_(3)
    batch = SupervisionBatch(
        valid=torch.ones(1, 1, dtype=torch.bool), support=torch.ones(1, 1)
    )
    masked = torch.tensor([[[2.0]]])
    clean = torch.tensor([[[4.0]]], requires_grad=True)
    first = plan(encoder, masked, clean, batch=batch).loss()
    plan.update_teacher(encoder)
    second = plan(encoder, masked, clean, batch=batch).loss()
    plan.update_teacher(encoder)

    # The student yields 6. Targets 4 and 8 give opposite weight derivatives.
    for loss, derivative in ((first, 8.0), (second, -8.0)):
        torch.testing.assert_close(loss, torch.tensor(4.0))
        weight_grad, clean_grad = torch.autograd.grad(
            loss, (encoder.weight, clean), allow_unused=True
        )
        torch.testing.assert_close(weight_grad, torch.tensor([[derivative]]))
        assert clean_grad is None


@pytest.mark.parametrize(
    "teacher",
    [
        TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.5),
        TeacherConfig(gradient=GradientOptions.STUDENT),
        TeacherConfig(gradient=GradientOptions.BOTH),
    ],
)
def test_teacher_pass_cannot_renormalize_the_persistent_embedding(teacher):
    # Embedding(max_norm) modifies any selected rows in place, even under no_grad.
    encoder = nn.Embedding(2, 2, max_norm=1.0)
    with torch.no_grad():
        encoder.weight.copy_(torch.tensor([[0.0, 0.0], [3.0, 4.0]]))
    term = EmbeddingReconstructionSupervisionConfig(
        teacher_config=teacher,
        weight=1.0,
        loss=SupervisionLossOptions.MSE,
    )
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=2, settings={SupervisionSite.OUTPUT: [term]}
    )
    batch = SupervisionBatch(
        valid=torch.ones(1, 1, dtype=torch.bool), support=torch.ones(1, 1)
    )
    start = encoder.weight.detach().clone()
    masked, clean = torch.tensor([[0]]), torch.tensor([[1]])
    result = plan(encoder, masked, clean, batch=batch)
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(0.5))
    if plan.encoder_averages:
        assert torch.equal(start, plan.encoder_averages[0].weight_0)
    assert torch.equal(start, encoder.weight)
    loss.backward()
    expected = [0.6, 0.8] if teacher.gradient is GradientOptions.BOTH else [0.0, 0.0]
    torch.testing.assert_close(
        encoder.weight.grad, torch.tensor([[-0.6, -0.8], expected])
    )
    plan.update_teacher(encoder)
    if plan.encoder_averages:
        assert torch.equal(start, plan.encoder_averages[0].weight_0)
