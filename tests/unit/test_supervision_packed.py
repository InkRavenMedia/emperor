"""Count actual executions, including calls on copies sharing these hooks."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    ClassificationConsistencySupervisionConfig,
    DifficultyPredictionSupervisionConfig,
    GradientOptions,
    ImprovementPredictionSupervisionConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    RelationalDistillationSupervisionConfig,
    SupervisionLossOptions,
    SupervisionPlan,
    TargetOptions,
    TeacherConfig,
    TeacherOptions,
)
from tests.unit.test_supervision_engine import (
    Chain,
    Embedding,
    Future,
    Jacobian,
    Site,
    batch,
    standard,
)


@pytest.mark.parametrize(
    "term,groups",
    [
        (Embedding(), 2),
        (RelationalDistillationSupervisionConfig(), 2),
        (Future(), 1),
        (Future(clean_target_flag=True), 2),
        (ClassificationConsistencySupervisionConfig(), 2),
        (ClassificationConsistencySupervisionConfig(target=TargetOptions.LABELS), 1),
        (
            ClassificationConsistencySupervisionConfig(
                target=TargetOptions.FINAL, clean_target_flag=False
            ),
            1,
        ),
        (ImprovementPredictionSupervisionConfig(), 1),
        (DifficultyPredictionSupervisionConfig(), 1),
        (Jacobian(epsilon=0.1), 4),
        (Embedding(mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)), 1),
        (AuxiliaryTaskDiscoverySupervisionConfig(), 1),
    ],
)
def test_one_encoder_and_one_block_per_real_visit(term, groups):
    model = Chain(standard(3))
    head = nn.Linear(2, 3)
    site = (
        Site.OUTPUT
        if isinstance(term, AuxiliaryTaskDiscoverySupervisionConfig)
        else Site.RECURRENT
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={site: [term]}, classifier=head, num_classes=3
    )
    x = torch.randn(2, 5, 2, requires_grad=True)
    metadata = replace(batch(x), labels=torch.tensor([0, 1]), input_mask=x < 0)
    enc = []
    blocks = []
    with (
        model.register_forward_pre_hook(lambda m, a: enc.append(a[0].shape)),
        model.encoder.step.block_model.register_forward_pre_hook(
            lambda m, a: blocks.append(a[0].hidden.shape)
        ),
    ):
        result = plan(model, x, x.detach() + 1, batch=metadata, classifier=head)
    assert enc == [(groups * 2, 5, 2)]
    width = 4 if plan.bindings[0].local else groups * 2
    assert blocks == [(width, 5, 2)] * 3
    torch.testing.assert_close(result.output.hidden, x + 3)
    loss = result.loss(logits=head(result.output.hidden[:, 0]), errors=torch.ones(2, 5))
    assert loss.isfinite()
    loss.backward()


def test_grouped_input_and_nested_local_masks_only_expand_task_rows():
    class Block(nn.Sequential):
        supervision_site = "BLOCK"

    model = nn.Sequential(Block(nn.Linear(3, 3)), nn.Linear(3, 3))
    local = MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.5)
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=3,
        settings={
            Site.OUTPUT: [
                Embedding(),
                RelationalDistillationSupervisionConfig(),
                Embedding(teacher_config=TeacherConfig(gradient=GradientOptions.BOTH)),
                *(
                    Embedding(mask_config=MaskingConfig(option=mode))
                    for mode in (
                        MaskingOptions.SPAN,
                        MaskingOptions.TOKENS,
                        MaskingOptions.FEATURES,
                    )
                ),
            ],
            Site.BLOCK: [Embedding(mask_config=local)],
            Site.LINEAR: [
                Embedding(path="0.0", mask_config=local),
                Embedding(path="1", mask_config=local),
            ],
        },
    )
    x = torch.randn(2, 4, 3, requires_grad=True)
    clean = torch.randn_like(x, requires_grad=True)
    shapes = []
    expected = model(x)
    for module in (model, model[0], model[0][0], model[1]):
        module.register_forward_pre_hook(lambda m, a: shapes.append(a[0].shape))
    result = plan(model, x, clean, batch=batch(x))
    assert shapes == [(n, 4, 3) for n in (10, 12, 14, 12)]
    torch.testing.assert_close(result.output, expected)
    result.loss().backward()
    assert clean.grad.abs().sum() > 0


def test_distinct_ema_parameters_in_one_linear_call():
    model = nn.Linear(2, 2)
    terms = [
        Embedding(
            weight=1.0,
            loss=SupervisionLossOptions.MSE,
            teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=d),
        )
        for d in (0.25, 0.75)
    ]
    plan = SupervisionPlan.for_model(model, hidden_dim=2, settings={Site.OUTPUT: terms})
    with torch.no_grad():
        model.weight.add_(1)
        plan.update_teacher(model)
    x = torch.randn(3, 4, 2, requires_grad=True)
    clean = torch.randn_like(x, requires_grad=True)
    expected = sum(
        (model(x) - nn.functional.linear(clean, *avg.buffers()).detach())
        .square()
        .mean()
        for avg in plan.encoder_averages
    )
    shapes = []
    with model.register_forward_pre_hook(lambda m, a: shapes.append(a[0].shape)):
        result = plan(model, x, clean, batch=batch(x))
    assert shapes == [(9, 4, 2)]
    loss = result.loss()
    torch.testing.assert_close(loss, expected)
    params = (x, *model.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(loss, params), torch.autograd.grad(expected, params)
    )


def test_time_first_pooled_output_has_only_task_rows():
    class Pool(nn.Module):
        def forward(self, x, *, batch_first):
            assert not batch_first
            return x, x.mean(0)

    x = torch.randn(2, 3, 4)
    model = Pool()
    plan = SupervisionPlan.for_model(
        model, hidden_dim=4, settings={Site.OUTPUT: [Embedding()]}
    )
    guided = plan(
        model,
        x.transpose(0, 1),
        (x + 1).transpose(0, 1),
        batch=batch(x),
        encoder_kwargs={"batch_first": False},
    )
    torch.testing.assert_close(guided.output, (x.transpose(0, 1), x.mean(1)))


def test_later_reference_only_transitions_preserve_task_rng():
    from tests.unit.test_supervision_local import adaptive_halting, recurrent

    model = recurrent(halting=adaptive_halting())
    x = torch.full((2, 4, 2), 8.0)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.OUTPUT: [Embedding()]}
    )
    calls = []

    def consume(module, args):
        nn.functional.dropout(args[0].hidden, 0.3)
        calls.append(args[0].hidden.shape)

    with model.encoder.step.block_model.register_forward_pre_hook(consume):
        initial = torch.random.get_rng_state()
        expected = model(x)
        after = torch.rand(3)
        torch.random.set_rng_state(initial)
        guided = plan(model, x, -x, batch=batch(x))
    assert calls == [(2, 4, 2)] + [(4, 4, 2)] * 3
    torch.testing.assert_close(guided.output.hidden, expected.hidden)
    torch.testing.assert_close(torch.rand(3), after, atol=0, rtol=0)


def test_autocast_jacobian_preserves_dropout_precision_and_next_draw():
    torch.manual_seed(38)
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.35))
    x = torch.randn(2, 3, 4)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=4, settings={Site.OUTPUT: [Jacobian(epsilon=0.1)]}
    )
    state = torch.random.get_rng_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = model(x)
        after = torch.rand(4)
        torch.random.set_rng_state(state)
        guided = plan(model, x, x + 1, batch=replace(batch(x), input_mask=x < 0))
        torch.testing.assert_close(guided.output, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4), after, rtol=0, atol=0)
        assert guided.loss().isfinite()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("supply_logits", [False, True])
def test_grouped_classifier_reuses_the_joint_teacher_readout(reverse, supply_logits):
    model = nn.Linear(2, 2)
    head = nn.Linear(2, 3)
    terms = [
        ClassificationConsistencySupervisionConfig(
            teacher_config=TeacherConfig(gradient=policy)
        )
        for policy in (GradientOptions.STUDENT, GradientOptions.BOTH)
    ]
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        num_classes=3,
        classifier=head,
        settings={Site.OUTPUT: terms[::-1] if reverse else terms},
    )
    x = torch.randn(2, 3, 2)
    clean = torch.randn_like(x, requires_grad=True)
    calls = []
    with head.register_forward_pre_hook(lambda m, a: calls.append(a[0].shape)):
        result = plan(model, x, clean, batch=batch(x), classifier=head)
        logits = head(result.output[:, 0]) if supply_logits else result.classify(head)
        result.loss(logits=logits).backward()
    assert calls == ([(2, 2)] * 2 if supply_logits else [(4, 2)])
    assert clean.grad.abs().sum() > 0


def test_expert_sampler_usage_is_task_only():
    from emperor.sampler import SamplerModel
    from emperor.sampler._usage import SamplerUsageTrackerManager
    from tests.model_packages.vit.test_supervision import joint_model, labeled_pair

    settings = dict(package="vit/expert_linear", num_experts=4, top_k=2)
    model = joint_model(Embedding(), **settings).network
    baseline = joint_model(**settings).network
    baseline.load_state_dict(model.state_dict(), strict=False)
    images = labeled_pair()[0]
    mask = model.spatial_mask(images, deterministic=True)
    state = torch.random.get_rng_state()
    records = []
    for network in (baseline, model):
        trackers = [
            SamplerUsageTrackerManager().attach(m)
            for m in network.encoder.modules()
            if isinstance(m, SamplerModel)
        ]
        torch.random.set_rng_state(state)
        network(images, mask=mask)
        records.append(
            [
                (
                    t.last_expert_usage_counts,
                    t.cumulative_expert_usage_counts,
                    t.last_expert_usage_mass,
                )
                for t in trackers
            ]
        )
    assert len(records[0]) == 5
    torch.testing.assert_close(*records)


def test_ema_classification_shares_a_paired_dropout_draw():
    from copy import deepcopy

    torch.manual_seed(94)
    model = nn.Linear(6, 6)
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(6, 3))
    original = deepcopy(head)
    teacher = deepcopy(model)
    term = ClassificationConsistencySupervisionConfig(
        teacher_config=TeacherConfig(option=TeacherOptions.EMA)
    )
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=6,
        num_classes=3,
        classifier=head,
        settings={Site.OUTPUT: [term]},
    )
    with torch.no_grad():
        head[-1].weight.add_(0.25)
        model.weight.add_(0.5)
    x = torch.randn(3, 4, 6)
    clean = torch.randn_like(x, requires_grad=True)
    state = torch.random.get_rng_state()
    expected = head(model(x)[:, 0])
    after = torch.rand(3)
    torch.random.set_rng_state(state)
    target = original(teacher(clean)[:, 0])
    torch.random.set_rng_state(state)
    output = plan(model, x, clean, batch=batch(x), classifier=head)
    calls = []
    with head.register_forward_hook(lambda m, a, y: calls.append(y)):
        logits = output.classify(head)
        loss = output.loss(logits=logits)
    (packed,) = calls
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(packed[3:], target)
    torch.testing.assert_close(torch.rand(3), after, atol=0, rtol=0)
    loss.backward()
    assert clean.grad is None


def test_capacity_and_random_topk_use_independent_view_statistics():
    from types import SimpleNamespace

    from emperor.experts._routing.capacity import ExpertCapacityHandler
    from emperor.supervision import SupervisionContext

    capacity = ExpertCapacityHandler(
        SimpleNamespace(
            capacity_factor=0.5, top_k=1, num_experts=2, dropped_token_behavior=None
        )
    )

    class Sample(nn.Module):
        def forward(self, x):
            rows = x.size(0)
            samples = torch.multinomial(x[:, 0].softmax(-1), 2)
            active, overflow = capacity.split(torch.arange(rows), rows, training=True)
            indices = active.new_zeros(rows)
            indices[active] = 1
            assert active.numel() + overflow.numel() == rows
            return x + samples[:, None, :] + indices[:, None, None]

    model = Sample()
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.OUTPUT: [Embedding()]}
    )
    x = torch.randn(8, 3, 2)
    y = torch.randn_like(x)
    rng = torch.random.get_rng_state()
    expected = model(x)
    after = torch.rand(4)
    torch.random.set_rng_state(rng)
    teacher = model(y)
    torch.random.set_rng_state(rng)
    comparisons = []
    with plan.objectives[0].register_forward_pre_hook(
        lambda m, a: comparisons.append(a[0])
    ):
        result = plan(model, x, y, batch=batch(x))
        result.loss()
    torch.testing.assert_close(result.output, expected)
    torch.testing.assert_close(comparisons[0].target, teacher)
    torch.testing.assert_close(torch.rand(4), after, rtol=0, atol=0)
    assert SupervisionContext.current() is None


@pytest.mark.parametrize("training", [False, True])
def test_time_major_label_only_classifier_selects_one_position_per_row(training):
    class Sequence(nn.Module):
        def forward(self, x, *, batch_first):
            assert not batch_first
            return x

    model = Sequence().train(training)
    head = nn.Linear(2, 3)
    term = ClassificationConsistencySupervisionConfig(target=TargetOptions.LABELS)
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=2,
        classifier=head,
        num_classes=3,
        settings={Site.OUTPUT: [term]},
    )
    x = torch.randn(2, 5, 2)
    result = plan(
        model,
        x.transpose(0, 1),
        batch=replace(batch(x), labels=torch.tensor([1, 0])),
        classifier=head,
        encoder_kwargs={"batch_first": False},
    )
    torch.testing.assert_close(result.classify(head), head(x[:, 0]))
