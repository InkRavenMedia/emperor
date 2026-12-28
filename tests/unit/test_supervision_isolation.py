"""Reference passes must preserve the state owned by the primary execution."""

from dataclasses import replace
from threading import Lock
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from emperor.augmentations.adaptive_parameters import LinearDecayConfig
from emperor.experiments.classifier import ImageHeadOptions
from emperor.layers import (
    AttentionResidualConfig,
    LayerState,
    RecurrentLayerMonitorCallback,
)
from emperor.linears import LinearMonitorCallback
from emperor.nn import ForwardSchedule
from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    Comparison,
    DifficultyPredictionSupervisionConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    SupervisionContext,
    SupervisionPlan,
    SupervisionSite,
    TeacherConfig,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from models.catalog import model_package
from tests.model_packages.vit.test_classification_reconstruction import ENCODER, TASK
from tests.model_packages.vit.test_supervision import joint_model, labeled_pair
from tests.unit.test_layer_residual_variants import _coefficient_stack_config
from tests.unit.test_supervision_engine import batch


@pytest.mark.parametrize("local", [True, False])
def test_monitor_hooks_and_trainer_remain_attached_only_to_live_modules(local):
    term = Embedding()
    if local:
        term = replace(term, mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL))
    model = joint_model(
        layer_supervision_configs=[term],
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_max_steps=2,
        recurrent_no_gradient_transition_count=0,
    )
    trainer = SimpleNamespace(global_step=0, training=True, lock=Lock())
    callback = LinearMonitorCallback(log_every_n_steps=1)
    recurrence = RecurrentLayerMonitorCallback(log_every_n_steps=1)
    callback.on_fit_start(trainer, model)
    callback.on_train_batch_start(trainer, model, None, 0)
    recurrence.on_fit_start(trainer, model)
    try:
        forward = model.network.encoder.transformer.forward
        for _ in range(2):
            loss = model.training_step(labeled_pair(), 0)
            assert loss.isfinite()
            loss.backward()
            assert model.network.encoder.transformer.forward is forward
            assert SupervisionContext.current() is None
    finally:
        callback.on_fit_end(trainer, model)
        recurrence.on_fit_end(trainer, model)


class ResidualStack(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = _coefficient_stack_config(bias_flag=False)
        cfg.input_dim = cfg.output_dim = 3
        cfg.layer_config.residual_config = AttentionResidualConfig(
            block_size=1, rms_norm_epsilon=1.0e-6
        )
        cfg.apply_output_postprocessing_flag = True
        self.stack = cfg.build()

    def forward(self, x):
        return self.stack(LayerState(hidden=x))


def test_local_mask_applies_to_every_residual_source_without_touching_live_history():
    x = torch.arange(1.0, 7.0).reshape(1, 2, 3).requires_grad_()
    model = ResidualStack()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    cfg = Embedding(
        path="stack.layers.1",
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=1.0),
    )
    plan = SupervisionPlan.for_model(
        model, hidden_dim=3, settings={SupervisionSite.LAYER: (cfg,)}
    )
    data = []
    with plan.objectives[0].register_forward_pre_hook(
        lambda module, args: data.append(args[0])
    ):
        result = plan(model, x, batch=batch(x))
        loss = result.loss()
    torch.testing.assert_close(result.output.hidden, x / 3)
    torch.testing.assert_close(data[0].student, torch.zeros_like(x))
    assert loss > 0
    loss.backward()
    assert x.grad.count_nonzero() == 0


def test_excluded_nonfinite_positions_are_never_passed_to_a_learned_head():
    cfg = Embedding(
        input_dim=3,
        predictor_config=PredictorConfig(
            option=PredictorOptions.RESIDUAL, hidden_dim=7
        ),
    )
    objective = cfg.build()
    assert objective.predictor[0].out_features == 7
    student = torch.tensor([[[1.0, 2.0, 3.0], [float("nan")] * 3]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    values = objective(
        Comparison(
            student=student,
            target=torch.zeros_like(student),
            valid=mask,
            weights=mask.float(),
        )
    )
    values.values.sum().backward()
    assert all(p.grad.isfinite().all() for p in objective.parameters())
    assert student.grad[:, 1].count_nonzero() == 0


def test_detached_diagnostics_track_selected_positions_and_only_auxiliary_gradient():
    torch.manual_seed(101)
    model = nn.Identity()
    cfg = Embedding(diagnostics_flag=True, weight=1.0)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.OUTPUT: [cfg]}
    )
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [90.0, 90.0]]], requires_grad=True)
    view = replace(batch(x), support=torch.tensor([[1.0, 1.0, 0.0]]))
    result = plan(model, x, torch.zeros_like(x), batch=view)
    aux = result.loss()
    values = plan.diagnostics
    prefix = "0.output.embedding_reconstruction."
    torch.testing.assert_close(values[prefix + "variance"], torch.tensor(1.0))
    assert values[prefix + "coverage"] == 1
    assert values[prefix + "events"] == 1
    (aux + result.output.sum() * 5.0).backward()
    torch.testing.assert_close(values[prefix + "gradient_norm"], torch.tensor(0.5))
    assert values[prefix + "gradient_finite"]
    assert all(
        not value.requires_grad and value.grad_fn is None for value in values.values()
    )
    plan.eval()
    assert plan(model, x, batch=view).loss() is None
    assert plan.diagnostics is values


def test_unused_and_unscheduled_target_is_rejected_or_reported():
    model = nn.Sequential(nn.Linear(2, 2))
    cfg = Embedding(path="0", diagnostics_flag=False)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.LINEAR: [cfg]}
    )
    x = torch.zeros(1, 2, 2)
    result = plan(model, x, x + 1, batch=replace(batch(x), support=torch.zeros(1, 2)))
    assert result.loss() == 0
    assert plan.diagnostics == {}
    assert all(not v.requires_grad and v.item() == 0 for v in plan.coverage.values())
    assert len(plan.coverage) == 1


def test_identical_views_agree_on_adaptive_classification_before_live_decay():
    torch.manual_seed(7)
    package = model_package("vit/linear")
    term = ClassificationConsistencySupervisionConfig(
        teacher_config=TeacherConfig(mask_fraction=1.0), weight=1.0
    )
    config = package.build_configuration(
        experiment_task=TASK,
        config_overrides=ENCODER
        | dict(
            output_supervision_configs=[term],
            classifier_head_option=ImageHeadOptions.ADAPTIVE_LINEAR,
        ),
    )
    config.classifier_head_config.adaptive_augmentation_config.weight_config.decay_config = LinearDecayConfig(
        decay_rate=0.5, decay_warmup_batches=0
    )
    network = package.build_model(config).network
    images = labeled_pair()[0]
    mask = network.spatial_mask(images, deterministic=True)
    for count in range(1, 4):
        _, _, loss = network(images, mask=mask)
        torch.testing.assert_close(loss, torch.tensor(0.0))
        assert [
            v.item()
            for k, v in network.classifier.named_buffers()
            if k.endswith("decay_step")
        ] == [count]


class Scheduled(nn.Module):
    def __init__(self):
        super().__init__()
        self.decay = LinearDecayConfig(decay_rate=0.5, decay_warmup_batches=0).build()
        self.weight = nn.Parameter(torch.eye(2))

    def forward(self, x):
        return x @ self.decay(self.weight)


def test_reference_sees_the_same_batched_schedule_without_advancing_it():
    model = Scheduled()
    x = torch.ones(4, 2, 2)
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.OUTPUT: [Embedding(weight=1.0)]}
    )
    with ForwardSchedule.batched_calls(2, 2):
        result = plan(model, x, x, batch=batch(x))
    torch.testing.assert_close(result.loss(), torch.tensor(0.0))
    assert model.decay.decay_step.item() == 2


def test_difficulty_cannot_use_unrelated_reconstruction_errors():
    with pytest.raises(ValueError, match="task.*mask"):
        joint_model(
            DifficultyPredictionSupervisionConfig(
                mask_config=MaskingConfig(option=MaskingOptions.TOKENS)
            )
        )


def test_partial_teacher_draws_change_across_batches_and_resume_exactly():
    torch.manual_seed(553)
    model = nn.Identity()
    cfg = Embedding(teacher_config=TeacherConfig(mask_fraction=0.5))
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.OUTPUT: [cfg]}
    )
    x = torch.zeros(2, 80, 2)
    y = torch.ones_like(x)
    mask = torch.zeros(2, 80, 1, dtype=torch.bool)
    mask[:, 2:] = True
    x[:, :2] = 1.0
    inputs = replace(batch(x), input_mask=mask)
    draws = []
    before = torch.random.get_rng_state()
    with plan.objectives[0].register_forward_pre_hook(
        lambda module, args: draws.append(args[0].target)
    ):
        plan(model, x, y, batch=inputs).loss()
        checkpoint = plan.state_dict()
        plan(model, x, y, batch=inputs).loss()
        plan.load_state_dict(checkpoint)
        plan(model, x, y, batch=inputs).loss()
    assert torch.equal(before, torch.random.get_rng_state())
    assert not torch.equal(draws[0], draws[1])
    assert torch.equal(draws[1], draws[2])
    for target in draws:
        assert target[:, :2].eq(1).all()
        assert target[:, :, 0].equal(target[:, :, 1])


@pytest.mark.parametrize("fail", [False, True])
def test_deferred_measurement_releases_observations_also_on_error(fail):
    term = DifficultyPredictionSupervisionConfig()
    model = nn.Sequential(nn.Linear(2, 2))
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.OUTPUT: [term]}
    )
    x = torch.zeros(2, 3, 2)
    result = plan(model, x, batch=batch(x))
    if fail:
        with pytest.raises(ValueError, match="errors"):
            result.loss()
    else:
        loss = result.loss(errors=torch.ones(2, 3))
        assert result.loss() is loss
        loss.backward()
    assert not result.context.events and not result.context.mixtures
    assert not result.measurements and result.readouts is None


def test_replays_only_collect_the_requested_sites():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    terms = [
        Embedding(path="0"),
        Embedding(path="1", mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)),
    ]
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={SupervisionSite.LINEAR: terms}
    )
    x = torch.zeros(2, 3, 2)
    result = plan(model, x, x + 1, batch=batch(x))
    reference = result.measurements[0][3]
    assert {s.path for s in reference.events if s.path} == {"0"}
    result.loss().backward()


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA device unavailable"
            ),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS device unavailable"
            ),
        ),
    ],
)
def test_classifier_dropout_replays_the_live_draw_and_restores_rng(backend):
    device = torch.device(backend)
    model = nn.Sequential(nn.Dropout(0.3), nn.Linear(8, 8)).to(device)
    classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(8, 4)).to(device)
    term = ClassificationConsistencySupervisionConfig()
    plan = SupervisionPlan.for_model(
        model,
        hidden_dim=8,
        num_classes=4,
        settings={SupervisionSite.OUTPUT: [term]},
        classifier=classifier,
    )
    assert plan is not None
    x = torch.ones(8, 5, 8, device=device)
    torch.manual_seed(78)
    expected = classifier(model(x)[:, 0])
    after = torch.rand(3, device=device)
    torch.manual_seed(78)
    result = plan(model, x, x, batch=batch(x), classifier=classifier)
    primary = classifier(result.output[:, 0])
    auxiliary = result.loss(logits=primary)
    torch.testing.assert_close(primary, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        auxiliary, torch.zeros((), device=device), atol=1.0e-6, rtol=0
    )
    torch.testing.assert_close(torch.rand(3, device=device), after, rtol=0, atol=0)
