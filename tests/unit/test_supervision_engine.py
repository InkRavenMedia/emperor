"""Directional training on true Emperor recurrent modules and projection boundaries."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    FuturePredictionSupervisionConfig as Future,
)
from emperor.supervision import (
    GradientOptions,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    SupervisionBatch,
    SupervisionPlan,
    TeacherConfig,
    TeacherOptions,
)
from emperor.supervision import (
    JacobianMatchingSupervisionConfig as Jacobian,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from emperor.supervision import (
    SupervisionSite as Site,
)
from tests.unit.test_recurrent_composition_tiny_recursive_model import _config as trm
from tests.unit.test_recurrent_composition_tiny_recursive_model import (
    _RecordingBlockConfig,
)


class Chain(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = config.build()

    def forward(self, inputs):
        return self.encoder(LayerState(hidden=inputs))


def standard(steps=5, **kwargs):
    return RecurrentLayerConfig(
        input_dim=2,
        output_dim=2,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        block_config=_RecordingBlockConfig(
            input_dim=2, output_dim=2, increment=1.0, auxiliary_loss=None
        ),
        max_steps=steps,
        initial_iterations=steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        **kwargs,
    )


def batch(x):
    return SupervisionBatch(
        support=x.new_ones(x.shape[:-1]),
        valid=torch.ones_like(x[..., 0], dtype=torch.bool),
    )


def run(model, cfg, student, clean=None, site=Site.RECURRENT):
    plan = SupervisionPlan.for_model(
        model, hidden_dim=student.size(-1), settings={site: (cfg,)}
    )
    return plan(model, student, clean, batch=batch(student))


def test_prediction_1_to_5_only_trains_earlier_computation():
    model = Chain(standard())
    hidden = torch.ones(2, 4, 2, requires_grad=True)
    term = Future(
        weight=1.0,
        loss=Loss.MSE,
        prediction_horizons=(4,),
        predictor_config=PredictorConfig(option=PredictorOptions.DIRECT),
    )
    result = run(model, term, hidden)
    assert result.output.hidden.eq(6).all()
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(16.0))
    loss.backward()
    torch.testing.assert_close(
        hidden.grad, torch.full_like(hidden, -8 / hidden.numel())
    )
    torch.testing.assert_close(
        model.encoder.step.block_model.scale.grad, torch.tensor(-8.0)
    )


def test_trm_observes_answers_and_preserves_task_state():
    model = Chain(
        trm(
            model_dim=2,
            answer_update_count=2,
            latent_updates_per_answer_update=2,
            no_gradient_transition_count=0,
        )
    )
    x = torch.ones(2, 4, 2, requires_grad=True)
    term = Embedding(weight=1.0, loss=Loss.MSE)
    result = run(model, term, x, x.detach() + 1)
    events = next(
        events
        for stream, events in result.context.events.items()
        if stream.path == "encoder.step"
    )
    assert len(events) == 2
    assert len(model.encoder.step.block_model.inputs) == 6
    # Answers are 2*x+3 and 10*x+15. Squared differences are 4 and 100.
    torch.testing.assert_close(result.loss(), torch.tensor(52.0))
    result.loss().backward()
    assert x.grad.abs().sum() > 0


def test_frozen_sources_are_rejected_before_forward():
    model = Chain(
        trm(model_dim=2, answer_update_count=3, latent_updates_per_answer_update=1)
    )
    with pytest.raises(ValueError, match="gradient"):
        SupervisionPlan.for_model(
            model, hidden_dim=2, settings={Site.RECURRENT: (Future(),)}
        )


@pytest.mark.parametrize("joint", [True, False])
def test_one_way_and_two_way_teacher(joint):
    encoder = nn.Linear(2, 2, bias=False)
    x = torch.randn(2, 3, 2, requires_grad=True)
    y = torch.randn(2, 3, 2, requires_grad=True)
    teacher = TeacherConfig(
        gradient=GradientOptions.BOTH if joint else GradientOptions.STUDENT
    )
    loss = run(encoder, Embedding(teacher_config=teacher), x, y, Site.OUTPUT).loss()
    loss.backward()
    assert x.grad.abs().sum() > 0
    assert (y.grad is not None) == joint


@pytest.mark.parametrize(
    "scope", [MaskingScopeOptions.INPUT, MaskingScopeOptions.LOCAL]
)
@pytest.mark.parametrize(
    "mode", [MaskingOptions.SPAN, MaskingOptions.TOKENS, MaskingOptions.FEATURES]
)
def test_fresh_masked_copy_respects_prefix_and_preserves_live_trajectory(scope, mode):
    torch.manual_seed(3)
    model = Chain(standard(3))
    x = torch.randn(3, 10, 2, requires_grad=True)
    metadata = batch(x)
    metadata.valid[:, 0] = False
    metadata.valid[1, 6:] = False
    config = Embedding(mask_config=MaskingConfig(scope=scope, option=mode, ratio=0.4))
    plan = SupervisionPlan.for_model(
        model, hidden_dim=2, settings={Site.RECURRENT: (config,)}
    )
    rng = torch.random.get_rng_state()
    result = plan(model, x, x, batch=metadata)
    assert torch.equal(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(result.output.hidden, x + 3)
    assert len(model.encoder.step.block_model.inputs) == 3
    loss = result.loss()
    assert loss > 0
    loss.backward()
    if scope is MaskingScopeOptions.LOCAL:
        # A purely pointwise map y=x*w+1 cannot learn w at a freshly zeroed x.
        assert model.encoder.step.block_model.scale.grad == 0
    else:
        assert model.encoder.step.block_model.scale.grad.abs() > 0
    assert not x.grad[~metadata.valid].any()


class Contextual(nn.Module):
    supervision_site = "BLOCK"

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return inputs + self.scale * inputs.mean(dim=1, keepdim=True)


def test_local_mask_supplies_a_live_gradient_for_contextual_prediction():
    model = nn.Sequential(Contextual())
    x = torch.ones(2, 6, 3, requires_grad=True)
    config = Embedding(
        weight=1.0,
        loss=Loss.MSE,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.5),
    )
    result = run(model, config, x, site=Site.BLOCK)
    assert result.output.eq(2).all()
    loss = result.loss()
    torch.testing.assert_close(loss, torch.tensor(2.25))
    loss.backward()
    torch.testing.assert_close(model[0].scale.grad, torch.tensor(-1.5))


def directional(encoder, teacher=None, student=None, clean=None):
    if student is None:
        student = torch.tensor([[[0.0, 2.0]]])
    if clean is None:
        clean = torch.tensor([[[3.0, 2.0]]])
    hidden = torch.tensor([[[True, False]]]).expand_as(student)
    term = Jacobian(
        weight=1.0, epsilon=0.125, teacher_config=teacher, diagnostics_flag=True
    )
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=2, settings={Site.OUTPUT: [term]}
    )
    return plan, student, clean, replace(batch(student), input_mask=hidden)


def test_directional_linear_response_and_stopped_ema():
    encoder = nn.Linear(2, 2, bias=True)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(2))
        encoder.bias.zero_()
    plan, x, y, mask = directional(encoder, TeacherConfig(option=TeacherOptions.EMA))
    with torch.no_grad():
        encoder.weight[1, 1] = 3
        encoder.bias.fill_(8)
    loss = plan(encoder, x, y, batch=mask).loss()
    # Along (0, +-1) a slope difference of 2 appears in one of two outputs.
    torch.testing.assert_close(loss, torch.tensor(2.0))
    loss.backward()
    torch.testing.assert_close(
        encoder.weight.grad, torch.tensor([[0.0, 0.0], [0.0, 2.0]])
    )
    torch.testing.assert_close(encoder.bias.grad, torch.zeros(2))


class Product(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return self.scale * ((inputs[..., :1] + 1) * inputs[..., 1:]).expand_as(inputs)


@pytest.mark.parametrize("joint", [False, True])
def test_directional_uses_visible_coordinates_with_matched_random_direction(joint):
    encoder = Product()
    plan, x, y, mask = directional(
        encoder,
        TeacherConfig(
            gradient=GradientOptions.BOTH if joint else GradientOptions.STUDENT
        ),
    )
    x.requires_grad_()
    y.requires_grad_()
    loss = plan(encoder, x, y, batch=mask).loss()
    torch.testing.assert_close(loss, torch.tensor(9.0))
    loss.backward()
    torch.testing.assert_close(
        encoder.scale.grad, torch.tensor(18.0 if joint else -6.0)
    )
    assert x.grad.abs().sum() > 0
    assert (y.grad is not None) == joint


def test_directional_holds_dropout_fixed_and_preserves_rng():
    encoder = nn.Sequential(nn.Dropout(0.3), nn.Linear(2, 2))
    clean = torch.randn(4, 5, 2)
    student = clean.clone()
    student[..., 0] = 0
    plan, x, y, mask = directional(encoder, student=student, clean=clean)
    initial = torch.random.get_rng_state()
    expected = encoder(x)
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(initial)
    result = plan(encoder, x, y, batch=mask)
    torch.testing.assert_close(result.output, expected)
    torch.testing.assert_close(result.loss(), torch.tensor(0.0), atol=1.0e-10, rtol=0.0)
    assert torch.equal(torch.random.get_rng_state(), after)
    with pytest.raises(ValueError, match="floating"):
        plan(encoder, x.long(), y.long(), batch=mask)
