"""Exercise direct owner configurations independently of package shorthands."""

from dataclasses import replace

import pytest
import torch
from torch import nn

from emperor.layers import LayerState
from emperor.supervision import (
    Comparison,
    PredictorConfig,
    PredictorOptions,
    SupervisionPlan,
)
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig as Embedding,
)
from emperor.supervision import (
    SupervisionLossOptions as Loss,
)
from tests.unit.test_supervision_engine import Chain, batch, standard
from tests.unit.test_transformer import linear_stack


class StackEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.stack = config.build()

    def forward(self, inputs):
        return self.stack(LayerState(hidden=inputs))


def test_nested_layer_and_stack_owner_reduce_repeated_template_once():
    term = Embedding(weight=0.1, loss=Loss.MSE)
    config = linear_stack(2, 2, num_layers=3)
    config.layer_config.supervision_configs = [term]
    config.supervision_configs = [replace(term, weight=0.4)]
    encoder = StackEncoder(config)
    for layer in encoder.stack.layers:
        with torch.no_grad():
            layer.model.weight_params.copy_(torch.eye(2))
            layer.model.bias_params.zero_()
    plan = SupervisionPlan.for_model(encoder, hidden_dim=2)
    assert len(plan.objectives) == 2
    inputs = torch.randn(2, 3, 2, requires_grad=True)
    loss = plan(encoder, inputs, inputs.detach() + 1, batch=batch(inputs)).loss()
    torch.testing.assert_close(loss, torch.tensor(0.5))
    loss.backward()
    torch.testing.assert_close(
        inputs.grad, torch.full_like(inputs, -1 / inputs.numel())
    )
    assert term.input_dim is None
    assert term.mask_config is None


def test_recurrent_owner_finds_all_committed_updates():
    model = Chain(standard(supervision_configs=[Embedding(weight=0.2, loss=Loss.MSE)]))
    plan = SupervisionPlan.for_model(model, hidden_dim=2)
    x = torch.randn(1, 3, 2, requires_grad=True)
    loss = plan(model, x, x.detach() + 1, batch=batch(x)).loss()
    torch.testing.assert_close(loss, torch.tensor(0.2))
    loss.backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, -0.4 / x.numel()))


@pytest.mark.parametrize("owner", ["layer", "stack", "recurrent"])
@pytest.mark.parametrize("invalid", [[42], [Embedding(weight=-1.0)]])
def test_invalid_owner_settings_fail_before_parameter_allocation(owner, invalid):
    config = standard() if owner == "recurrent" else linear_stack(2, 2, num_layers=3)
    target = config.layer_config if owner == "layer" else config
    target.supervision_configs = invalid
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match="supervision"):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_owner_cannot_silently_disregard_unmatched_selector():
    config = linear_stack(2, 2)
    config.layer_config.supervision_configs = [Embedding(path="missing")]
    with pytest.raises(ValueError, match="no component"):
        SupervisionPlan.for_model(StackEncoder(config), hidden_dim=2)


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_direct_comparisons_validate_position_weights(weight):
    x = torch.ones(1, 3, 2)
    comparison = Comparison(
        student=x,
        target=x + 1,
        valid=batch(x).valid,
        weights=torch.tensor([[1.0, weight, 1.0]]),
    )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        Embedding().build()(comparison)


def test_one_feature_normalization_is_always_constant():
    with pytest.raises(ValueError, match="two features"):
        Embedding(input_dim=1, normalize_flag=True).build()
    x = torch.ones(1, 3, 1)
    comparison = Comparison(
        student=x, target=x + 1, valid=batch(x).valid, weights=batch(x).support
    )
    with pytest.raises(ValueError, match="two features"):
        Embedding(normalize_flag=True).build()(comparison)


def test_direct_learned_prediction_checks_width_before_matrix_multiplication():
    x = torch.ones(1, 3, 2)
    comparison = Comparison(
        student=x, target=x + 1, valid=batch(x).valid, weights=batch(x).support
    )
    config = Embedding(
        input_dim=4, predictor_config=PredictorConfig(option=PredictorOptions.LINEAR)
    )
    with pytest.raises(ValueError, match="width"):
        config.build()(comparison)


def test_custom_stack_shorthand_and_distinct_owner_objectives_both_apply():
    from emperor.supervision import SupervisionSite

    cfg = linear_stack(2, 2, num_layers=2)
    assert cfg.layer_config is not None
    cfg.layer_config.supervision_configs = [
        Embedding(weight=0.1, loss=Loss.MSE),
        Embedding(weight=0.2, loss=Loss.L1),
    ]
    encoder = StackEncoder(cfg)
    for layer in encoder.stack.layers:
        nn.init.eye_(layer.model.weight_params)
        nn.init.zeros_(layer.model.bias_params)
    term = Embedding(weight=0.4, loss=Loss.MSE)
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=2, settings={SupervisionSite.STACK: [term]}
    )
    assert plan is not None and len(plan.objectives) == 3
    x = torch.zeros(1, 3, 2, requires_grad=True)
    loss = plan(encoder, x, x.detach() + 2, batch=batch(x)).loss()
    torch.testing.assert_close(loss, torch.tensor(2.4))
    torch.testing.assert_close(
        torch.autograd.grad(loss, x)[0], torch.full_like(x, -2.2 / x.numel())
    )


def test_output_guidance_works_across_feature_restoration():
    from emperor.compression import (
        CompressionAxisOptions,
        CompressionConfig,
        CompressionOptions,
    )
    from emperor.supervision import SupervisionSite

    cfg = linear_stack(4, 4)
    cfg.compression_config = CompressionConfig(
        option=CompressionOptions.LOCAL_POOL,
        axis=CompressionAxisOptions.FEATURE,
        max_slots=2,
    )
    encoder = StackEncoder(cfg)
    term = Embedding(weight=1.0, loss=Loss.MSE)
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=4, settings={SupervisionSite.OUTPUT: [term]}
    )
    assert plan is not None
    x = torch.randn(1, 3, 4, requires_grad=True)
    result = plan(encoder, x, x.detach() + 1, batch=batch(x))
    with torch.no_grad():
        target = encoder(x.detach() + 1).hidden
    expected = (result.output.hidden - target).square().mean()
    assert result.output.hidden.shape == x.shape
    torch.testing.assert_close(result.loss(), expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.loss(), x, retain_graph=True)[0],
        torch.autograd.grad(expected, x)[0],
    )


def test_frozen_features_still_train_a_prediction_head_without_gradient_hooks_on_inputs():
    from emperor.supervision import SupervisionSite

    cfg = Embedding(
        diagnostics_flag=True,
        predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
    )
    encoder = nn.Identity()
    plan = SupervisionPlan.for_model(
        encoder, hidden_dim=2, settings={SupervisionSite.OUTPUT: [cfg]}
    )
    assert plan is not None
    x = torch.ones(2, 3, 2)
    loss = plan(encoder, x, x + 2, batch=batch(x)).loss()
    assert loss is not None
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in plan.parameters())
    assert plan.diagnostics["0.output.embedding_reconstruction.gradient_norm"] == 0
