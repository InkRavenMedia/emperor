"""Independent scalar predictions, ordered sweeps and local partial derivatives."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState
from emperor.layers import (
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    PredictiveCorrectionRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig
from tests.unit.test_recurrent_composition_blocks import _encoder_block, _self_attention


def _config(width=1, steps=1, **options):
    return replace(
        PredictiveCorrectionRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            block_config=RecordingBlockConfig(),
            lower_feedforward_weight=0.5,
            upper_feedforward_weight=0.5,
            feedback_weight=0.25,
            lower_step_size=0.25,
            upper_step_size=0.25,
        ),
        **options,
    )


def _scalar(**options):
    model = _config(**options).build().double().eval()
    with torch.no_grad():
        model.block_model.scale.fill_(2.0)
        model.step.upper_block_model.scale.fill_(3.0)
        for role, scale in (
            (model.step.lower_predictor, 1.0),
            (model.step.upper_predictor, 0.5),
        ):
            weights = role.model.weight_params
            weights.copy_(scale * torch.eye(weights.size(0), dtype=torch.double))
            role.model.bias_params.zero_()
    return model


def test_two_sweeps_predict_old_levels_then_apply_fresh_bottom_up_drive():
    model = _scalar(steps=2)
    x = torch.tensor([[1.0]], dtype=torch.double)
    caller = LayerState(x, loss=x.new_tensor(3.0))
    history = []
    predicted = []
    with (
        model.step.register_forward_hook(lambda _, args, out: history.append(out)),
        model.step.lower_predictor.register_forward_pre_hook(
            lambda _, args: predicted.append(args[0].item())
        ),
        model.step.upper_predictor.register_forward_pre_hook(
            lambda _, args: predicted.append(args[0].item())
        ),
    ):
        result = model(caller)
    assert result is caller
    # F1=2x, F2=3x, G1=u, G2=v/2 give (u,v)=(2,6) initially.
    # Local MSE derivatives (2,1) give u'=1.75, v'=5.375. A stale
    # feed-forward input gives 5.75. An updated target gives 5.3125.
    assert predicted == pytest.approx([2.0, 6.0, 1.75, 5.375])
    assert [s.lower.item() for s in history] == pytest.approx([1.75, 1.734375])
    assert [s.hidden.item() for s in history] == pytest.approx([5.375, 5.0546875])
    assert all(s.fixed_input is x for s in history)
    assert [s.hidden.item() for s in model.block_model.calls] == [1.0, 1.0, 1.0]
    assert [
        s.hidden.item() for s in model.step.upper_block_model.calls
    ] == pytest.approx([2.0, 1.75, 1.734375])
    assert model.block_model is not model.step.upper_block_model
    assert result.loss.item() == pytest.approx(3 + 6 * 0.25)
    assert result.hidden.item() == pytest.approx(5.0546875)
    assert x.item() == 1.0
    torch.testing.assert_close(model(LayerState(x)).hidden, result.hidden)


def test_one_sweep_preserves_local_partial_semantics_and_mixed_derivatives():
    model = _scalar()
    x = torch.ones(1, 1, dtype=torch.double, requires_grad=True)
    y = model(LayerState(x)).hidden
    lower = model.step.lower_predictor.model.weight_params
    upper = model.step.upper_predictor.model.weight_params
    # Write p,q for the feedforward scales, a,b for predictors.
    # u=px, v=qu, g1=2a(au-x), g2=2b(bv-u). Differentiate
    # u'=.5px+.25bv+.25u-.25g1 and v'=.5qu'+.5v-.25g2.
    grads = torch.autograd.grad(
        y.sum(),
        (x, model.block_model.scale, model.step.upper_block_model.scale, lower, upper),
    )
    assert tuple(g.item() for g in grads) == pytest.approx(
        (5.375, 2.3125, 2.0, -2.25, 0.25)
    )
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_local_derivatives_survive_frozen_evaluation_and_preserve_parameter_gradients(
    context,
):
    model = _scalar()
    model.requires_grad_(False)
    model.block_model.scale.grad = torch.tensor(19.0, dtype=torch.double)
    before = deepcopy(model.state_dict())
    with context():
        x = torch.tensor([[1.0], [-2.0]], dtype=torch.double)
        result = model(LayerState(x))
    torch.testing.assert_close(result.hidden, 5.375 * x)
    assert not result.hidden.requires_grad
    for name, p in model.named_parameters():
        torch.testing.assert_close(p, before[name])
    assert model.block_model.scale.grad.item() == 19.0


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({"feedback_weight": 0.0}, 5.0),
        ({"lower_step_size": 0.0, "upper_step_size": 0.0}, 6.375),
        ({"lower_step_size": 0.0, "upper_step_size": 0.0, "feedback_weight": 0.0}, 6.0),
        ({"upper_feedforward_weight": 0.0}, 5.75),
    ],
)
def test_zero_coefficients_define_real_ablations(changes, expected):
    model = _scalar(**changes)
    result = model(LayerState(torch.ones(1, 1, dtype=torch.double)))
    assert result.hidden.item() == pytest.approx(expected)


@pytest.mark.parametrize("batch_first", [False, True])
def test_mean_square_is_per_example_over_valid_sites_and_features(batch_first):
    model = _scalar()
    with torch.inference_mode():
        x = torch.tensor(
            [
                [[1.0], [2.0], [torch.nan]],
                [[1.0], [99.0], [100.0]],
                [[7.0], [8.0], [9.0]],
            ],
            dtype=torch.double,
        )
        padding = torch.tensor(
            [[False, False, True], [False, True, True], [True, True, True]]
        )
        first = x if batch_first else x.transpose(0, 1)
        state = AttentionLayerState(first, key_padding_mask=padding)
        with RecurrentSlotLayout.bind(3, batch_first=batch_first):
            out = model(state)
    # The first row has two valid errors, halving both gradients. The
    # second has one. The third must never divide by zero.
    expected = x.new_tensor(
        [[[5.875], [11.75], [0]], [[5.375], [0], [0]], [[0], [0], [0]]]
    )
    actual = out.hidden if batch_first else out.hidden.transpose(0, 1)
    torch.testing.assert_close(actual, expected)
    assert out.key_padding_mask is padding
    two_channels = _scalar(width=2)
    features = x.new_tensor([[1.0, 2.0]])
    torch.testing.assert_close(
        two_channels(LayerState(features)).hidden, features * 5.875
    )


def test_gradient_boundary_detaches_both_prior_levels_but_reuses_fixed_evidence():
    model = _scalar(steps=2, gradient_transition_count=1)
    x = torch.ones(1, 1, dtype=torch.double, requires_grad=True)
    cost = x.new_tensor(4.0, requires_grad=True)
    result = model(LayerState(x, loss=cost))
    assert result.hidden.item() == pytest.approx(5.0546875)
    # Last tick only. Direct F1 input and the lower prediction target x
    # give .5*3*(.5*2+.25*2)=2.25. Earlier levels have been detached.
    dx, dcost = torch.autograd.grad(result.hidden.sum() + result.loss, (x, cost))
    assert dx.item() == pytest.approx(2.25)
    assert dcost.item() == 1.0


@pytest.mark.parametrize("expert", [False, True])
@pytest.mark.parametrize("adaptive", [False, True])
def test_role_templates_execute_with_independent_parameters_and_strict_resume(
    adaptive, expert
):
    if expert:
        block = moe_config(32, 32, adaptive=adaptive)
    else:
        block = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
    template = _config(
        width=32,
        steps=3,
        initial_iterations=2,
        block_config=block,
        upper_block_config=linear_stack_config(32),
        lower_predictor_config=LinearLayerConfig(bias_flag=False),
        upper_predictor_config=adaptive_stack(32, 32),
    )
    original = deepcopy(template)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(330)
        model = template.build().eval()
        x = torch.randn(2, 3, 32, requires_grad=True)
    assert template == original
    assert model.step.lower_predictor.model.bias_params is None
    modules = (
        model.block_model,
        model.step.upper_block_model,
        model.step.lower_predictor,
        model.step.upper_predictor,
    )
    calls = []
    handles = [
        m.register_forward_hook(lambda m, *_: calls.append(id(m))) for m in modules
    ]
    try:
        out = model(LayerState(x))
    finally:
        for handle in handles:
            handle.remove()
    assert [calls.count(id(m)) for m in modules] == [3, 3, 2, 2]
    out.hidden.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    for module in modules:
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    restored = template.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.recurrent_iteration_schedule.active_iterations == 3
    with torch.inference_mode():
        torch.testing.assert_close(
            restored(LayerState(x)).hidden, model(LayerState(x)).hidden
        )


def test_full_context_encoder_and_masks_preserve_valid_sites():
    attention = _self_attention(4, 3)
    model = (
        _config(width=4, steps=2, block_config=_encoder_block(4, attention))
        .build()
        .eval()
    )
    mask = torch.tensor([[False, False, True], [False, False, False]])
    x = torch.randn(2, 3, 4, requires_grad=True)
    out = model(AttentionLayerState(x, key_padding_mask=mask))
    assert torch.isfinite(out.hidden).all()
    assert out.hidden[0, 2].count_nonzero() == 0
    out.hidden.square().mean().backward()
    assert x.grad[0, 2].count_nonzero() == 0
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    changed = x.detach().clone()
    changed[0, 2] = 1000.0
    with torch.inference_mode():
        other = model(AttentionLayerState(changed, key_padding_mask=mask))
    torch.testing.assert_close(other.hidden, out.hidden)


def test_shared_depth_handoff_carries_both_levels_and_preserves_dtype():
    model = (
        _config(
            width=4,
            steps=2,
            initial_iterations=1,
            gradient_transition_count=1,
            smooth_iteration_growth_flag=True,
            forward_calls_before_iteration_increment=4,
        )
        .build()
        .bfloat16()
        .eval()
    )
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    out = model(LayerState(x))
    assert out.hidden.isfinite().all() and out.hidden.dtype == x.dtype
    out.hidden.float().sum().backward()
    for predictor in (model.step.lower_predictor, model.step.upper_predictor):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in predictor.parameters()
        )


def test_failed_upper_sweep_rolls_back_caller_schedule_buffers_and_rng():
    model = _config(
        steps=2,
        initial_iterations=1,
        upper_block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.randn(2, 3, 1)
    state = LayerState(x)
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert state.hidden is x and state.loss is None
    assert torch.equal(rng, torch.get_rng_state())
    assert model.step.upper_block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 1
    model.step.upper_block_model.cfg.fail_on_transition_step = None
    assert model(state).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 2


@pytest.mark.parametrize(
    "options,message",
    [
        ({"lower_feedforward_weight": True}, "lower_feedforward_weight"),
        ({"lower_feedforward_weight": 0.9}, "feedback_weight"),
        ({"upper_feedforward_weight": 1.1}, "upper_feedforward_weight"),
        ({"feedback_weight": -0.001}, "feedback_weight"),
        ({"lower_step_size": float("nan")}, "lower_step_size"),
        ({"upper_step_size": -0.1}, "upper_step_size"),
        ({"max_level_elements": 0}, "max_level_elements"),
        ({"lower_predictor_config": object()}, "lower_predictor_config"),
        ({"upper_predictor_config": object()}, "upper_predictor_config"),
        ({"upper_block_config": object()}, "upper_block_config"),
        ({"reinject_original_hidden_flag": True}, "reinject_original_hidden_flag"),
    ],
)
def test_invalid_controls_fail_before_allocating_roles(options, message):
    rng = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=message):
        _config(**options).build()
    assert torch.equal(rng, torch.get_rng_state())


def test_reject_unsafe_shapes_budgets_and_future_visibility_before_the_first_sweep():
    with pytest.raises(ValueError, match="max_level_elements"):
        _config(width=10**8).build()
    attention = _self_attention(4, 3)
    attention.causal_attention_mask_flag = True
    with pytest.raises(ValueError, match="causal"):
        _config(width=4, upper_block_config=_encoder_block(4, attention)).build()
    model = _config(max_level_elements=3).build()
    with pytest.raises(ValueError, match="max_level_elements"):
        model(LayerState(torch.ones(1, 4, 1)))
    mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
    with pytest.raises(ValueError, match="causal"):
        model(AttentionLayerState(torch.ones(1, 3, 1), attention_mask=mask))
    assert not model.block_model.calls


@pytest.mark.parametrize("detached", [False, True])
def test_invalid_predictor_fails_with_local_derivative_context(detached):
    model = _scalar()

    def constant(module, args, out):
        return torch.zeros_like(out, requires_grad=not detached)

    with (
        model.step.lower_predictor.register_forward_hook(constant),
        pytest.raises(ValueError, match="predictor"),
    ):
        model(LayerState(torch.ones(2, 1, dtype=torch.double)))
