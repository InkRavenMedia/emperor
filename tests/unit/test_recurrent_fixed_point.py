"""Numerical contracts for a bounded damped fixed-point solve."""

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    DampedFixedPointSolverConfig,
    FixedPointLayerState,
    FixedPointRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from models._projection_model import default_adaptive_projection
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig


def _config(*, width=2, steps=3, solver=None, block=None, **options):
    return FixedPointRecurrentConfig(
        input_dim=width,
        output_dim=width,
        max_steps=steps,
        initial_iterations=steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=4,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        initialization_standard_deviation=0.0,
        solver_config=DampedFixedPointSolverConfig(**(solver or {})),
        block_config=block or RecordingBlockConfig(),
        **options,
    )


def _model(*, scale=0.5, initial=0.0, **options):
    model = _config(**options).build().double()
    with torch.no_grad():
        model.step.initial_state.fill_(initial)
        model.block_model.scale.fill_(scale)
    return model


@pytest.mark.parametrize(
    "prefix, x_derivative, scale_coefficient",
    [(0, 1.75, 2.0), (1, 1.50, 2.0), (2, 1.0, 1.5)],
)
def test_three_steps_and_truncated_derivatives(prefix, x_derivative, scale_coefficient):
    # z0 = 0, z_{n+1} = 0.5 z_n + x. Each suffix treats its start as constant.
    model = _model(no_gradient_transition_count=prefix)
    x = torch.tensor([[2.0, -0.5]], dtype=torch.float64, requires_grad=True)
    output = model(FixedPointLayerState(hidden=x))
    for call, coefficient in zip(model.block_model.calls, (0, 1, 1.5), strict=True):
        torch.testing.assert_close(call.hidden, coefficient * x)
    assert model.block_model.grad_modes == [False] * prefix + [True] * (3 - prefix)
    torch.testing.assert_close(output.hidden, 1.75 * x)
    dx, da = torch.autograd.grad(output.hidden.sum(), (x, model.block_model.scale))
    torch.testing.assert_close(dx, torch.full_like(x, x_derivative))
    torch.testing.assert_close(da, scale_coefficient * x.sum())
    status = output.equilibrium
    assert status.iterations.tolist() == [3]
    assert status.converged.tolist() == [False]
    assert status.exhausted.tolist() == [False]
    assert status.residual.item() == pytest.approx(0.5 / (3.5 + 1e-8))
    assert not status.residual.requires_grad


def test_tiny_damped_move_does_not_establish_convergence():
    model = _model(
        steps=1,
        solver={"damping": 1e-6, "minimum_damping": 1e-9, "tolerance": 1e-3},
    ).eval()
    x = torch.full((1, 2), 2.0, dtype=torch.float64)
    result = model(FixedPointLayerState(hidden=x))
    torch.testing.assert_close(result.hidden, x * 1e-6)
    assert result.equilibrium.residual.item() == pytest.approx(2 / (2 + 1e-8))
    assert not result.equilibrium.converged.item()
    assert not result.equilibrium.exhausted.item()


@pytest.mark.parametrize("training", [False, True])
def test_each_example_keeps_its_own_final_value_residual_and_gradient(training):
    model = _model(steps=8, initial=1.0, solver={"tolerance": 0.15}).train(training)
    x = torch.tensor(
        [[0.49, 0.49], [2.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    result = model(FixedPointLayerState(hidden=x))
    status = result.equilibrium
    assert len(model.block_model.calls) == 3
    assert status.converged.tolist() == [True, True]
    assert status.iterations.tolist() == [1, 3]
    assert status.residual.tolist() == pytest.approx(
        [0.01 / (0.99 + 1e-8), 0.375 / (3.625 + 1e-8)]
    )
    expected = x.new_tensor([[0.99, 0.99], [3.625, 3.625]])
    torch.testing.assert_close(result.hidden, expected)
    dx = torch.autograd.grad(result.hidden.sum(), x)[0]
    torch.testing.assert_close(dx, x.new_tensor([[1, 1], [1.75, 1.75]]))


@pytest.mark.parametrize(
    "tokenwise, expected",
    [(True, 0.5 / (0.5 + 1e-8)), (False, 0.5 / (1.5 + 1e-8))],
)
def test_released_and_paper_residual_axes_differ(tokenwise, expected):
    model = _model(
        scale=0.0,
        initial=1.0,
        steps=1,
        solver={"tolerance": 0.5, "tokenwise_residual_flag": tokenwise},
    )
    hidden = torch.tensor([[[1.5, 1.5], [0.5, 0.5]]], dtype=torch.float64)
    status = model(FixedPointLayerState(hidden=hidden)).equilibrium
    assert status.residual.item() == pytest.approx(expected)
    assert status.converged.item() == (not tokenwise)


def test_equality_is_not_strict_convergence_and_zero_tolerance_forces_budget():
    # First residual is exactly 0.5. Second iteration reduces it to 0.2.
    model = _model(steps=4, solver={"tolerance": 0.5, "epsilon": 1.0})
    x = torch.ones(1, 2, dtype=torch.float64)
    result = model(FixedPointLayerState(hidden=x))
    assert result.equilibrium.iterations.item() == 2
    assert result.equilibrium.converged.item()
    fixed = _model(steps=4, scale=0, solver={"tolerance": 0.0})
    result = fixed(FixedPointLayerState(hidden=x))
    assert result.equilibrium.iterations.item() == 4
    assert not result.equilibrium.converged.item()


@pytest.mark.parametrize(
    "controls", [{"gradient_transition_count": 1}, {"no_gradient_transition_count": 3}]
)
def test_solver_waits_for_a_tracked_call_before_freezing(controls):
    model = _model(steps=4, scale=0, **controls)
    x = torch.ones(2, 2, dtype=torch.float64, requires_grad=True)
    result = model(FixedPointLayerState(hidden=x))
    assert model.block_model.grad_modes == [False, False, False, True]
    assert result.equilibrium.iterations.tolist() == [4, 4]
    assert result.equilibrium.converged.all()
    torch.testing.assert_close(
        torch.autograd.grad(result.hidden.sum(), x)[0], torch.ones_like(x)
    )


def test_decay_changes_only_the_next_step_and_zero_is_checked_after_the_move():
    # F(z, 0)=-z oscillates exactly until the next damping factor becomes 1/2.
    model = _model(
        steps=7,
        scale=-1.0,
        initial=1.0,
        solver={"patience": 1, "evaluation_decay": 0.5},
    ).eval()
    state = FixedPointLayerState(hidden=torch.zeros(1, 2, dtype=torch.float64))
    result = model(state)
    calls = [call.hidden[0, 0].item() for call in model.block_model.calls]
    assert calls == [1.0, -1.0, 1.0, 0.0]
    assert result.equilibrium.iterations.item() == 4
    assert result.equilibrium.converged.item()
    assert result.equilibrium.residual.item() == 0.0
    assert result.hidden.count_nonzero() == 0


@pytest.mark.parametrize("training, damping", [(True, 0.5), (False, 0.25)])
def test_mode_specific_decay_and_minimum_damping_are_distinct_from_convergence(
    training, damping
):
    model = _model(
        steps=2 if training else 7,
        scale=-1.0,
        initial=1.0,
        solver={
            "patience": 1,
            "training_decay": 0.5,
            "evaluation_decay": 0.25,
            "minimum_damping": 0.25,
        },
    ).train(training)
    result = model(FixedPointLayerState(hidden=torch.zeros(1, 2, dtype=torch.float64)))
    status = result.equilibrium
    assert status.iterations.item() == 2
    assert status.damping.item() == pytest.approx(damping)
    assert status.exhausted.item() == (not training)
    assert not status.converged.item()


def test_nonfinite_proposal_raises_and_restores_caller():
    model = _model(scale=float("nan"))
    x = torch.ones(1, 2, dtype=torch.float64)
    caller = FixedPointLayerState(hidden=x)
    with pytest.raises(FloatingPointError):
        model(caller)
    assert caller.hidden is x and caller.equilibrium is None
    with torch.no_grad():
        model.block_model.scale.zero_()
    assert model(caller).equilibrium.converged.item()


def test_padding_does_not_extend_solver_or_change_valid_tokens():
    model = _model(steps=8, initial=1, solver={"tolerance": 0.15}).eval()
    padding = torch.tensor([[False, True]])
    state = AttentionLayerState(
        hidden=torch.tensor([[[0.49, 0.49], [2, 2]]], dtype=torch.float64),
        key_padding_mask=padding,
    )
    result = model(state)
    assert result.key_padding_mask is padding
    assert len(model.block_model.calls) == 1
    torch.testing.assert_close(result.hidden[0, 0], state.hidden.new_full((2,), 0.99))


@pytest.mark.parametrize("adaptive", [False, True])
def test_bounded_unroll_uses_selected_stack_and_backpropagates(adaptive):
    block = linear_stack_config(32, bias_flag=True)
    if adaptive:
        block.layer_config.layer_model_config = default_adaptive_projection(
            hidden_dim=8, num_layers=2
        )
    model = _config(width=32, block=block, solver={"tolerance": 0.0}).build()
    x = torch.linspace(0.125, 1.25, 64).view(2, 32).requires_grad_()
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        output = model(LayerState(x)).hidden
    assert len(calls) == 3 and output.shape == x.shape
    output.square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    module = model.block_model.layers[0].model
    if adaptive:
        module = module.adaptive_behaviour.bias_model
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in module.parameters()
    )


def test_rejects_competing_halting_and_smooth_branching():
    halt = AdaptiveComputationTimeConfig(
        halting_gate_config=linear_stack_config(2, output_dim=1, bias_flag=True),
        threshold=0.999,
        ponder_cost_weight=0.0,
        min_steps=1,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    with pytest.raises(ValueError, match="(?i)halt|ACT|control"):
        _config(halting_config=halt).build()
    with pytest.raises(ValueError, match="(?i)smooth"):
        _config(
            smooth_iteration_growth_flag=True, no_gradient_transition_count=0
        ).build()


@pytest.mark.parametrize(
    "field, bad",
    [
        ("damping", 0.0),
        ("epsilon", 0.0),
        ("tolerance", -0.1),
        ("tolerance", float("nan")),
        ("patience", 0),
        ("training_decay", -1.0),
        ("evaluation_decay", float("inf")),
        ("minimum_damping", -0.1),
    ],
)
def test_invalid_solver_parameters_rejected_before_forward(field, bad):
    with pytest.raises((ValueError, TypeError), match=field):
        _config(solver={field: bad}).build()


def test_reject_causal_context_before_global_residual_can_leak_information():
    model = _model(initial=1.0, solver={"tolerance": 0.15}).eval()
    x = torch.tensor([[[0.49, 0.49], [2, 2]]], dtype=torch.float64)
    causal = torch.ones(2, 2, dtype=torch.bool).triu(diagonal=1)
    state = AttentionLayerState(hidden=x, attention_mask=causal)
    with pytest.raises(ValueError, match="causal"):
        model(state)
    assert state.hidden is x and not model.block_model.calls


def test_reject_random_or_buffer_mutating_probes_and_restore_everything():
    from support.recurrent import FailingStochasticStateBlockConfig

    model = _config(block=FailingStochasticStateBlockConfig()).build().eval()
    seed = torch.get_rng_state()
    x = torch.ones(1, 2)
    state = FixedPointLayerState(hidden=x)
    with pytest.raises(ValueError, match="repeatable"):
        model(state)
    assert state.hidden is x and state.equilibrium is None
    assert model.block_model.transition_step.item() == 0
    assert torch.equal(torch.get_rng_state(), seed)


def test_reject_history_dependent_outer_residual():
    from emperor.layers import AttentionResidualConfig

    with pytest.raises(ValueError, match="history"):
        _config(
            residual_config=AttentionResidualConfig(block_size=1, rms_norm_epsilon=1e-6)
        ).build()
