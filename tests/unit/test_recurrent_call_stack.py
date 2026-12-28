"""Suspended calls, independently returnable frames and supervised operations."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState
from emperor.layers import (
    AttentionResidualConfig,
    CallStackLayerState,
    CallStackRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentCompressionConfig,
)
from emperor.linears import LinearLayerConfig
from support.hierarchical_embedding import adaptive_stack, embedding_config, moe_config
from support.layers import linear_stack_config
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig

POP, KEEP, PUSH, STOP = range(4)


def _config(width=1, steps=6, **options):
    return replace(
        CallStackRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
        ),
        **options,
    )


def _identity(**options):
    model = _config(**options).build().double()
    with torch.no_grad():
        model.step.frame.model.weight_params.fill_(1)
        model.step.frame.model.bias_params.zero_()
        model.step.controller.model.weight_params.zero_()
        model.step.controller.model.bias_params.zero_()
    return model


def _capture(model, state):
    history = []
    with model.step.register_forward_hook(lambda _, args, out: history.append(out)):
        result = model(state)
    return result, history


def test_suspended_frames_appear_intact_with_different_depths_and_early_stop():
    model = _identity(steps=7)
    x = torch.tensor([[2.0], [5.0]], dtype=torch.double, requires_grad=True)
    caller_loss = x.new_tensor(1.0, requires_grad=True)
    hints = torch.tensor(
        [[PUSH, PUSH, KEEP, POP, POP, STOP, -1], [POP, PUSH, POP, STOP, -1, -1, -1]]
    )
    source = CallStackLayerState(x, loss=caller_loss, action_hints=hints)
    result, history = _capture(model, source)
    assert result is source and result.action_hints is hints
    assert len(history) == len(model.block_model.calls) == 6
    assert [s.stack.depth.tolist() for s in history] == [
        [1, 0],
        [2, 1],
        [2, 0],
        [1, 0],
        [0, 0],
        [0, 0],
    ]
    assert [s.stack.top[:, 0].tolist() for s in history] == [
        [2, 0],
        [4, 5],
        [4, 0],
        [2, 0],
        [0, 0],
        [0, 0],
    ]
    # Fourth operation pops the child's frame, leaving parent 2 and child result 6.
    # The next processor call uses 2 (fixed) + 2 (parent) + 6 (child return).
    assert [call.hidden[0, 0].item() for call in model.block_model.calls] == [
        2,
        4,
        6,
        6,
        10,
        12,
    ]
    assert history[3].stack.returned[0, 0].item() == 6
    assert result.stack.steps.tolist() == [6, 4]
    assert result.stack.underflow.tolist() == [False, True]
    assert result.stack.complete.all() and not result.stack.capped.any()
    assert result.stack.action.tolist() == [STOP, STOP]
    assert result.stack.logits.shape == (2, 4)
    torch.testing.assert_close(result.hidden, x.new_tensor([[12.0], [15.0]]))
    torch.testing.assert_close(result.loss, caller_loss + 1.5 + 6 * math.log(4))
    assert torch.autograd.grad(result.loss, caller_loss, retain_graph=True)[0] == 1
    result.loss.backward(retain_graph=True)
    assert model.step.controller.model.weight_params.grad.abs().sum() > 0
    derivative = torch.autograd.grad(result.hidden[0, 0], x)[0]
    torch.testing.assert_close(derivative, x.new_tensor([[6.0], [0.0]]))


def test_parent_and_child_have_separate_derivatives_and_public_table_writes():
    model = _identity(steps=5, actuator_config=LinearLayerConfig(bias_flag=False))
    with torch.no_grad():
        model.step.actuator.model.weight_params.fill_(2)
    x = torch.tensor([[[2.0], [3.0]]], dtype=torch.double, requires_grad=True)
    hints = torch.tensor([[PUSH, PUSH, POP, POP, STOP]])
    writes = torch.zeros(1, 5, 2, dtype=torch.bool)
    writes[0, 2, 0] = True
    writes[0, 4, 1] = True
    state = CallStackLayerState(x, action_hints=hints, write_mask=writes)
    frames = []
    with model.step.frame.register_forward_hook(
        lambda m, args, out: frames.append(out)
    ):
        result, history = _capture(model, state)
    # Parent is first frame 2, independent of the child's saved value 4.
    parent = history[2].stack.top[0, 0, 0]
    ga, gb = torch.autograd.grad(parent, frames[:2], retain_graph=True)
    torch.testing.assert_close(ga, x.new_tensor([[[1.0], [0.0]]]))
    assert gb.count_nonzero() == 0
    torch.testing.assert_close(history[2].stack.top, x)
    # With a doubled return: x, 2x, 3x, 8x, 17x. Only the scheduled
    # first token's child result and the second token's root result survive.
    torch.testing.assert_close(result.hidden, x.new_tensor([[[6.0], [51.0]]]))
    result.hidden.sum().backward()
    assert model.step.actuator.model.weight_params.grad.abs().sum() > 0
    assert model.step.frame.model.weight_params.grad.abs().sum() > 0
    torch.testing.assert_close(x.grad, x.new_tensor([[[3.0], [17.0]]]))


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("batch_first", [False, True])
def test_masked_node_frames_and_graph_frames_respect_padding_and_layout(
    pooled, batch_first
):
    model = _identity(steps=2, pooled_frames_flag=pooled)
    data = torch.tensor([[[-7], [-2], [999]], [[6], [2], [19]]], dtype=torch.double)
    padding = torch.tensor([[False, False, True], [True, True, True]])
    x = (data if batch_first else data.transpose(0, 1)).requires_grad_()
    state = CallStackLayerState(
        x,
        key_padding_mask=padding,
        action_hints=torch.tensor([[PUSH, KEEP], [PUSH, KEEP]]),
    )
    with RecurrentSlotLayout.bind(3, batch_first=batch_first):
        result, states = _capture(model, state)
    public = result.hidden if batch_first else result.hidden.transpose(0, 1)
    assert result.key_padding_mask is padding and public[padding].count_nonzero() == 0
    expected = [-9.0, -4.0] if pooled else [-14.0, -4.0]
    torch.testing.assert_close(public[0, :2, 0], x.new_tensor(expected))
    assert states[0].stack.top.shape == ((2, 1) if pooled else (2, 3, 1))
    assert result.stack.steps.tolist() == [2, 0]
    assert result.stack.complete.tolist() == [False, True]
    assert result.stack.capped.tolist() == [True, False]
    public.sum().backward()
    grad = x.grad if batch_first else x.grad.transpose(0, 1)
    assert grad[padding].count_nonzero() == 0


def test_keep_cannot_use_an_unrestricted_previous_output_and_a_new_call_resets():
    model = _identity(steps=3)
    with torch.no_grad():
        model.block_model.scale.fill_(3)
        model.step.controller.model.bias_params[KEEP] = 9
    x = torch.tensor([[2.0]], dtype=torch.double)
    first = model(
        CallStackLayerState(x, action_hints=torch.tensor([[PUSH, PUSH, KEEP]]))
    )
    assert first.stack.depth.item() == 2
    first.hidden, first.action_hints = x, None
    result = model.eval()(first)
    assert result.stack.depth.item() == 0 and result.stack.capped.item()
    assert [c.hidden.item() for c in model.block_model.calls[-3:]] == [2, 2, 2]
    torch.testing.assert_close(result.hidden, x * 3)


def test_supervised_hints_are_private_and_can_supervise_without_forcing():
    model = _identity(steps=2, teacher_forcing_probability=0.0)
    with torch.no_grad():
        model.step.controller.model.bias_params[KEEP] = 2
    hints = torch.tensor([[PUSH, STOP]])
    x = torch.tensor([[1.0]], dtype=torch.double)
    source = CallStackLayerState(x, action_hints=hints)
    result = model(source)
    assert result.stack.depth.item() == 0 and result.stack.capped.item()
    assert result.stack.action.item() == KEEP
    assert all(
        getattr(s, "action_hints", None) is None for s in model.block_model.calls
    )
    torch.testing.assert_close(
        result.loss, x.new_tensor(0.5 + 2 * math.log(3 + math.exp(2)))
    )
    with pytest.raises(ValueError, match="action_hints|training"):
        model.eval()(CallStackLayerState(x, action_hints=hints))
    with torch.no_grad():
        model.step.controller.model.bias_params[STOP] = 4
    free = model(CallStackLayerState(x))
    assert free.stack.complete.item() and free.stack.steps.item() == 1


def test_forced_overflow_fails_atomically_and_prediction_uses_a_legal_fallback():
    model = _identity(steps=3, max_stack_depth=1)
    x = torch.tensor([[1.0], [2.0]], dtype=torch.double)
    inputs = CallStackLayerState(
        x, action_hints=torch.tensor([[PUSH, PUSH, -1], [KEEP, KEEP, KEEP]])
    )
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="overflow|max_stack_depth"):
        model(inputs)
    assert inputs.stack is None and inputs.hidden is x
    assert torch.equal(before, torch.get_rng_state())
    with torch.no_grad():
        model.step.controller.model.bias_params.copy_(x.new_tensor([0, 1, 3, 2]))
    result, history = _capture(model.eval(), CallStackLayerState(x))
    assert [s.stack.action.tolist() for s in history] == [
        [PUSH, PUSH],
        [KEEP, KEEP],
        [KEEP, KEEP],
    ]
    assert result.stack.blocked_push.all() and result.stack.capped.all()
    assert result.stack.depth.tolist() == [1, 1]
    torch.testing.assert_close(result.hidden, x * 2)


def test_gradient_boundary_detaches_suspended_frames_and_child_result():
    model = _identity(steps=4, gradient_transition_count=1, action_loss_weight=0.0)
    x = torch.tensor([[2.0]], dtype=torch.double, requires_grad=True)
    caller_loss = x.new_tensor(0.5, requires_grad=True)
    result = model(
        CallStackLayerState(
            x, loss=caller_loss, action_hints=torch.tensor([[PUSH, PUSH, POP, KEEP]])
        )
    )
    assert model.block_model.grad_modes == [False, False, False, True]
    assert result.hidden.item() == 10 and result.loss.item() == 1.5
    assert torch.autograd.grad(result.loss, caller_loss)[0].item() == 1
    result.hidden.sum().backward()
    assert x.grad.item() == 1 and model.block_model.scale.grad.item() == 10
    grad = model.step.frame.model.weight_params.grad
    assert grad is None or grad.abs().sum() == 0


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("expert", [False, True])
def test_shared_processing_stack_and_controller_receive_their_own_gradients(
    adaptive, expert
):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1005)
        if expert:
            block = moe_config(32, 32, adaptive=adaptive)
        else:
            block = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
        template = _config(
            width=32,
            steps=4,
            initial_iterations=3,
            block_config=block,
            controller_config=linear_stack_config(32),
            frame_config=LinearLayerConfig(bias_flag=False),
        )
        original = deepcopy(template)
        model = template.build()
        x = torch.randn(2, 3, 32, requires_grad=True)
    assert original == template
    hints = torch.tensor([[PUSH, POP, STOP, -1], [PUSH, KEEP, POP, STOP]])
    result, history = _capture(model, CallStackLayerState(x, action_hints=hints))
    assert len(history) == 3 and result.stack.steps.tolist() == [3, 3]
    assert result.stack.complete.tolist() == [True, False]
    assert result.stack.capped.tolist() == [False, True]
    (result.hidden.square().mean() + result.loss).backward()
    for role in (model.block_model, model.step.controller, model.step.frame):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in role.parameters()
        )
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    resumed = template.build().eval()
    resumed.load_state_dict(model.state_dict(), strict=True)
    assert resumed.recurrent_iteration_schedule.active_iterations == 4
    torch.testing.assert_close(
        resumed(LayerState(x)).hidden, model.eval()(LayerState(x)).hidden
    )


def test_processor_attention_gets_only_relevant_sites_and_preserves_padding():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(692)
        block = embedding_config(dim=8, max_bytes=4).encoder_config.encoder_stack_config
        model = _config(width=8, steps=2, block_config=block).build().eval()
        x = torch.randn(1, 4, 8, requires_grad=True)
    with torch.no_grad():
        model.step.controller.model.weight_params.zero_()
        model.step.controller.model.bias_params[KEEP] = 5
    mask = torch.tensor([[False, False, True, True]])
    actual = model(CallStackLayerState(x, key_padding_mask=mask))
    short = model(CallStackLayerState(x[:, :2]))
    torch.testing.assert_close(actual.hidden[:, :2], short.hidden)
    torch.testing.assert_close(actual.stack.logits, short.stack.logits)
    actual.hidden.square().sum().backward()
    assert x.grad[mask].count_nonzero() == 0


def test_failed_processor_reverts_random_draws_buffers_progress_and_stack():
    cfg = _config(
        steps=3,
        initial_iterations=2,
        teacher_forcing_probability=0.5,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    )
    model = cfg.build()
    with torch.no_grad():
        model.step.controller.model.weight_params.zero_()
        model.step.controller.model.bias_params[KEEP] = 10
    x = torch.randn(3, 1)
    state = CallStackLayerState(x, action_hints=torch.tensor([[PUSH, KEEP, POP]] * 3))
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert state.hidden is x and state.stack is None
    assert torch.equal(before, torch.get_rng_state())
    assert model.block_model.transition_step.item() == 0
    assert model.recurrent_iteration_schedule.active_iterations == 2
    model.block_model.cfg.fail_on_transition_step = None
    assert model(state).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 3


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_stack_depth": 0}, "max_stack_depth"),
        ({"max_stack_depth": True}, "max_stack_depth"),
        ({"max_stack_depth": 1000000000}, "max_stack_elements"),
        ({"teacher_forcing_probability": -0.1}, "teacher_forcing_probability"),
        ({"teacher_forcing_probability": 1.1}, "teacher_forcing_probability"),
        ({"action_loss_weight": float("inf")}, "action_loss_weight"),
        ({"action_loss_weight": -1.0}, "action_loss_weight"),
        ({"pooled_frames_flag": 1}, "pooled_frames_flag"),
        ({"actuator_config": "linear"}, "actuator_config|projection"),
        (
            {"compression_config": RecurrentCompressionConfig(max_slots=2)},
            "compression",
        ),
        (
            {
                "residual_config": AttentionResidualConfig(
                    block_size=1, rms_norm_epsilon=1e-6
                )
            },
            "residual",
        ),
    ],
)
def test_invalid_controller_configuration_precedes_parameter_draws(options, message):
    before = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=message):
        _config(**options).build()
    assert torch.equal(before, torch.get_rng_state())


def test_dense_bounds_invalid_traces_and_causal_masks_fail_before_processor():
    model = _identity(steps=2, max_stack_elements=100)
    x = torch.ones(2, 3, 1, dtype=torch.double)
    with pytest.raises(ValueError, match="max_stack_elements"):
        model(CallStackLayerState(x))
    x = x[:1]
    for labels in [
        torch.tensor([[2.0, 0.0]]),
        torch.tensor([[1, 4]]),
        torch.tensor([[2]]),
    ]:
        with pytest.raises((TypeError, ValueError), match="action_hints"):
            model(CallStackLayerState(x, action_hints=labels))
    with pytest.raises((TypeError, ValueError), match="write_mask"):
        model(CallStackLayerState(x, write_mask=torch.ones(1, 2, dtype=torch.bool)))
    with pytest.raises(ValueError, match="causal"):
        model(
            AttentionLayerState(
                x, attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1)
            )
        )
    assert not model.block_model.calls
