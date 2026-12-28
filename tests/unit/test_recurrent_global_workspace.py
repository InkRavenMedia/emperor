"""Specialist isolation and the two directions of shared workspace attention."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import AttentionLayerState, MixerAttentionConfig
from emperor.halting import AdaptiveComputationTimeConfig, HaltingHiddenStateModeOptions
from emperor.layers import (
    AdditiveResidualConfig,
    GlobalWorkspaceRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    ParallelGateConfig,
)
from emperor.transformer import TransformerEncoderLayerState
from support.hierarchical_embedding import adaptive_stack, embedding_config, moe_config
from support.layers import (
    _set_affine_parameters,
    linear_stack_config,
    weighted_memory_config,
)
from support.recurrent import FailingStochasticStateBlockConfig, RecordingBlockConfig


def _config(width=1, steps=1, **options):
    template = GlobalWorkspaceRecurrentConfig(
        input_dim=width,
        output_dim=width,
        initial_iterations=steps,
        max_steps=steps,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=RecordingBlockConfig(),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        workspace_slots=1,
        gated_workspace_flag=False,
        write_config=linear_stack_config(width),
        read_config=linear_stack_config(width),
    )
    return replace(template, **options)


def _set_role(role, scale):
    width = role.model.cfg.input_dim
    _set_affine_parameters(
        role.model, torch.eye(width, dtype=torch.float64) * scale, None
    )


def _simple(**options):
    model = _config(**options).build().double().eval()
    step = model.step
    with torch.no_grad():
        step.initial_slots.fill_(2)
    _set_role(step.write_query_model, 0)
    for role in (
        step.write_key_model,
        step.write_value_model,
        step.read_query_model,
        step.read_key_model,
        step.read_value_model,
    ):
        _set_role(role, 1)
    return model


def _forward_with_slots(model, state):
    updates = []
    with model.step.register_forward_hook(
        lambda _, args, out: updates.append(out.slots)
    ):
        result = model(state)
    return result, updates


def test_equal_competition_and_residual_broadcast_precede_private_update():
    model = _simple()
    with torch.no_grad():
        model.block_model.scale.fill_(3)
    x = torch.tensor([[[2.0], [6.0]]], dtype=torch.float64, requires_grad=True)
    loss = x.new_tensor(0.5)
    state = LayerState(x, loss=loss)
    result, slots = _forward_with_slots(model, state)
    assert result is state and len(slots) == 1
    torch.testing.assert_close(slots[0], x.new_tensor([[[4.0]]]))
    torch.testing.assert_close(result.hidden, x.new_tensor([[[18.0], [30.0]]]))
    torch.testing.assert_close(result.loss, x.new_tensor(0.75))
    grad = torch.autograd.grad(result.hidden[0, 1, 0], x)[0]
    torch.testing.assert_close(grad, x.new_tensor([[[1.5], [4.5]]]))


@pytest.mark.parametrize("top_k, written", [(None, 5.0), (2, 5.0), (1, 4.5)])
def test_hard_competition_keeps_the_winners_original_soft_mass(top_k, written):
    model = _simple(top_k=top_k)
    _set_role(model.step.write_query_model, math.log(3) / 8)
    x = torch.tensor([[[2.0], [6.0]]], dtype=torch.float64)
    result, slots = _forward_with_slots(model, LayerState(x))
    # The logit difference is ln(3), so the second writer has 3/4 of the mass.
    torch.testing.assert_close(slots[0], x.new_tensor([[[written]]]))
    torch.testing.assert_close(result.hidden, x + written)


def test_reverse_attention_normalizes_over_updated_slots_with_scaled_dot_products():
    model = _simple(width=2, workspace_slots=2)
    _set_role(model.step.write_query_model, 1)
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], dtype=torch.float64)
    with torch.no_grad():
        model.step.initial_slots.copy_(torch.eye(2) * math.sqrt(2) * math.log(2))
    result, slots = _forward_with_slots(model, LayerState(x))
    expected_slots = x.new_tensor([[[0.5, 0.25], [0.25, 0.5]]])
    torch.testing.assert_close(slots[0], expected_slots)
    mass = 1 / (1 + math.exp(-0.25 / math.sqrt(2)))
    high, low = 0.25 + 0.25 * mass, 0.5 - 0.25 * mass
    expected_read = x.new_tensor([[[high, low], [low, high], [0.375, 0.375]]])
    torch.testing.assert_close(result.hidden, x + expected_read)


def test_gates_depend_on_pooled_relu_and_prior_slots_with_gradients_through_time():
    model = _simple(
        steps=2,
        gated_workspace_flag=True,
        gate_projection_config=linear_stack_config(1),
    )
    step = model.step
    _set_role(step.gate_input_model, 1)
    _set_role(step.input_gate_model, -0.5)
    _set_role(step.forget_gate_model, 0.25)
    x = torch.tensor([[[-2.0], [3.0]]], dtype=torch.float64, requires_grad=True)
    result, slots = _forward_with_slots(model, LayerState(x))
    reference = x.detach().clone().requires_grad_()
    initial = reference.new_tensor(2.0, requires_grad=True)
    private, memory = reference, initial
    for tick in range(2):
        pooled = private.relu().mean() + memory.tanh()
        memory = (-0.5 * pooled).sigmoid() * private.mean().tanh() + (
            0.25 * pooled
        ).sigmoid() * memory
        torch.testing.assert_close(slots[tick].squeeze(), memory)
        private = private + memory
    torch.testing.assert_close(result.hidden, private)
    actual = torch.autograd.grad(result.hidden.sum(), (x, step.initial_slots))
    expected = torch.autograd.grad(private.sum(), (reference, initial))
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1].squeeze(), expected[1])


@pytest.mark.parametrize("floating_mask", [False, True])
def test_masked_writers_are_excluded_from_all_paths_and_empty_rows_hold_memory(
    floating_mask,
):
    model = _simple(
        steps=2,
        gated_workspace_flag=True,
        gate_projection_config=linear_stack_config(1),
    )
    step = model.step
    for role in (step.gate_input_model, step.input_gate_model, step.forget_gate_model):
        _set_role(role, 1)
    x = torch.tensor(
        [[[2.0], [6.0], [1e9]], [[-8.0], [-1.0], [17.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([[False, False, True], [True, True, True]])
    if floating_mask:
        mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill(mask, -torch.inf)
    before = step.initial_slots.detach().clone()
    state = AttentionLayerState(x, key_padding_mask=mask)
    result, slots = _forward_with_slots(model, state)
    assert result.key_padding_mask is mask and torch.isfinite(result.hidden).all()
    reference = model(LayerState(x[:1, :2])).hidden
    torch.testing.assert_close(result.hidden[:1, :2], reference)
    torch.testing.assert_close(result.hidden[0, 2], x[0, 2])
    torch.testing.assert_close(result.hidden[1], x[1])
    for memory in slots:
        torch.testing.assert_close(memory[1], before)
    grad = torch.autograd.grad(result.hidden[0, 0].sum(), x)[0]
    assert grad[0, 2].count_nonzero() == grad[1].count_nonzero() == 0
    torch.testing.assert_close(step.initial_slots, before)


@pytest.mark.parametrize("processor", ["custom", "attention", "mixer"])
def test_no_information_can_bypass_the_workspace_across_private_updates(processor):
    sequence = processor != "custom"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        block = (
            embedding_config(dim=8).encoder_config.encoder_stack_config
            if sequence
            else RecordingBlockConfig()
        )
        if processor == "mixer":
            block.layer_config.layer_model_config.attention_config = (
                MixerAttentionConfig(
                    embedding_dim=8,
                    sequence_length=3,
                    batch_first_flag=True,
                    mixing_model_config=linear_stack_config(3),
                )
            )
        model = _simple(steps=3, width=8, workspace_slots=2, block_config=block)
        x = torch.randn(2, 3, 8, dtype=torch.float64)
    state = TransformerEncoderLayerState if sequence else LayerState
    altered = x.clone()
    altered[0, 0, 0] += 5
    before = model(state(x)).hidden
    after = model(state(altered)).hidden
    assert not torch.equal(before[0, 1], after[0, 1])
    torch.testing.assert_close(before[1], after[1])
    _set_role(model.step.read_value_model, 0)
    before = model(state(x)).hidden
    after = model(state(altered)).hidden
    assert not torch.equal(before[0, 0], after[0, 0])
    torch.testing.assert_close(before[0, 1:], after[0, 1:], rtol=0, atol=0)


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("expert", [False, True])
def test_selected_processor_and_all_untied_roles_execute_and_restore(adaptive, expert):
    projection = adaptive_stack(32, 32) if adaptive else linear_stack_config(32)
    processor = moe_config(32, 32, adaptive=adaptive) if expert else projection
    cfg = _config(
        width=32,
        steps=2,
        block_config=processor,
        workspace_slots=3,
        write_config=projection,
        read_config=projection,
        gated_workspace_flag=True,
        gate_projection_config=projection,
    )
    original = deepcopy(cfg)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = cfg.build().eval()
        x = torch.randn(2, 4, 32).transpose(0, 1).requires_grad_()
    roles = [
        module
        for name, module in model.step.named_children()
        if name.endswith("_model") and name != "block_model"
    ]
    assert len(roles) == 9
    assert len({id(role.model) for role in roles}) == 9
    assert len({id(next(role.parameters())) for role in roles}) == 9
    assert model.step.initial_slots.unique(dim=0).shape[0] == 3
    calls = []
    with model.block_model.register_forward_hook(lambda *_: calls.append(1)):
        output = model(LayerState(x)).hidden
    assert len(calls) == 2 and output.shape == x.shape
    output.square().sum().backward()
    for module in (model.block_model, *roles):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(g.isfinite().all() for g in gradients)
        assert any(g.count_nonzero() for g in gradients)
    if adaptive:
        bias_model = model.step.write_value_model.model.layers[
            0
        ].model.adaptive_behaviour.bias_model
        assert any(
            p.grad is not None and p.grad.count_nonzero()
            for p in bias_model.parameters()
        )
    assert cfg == original
    restored = cfg.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(LayerState(x)).hidden, output)


@pytest.mark.parametrize("branched", [False, True])
def test_smooth_handoff_preserves_workspace_and_detaches_only_at_gradient_boundary(
    branched,
):
    controls = (
        {"gradient_transition_count": 1}
        if branched
        else {"no_gradient_transition_count": 0}
    )
    model = _simple(
        steps=2,
        initial_iterations=1,
        forward_calls_before_iteration_increment=4,
        smooth_iteration_growth_flag=True,
        gated_workspace_flag=True,
        gate_projection_config=linear_stack_config(1),
        **controls,
    )
    model.recurrent_iteration_schedule.forward_call_progress.fill_(4)
    _set_role(model.step.input_gate_model, 0)
    _set_role(model.step.forget_gate_model, 0)
    x = torch.tensor([[2.0], [6.0]], dtype=torch.float64, requires_grad=True)
    output = model(LayerState(x)).hidden
    reference_x = x.detach().clone().requires_grad_()
    initial = x.new_tensor(2.0, requires_grad=True)
    first_slots = 0.5 * (reference_x.tanh() + initial)
    first = reference_x + first_slots
    target, memory = (
        (first.detach(), first_slots.detach()) if branched else (first, first_slots)
    )
    second = target + 0.5 * (target.tanh() + memory)
    expected = (first + second) / 2
    torch.testing.assert_close(output, expected)
    actual = torch.autograd.grad(output.sum(), (x, model.step.initial_slots))
    expected_grad = torch.autograd.grad(expected.sum(), (reference_x, initial))
    torch.testing.assert_close(actual[0], expected_grad[0])
    torch.testing.assert_close(actual[1].squeeze(), expected_grad[1])


def test_failure_restores_context_progress_buffers_and_random_state():
    model = _config(
        steps=3,
        initial_iterations=2,
        block_config=FailingStochasticStateBlockConfig(fail_on_transition_step=2),
    ).build()
    x = torch.tensor([[[2.0], [4.0]]])
    state = LayerState(x)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="target transition failed"):
        model(state)
    assert state.hidden is x and state.loss is None
    assert model.block_model.transition_step.item() == 0
    assert torch.equal(torch.get_rng_state(), before)
    assert model.recurrent_iteration_schedule.active_iterations == 2
    model.block_model.cfg.fail_on_transition_step = None
    assert model(state).hidden.isfinite().all()
    assert model.recurrent_iteration_schedule.active_iterations == 3


def test_sequence_first_private_axis_uses_batch_first_padding():
    model = _simple()
    x = torch.tensor(
        [[[2.0], [6.0], [1e4]], [[1.0], [5.0], [9.0]]], dtype=torch.float64
    )
    padding = torch.tensor([[False, False, True], [False, False, False]])
    with RecurrentSlotLayout.bind(3, batch_first=False):
        state = AttentionLayerState(x.transpose(0, 1), key_padding_mask=padding)
        result, slots = _forward_with_slots(model, state)
    torch.testing.assert_close(slots[0], x.new_tensor([[[4.0]], [[5.0]]]))
    torch.testing.assert_close(
        result.hidden.transpose(0, 1),
        x.new_tensor([[[6.0], [10.0], [1e4]], [[6.0], [10.0], [14.0]]]),
    )


def test_private_attention_uses_one_bounded_batch_and_keeps_outer_shape_limits():
    block = embedding_config(
        dim=8, max_bytes=2, max_batch=2
    ).encoder_config.encoder_stack_config
    before = deepcopy(block)
    model = _config(width=8, block_config=block).build().eval()
    calls = []
    with model.block_model.register_forward_pre_hook(
        lambda _, args: calls.append(args[0].hidden.shape)
    ):
        model(TransformerEncoderLayerState(torch.randn(2, 3, 8)))
    assert calls == [(6, 1, 8)]
    assert block == before == model.cfg.block_config
    with pytest.raises(ValueError, match="batch_size"):
        model(TransformerEncoderLayerState(torch.randn(3, 1, 8)))
    with pytest.raises(ValueError, match="sequence_length"):
        model(TransformerEncoderLayerState(torch.randn(1, 4, 8)))


def test_default_projections_are_differentiable_and_repeatable_in_bfloat16():
    cfg = _config(
        width=8,
        steps=2,
        workspace_slots=3,
        write_config=None,
        read_config=None,
        gated_workspace_flag=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(900)
        model = cfg.build().bfloat16().eval()
        x = torch.randn(4, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    first = model(LayerState(x)).hidden
    assert first.dtype == x.dtype
    second = model(LayerState(x)).hidden
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    first.float().square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert model.step.initial_slots.grad.abs().sum() > 0


def test_complete_padding_preserves_state_and_skips_empty_processor_batch():
    model = _simple(steps=2)
    x = torch.ones(3, 2, 1, dtype=torch.float64, requires_grad=True)
    result, slots = _forward_with_slots(
        model,
        AttentionLayerState(x, key_padding_mask=torch.ones(3, 2, dtype=torch.bool)),
    )
    assert not model.block_model.calls
    assert result.loss is None
    torch.testing.assert_close(result.hidden, x)
    torch.testing.assert_close(
        torch.autograd.grad(result.hidden.sum(), x)[0], torch.ones_like(x)
    )
    for state in slots:
        torch.testing.assert_close(state, x.new_full((3, 1, 1), 2))


def test_gate_memory_residual_and_halting_observe_one_private_update_each():
    halting = AdaptiveComputationTimeConfig(
        halting_gate_config=linear_stack_config(8, output_dim=1, bias_flag=True),
        ponder_cost_weight=0.0,
        threshold=0.999,
        min_steps=1,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    cfg = _config(
        width=8,
        steps=3,
        halting_config=halting,
        gate_config=ParallelGateConfig(model_config=linear_stack_config(8)),
        residual_config=AdditiveResidualConfig(),
        memory_config=weighted_memory_config(8),
    )
    model = cfg.build().eval()
    gate = model.pipeline.halting.model.halting_gate_model
    _set_affine_parameters(gate, torch.zeros(8, 1), torch.tensor([20.0]))
    calls = []
    with model.pipeline.memory.model.register_forward_hook(lambda *_: calls.append(1)):
        output = model(LayerState(torch.ones(2, 3, 8))).hidden
    assert len(model.block_model.calls) == len(calls) == 1
    output.square().sum().backward()
    assert model.block_model.scale.grad is not None
    assert any(p.grad is not None for p in model.pipeline.memory.parameters())


def test_positive_expert_capacity_would_couple_specialists():
    with pytest.raises(ValueError, match="capacity_factor"):
        _config(width=8, block_config=moe_config(8, 8, capacity=0.5)).build()


def test_global_writes_reject_causal_visibility_before_a_private_call():
    model = _config().build()
    state = AttentionLayerState(
        torch.ones(1, 3, 1), attention_mask=torch.ones(3, 3, dtype=torch.bool).triu(1)
    )
    with pytest.raises(ValueError, match="causal"):
        model(state)
    assert not model.block_model.calls
    block = embedding_config(dim=8).encoder_config.encoder_stack_config
    block.layer_config.layer_model_config.attention_config.causal_attention_mask_flag = True
    with pytest.raises(ValueError, match="causal"):
        _config(width=8, block_config=block).build()


@pytest.mark.parametrize(
    "key, value",
    [
        ("workspace_slots", 0),
        ("workspace_slots", True),
        ("top_k", 0),
        ("top_k", 1.5),
        ("gated_workspace_flag", 1),
        ("read_config", "linear"),
        ("gate_projection_config", linear_stack_config(1)),
    ],
)
def test_invalid_workspace_options_are_rejected_before_sampling(key, value):
    before = torch.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=key):
        _config(**{key: value}).build()
    assert torch.equal(torch.get_rng_state(), before)
