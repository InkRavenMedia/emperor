"""Small exact TreeQN backups, full branch expansion and readout gradients."""

from dataclasses import replace
from math import log

import pytest
import torch

from emperor.layers import (
    LatentTreeLayerState,
    LatentTreeRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerDecoderLayerState
from support.hierarchical_embedding import adaptive_stack, moe_config
from support.layers import linear_stack_config
from support.recurrent import RecordingBlockConfig


def config(width=2, **changes):
    return replace(
        LatentTreeRecurrentConfig(
            input_dim=width,
            output_dim=width,
            initial_iterations=1,
            max_steps=1,
            iteration_increment=1,
            forward_calls_before_iteration_increment=2,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            block_config=RecordingBlockConfig(),
            discount=0.5,
            backup_mix=0.5,
        ),
        **changes,
    )


def test_two_level_reference_reverses_greedy_and_routes_derivatives_to_both_siblings():
    model = config().build().double()
    rewards = (
        torch.tensor([[[1.0, 0.0]]], dtype=torch.double, requires_grad=True),
        torch.tensor(
            [[[0.0, 0.0], [2.0, 2.0]]], dtype=torch.double, requires_grad=True
        ),
    )
    values = (
        torch.ones(1, 2, dtype=torch.double, requires_grad=True),
        torch.tensor(
            [[0.0, 0.0, 4.0, 4.0 + 2 * log(3)]], dtype=torch.double, requires_grad=True
        ),
    )
    q = model.step.backup(rewards, values)
    expected = q.new_tensor([[1.25, 1.25 + 3 * log(3) / 16]])
    torch.testing.assert_close(q, expected)
    assert q.argmax().item() == 1 and rewards[0].argmax().item() == 0
    q.sum().backward()
    torch.testing.assert_close(rewards[0].grad, torch.ones_like(rewards[0]))
    torch.testing.assert_close(values[0].grad, q.new_full((1, 2), 0.25))
    low = 0.25 * (1 - 0.75 * log(3))
    high = 0.75 * (1 + 0.25 * log(3))
    torch.testing.assert_close(
        values[1].grad, q.new_tensor([[0.5, 0.5, low, high]]) / 8
    )
    torch.testing.assert_close(
        rewards[1].grad, q.new_tensor([[[0.5, 0.5], [low, high]]]) / 4
    )
    greedy = config(backup_mix=0.0).build().step.backup(rewards, values)
    torch.testing.assert_close(greedy, q.new_tensor([[1.5, 0.5]]))
    immediate = config(discount=0.0).build().step.backup(rewards, values)
    torch.testing.assert_close(immediate, rewards[0][:, 0])


def test_depth_one_successors_visible_to_caller_and_used_in_answer():
    model = (
        config(
            tree_depth=1, normalize_latents_flag=False, residual_transition_flag=False
        )
        .build()
        .double()
    )
    step = model.step
    with torch.no_grad():
        model.block_model.scale.zero_()
        for projection in (step.action, step.reward, step.value, step.readout):
            projection.model.weight_params.zero_()
            projection.model.bias_params.zero_()
        step.action.model.bias_params.copy_(
            torch.atanh(torch.tensor([0.5, 0.0, 0.0, 0.75], dtype=torch.double))
        )
        step.reward.model.bias_params.copy_(torch.tensor([1.0, 0.0]))
        step.value.model.weight_params.fill_(2.0)
        torch.nn.init.eye_(step.readout.model.weight_params)
    caller = LatentTreeLayerState(hidden=torch.ones(1, 2, dtype=torch.double))
    result = model(caller)
    assert caller is result and caller.action_values is not None
    q = caller.hidden.new_tensor([[1.5, 0.75]])
    torch.testing.assert_close(caller.action_values, q)
    torch.testing.assert_close(
        caller.hidden, q + q.softmax(-1) * q.new_tensor([0.5, 0.75])
    )
    assert len(model.block_model.calls) == 1


def test_each_parent_uses_the_same_processor_and_preserves_caller_loss_once():
    model = config(max_steps=2, initial_iterations=2, max_tree_nodes=7).build()
    start = torch.randn(2, 3, 2, requires_grad=True)
    incoming = torch.tensor(0.75, requires_grad=True)
    out = model(LatentTreeLayerState(hidden=start, loss=incoming))
    assert len(model.block_model.calls) == 6 and out.action_values.shape == (2, 3, 2)
    torch.testing.assert_close(out.loss, torch.tensor(2.25))
    out.loss.backward()
    assert incoming.grad.item() == 1
    assert model.block_model.calls[0].hidden.norm(dim=-1).allclose(torch.ones(2, 3))


def test_padding_and_gradient_cut_apply_at_plan_boundaries():
    torch.manual_seed(392)
    model = (
        config(max_steps=2, initial_iterations=2, gradient_transition_count=1)
        .build()
        .eval()
    )
    x = torch.randn(2, 3, 2, requires_grad=True)
    padding = torch.tensor([[False, True, False], [True, True, True]])
    x.data[padding] = float("nan")
    out = model(LatentTreeLayerState(hidden=x, key_padding_mask=padding))
    assert model.block_model.grad_modes == [False] * 3 + [True] * 3
    assert torch.isfinite(out.hidden).all() and not out.hidden[padding].count_nonzero()
    assert not out.action_values[padding].count_nonzero()
    out.hidden.sum().backward()
    assert x.grad is None or not x.grad.count_nonzero()
    assert model.step.value.model.weight_params.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "expert,adaptive", [(False, False), (False, True), (True, False), (True, True)]
)
def test_shared_action_specific_transitions_use_the_selected_processor(
    expert, adaptive
):
    torch.manual_seed(194)
    block = (
        moe_config(32, 32, adaptive=adaptive)
        if expert
        else (
            adaptive_stack(32, 32)
            if adaptive
            else linear_stack_config(32, bias_flag=True)
        )
    )
    template = config(
        32, block_config=block, reward_config=LinearLayerConfig(bias_flag=False)
    )
    model = template.build().eval()
    assert model.step.reward.model.bias_params is None
    x = torch.randn(2, 3, 32, requires_grad=True)
    calls = []
    with model.block_model.register_forward_hook(lambda m, *_: calls.append(id(m))):
        out = model(LatentTreeLayerState(hidden=x))
    assert calls == [id(model.block_model)] * 3
    assert out.action_values.shape == (2, 3, 2)
    out.hidden.square().mean().backward()
    for module in (
        model.block_model,
        model.step.action,
        model.step.reward,
        model.step.value,
        model.step.readout,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
            for p in module.parameters()
        )
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    restored = template.build().eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(LayerState(x)).hidden, out.hidden)


@pytest.mark.parametrize(
    "settings,match",
    [
        ({"tree_depth": 0}, "tree_depth"),
        ({"discount": float("nan")}, "discount"),
        ({"backup_mix": 1.1}, "backup_mix"),
        ({"action_count": 1}, "action_count"),
        ({"max_tree_nodes": 6}, "max_tree_nodes"),
        ({"tree_depth": 10**8}, "max_tree_nodes"),
        ({"action_count": 10**8}, "max_tree_nodes"),
        ({"max_tree_elements": 7}, "max_tree_elements"),
    ],
)
def test_preallocation_limits(settings, match):
    with pytest.raises(ValueError, match=match):
        config(**settings).build()


def test_batch_budget_and_implicit_decoder_rejected_before_first_parent():
    model = config(max_tree_elements=28).build()
    with pytest.raises(ValueError, match="max_tree_elements"):
        model(LayerState(torch.ones(3, 2)))
    with pytest.raises(ValueError, match="causal|decoder"):
        model(TransformerDecoderLayerState(hidden=torch.ones(1, 2, 2)))
    assert not model.block_model.calls
    assert torch.isfinite(model(LayerState(torch.ones(2, 2))).hidden).all()


def test_typed_tree_state_preserves_real_encoder_mask_and_stale_q_never_reenters():
    from emperor.attention import AttentionLayerState
    from tests.unit.test_recurrent_composition_blocks import (
        _encoder_block,
        _self_attention,
    )

    torch.manual_seed(48)
    encoder = _encoder_block(4, _self_attention(4, 3))
    model = config(4, block_config=encoder).build().eval()
    x = torch.randn(2, 3, 4)
    padding = torch.tensor([[False, True, False], [False, False, False]])
    observed = []

    def record(module, args):
        observed.append(getattr(args[0], "action_values", None))

    with torch.no_grad(), model.block_model.register_forward_pre_hook(record):
        reference = model(
            AttentionLayerState(hidden=x.clone(), key_padding_mask=padding)
        ).hidden
        diagnostics = model(
            LatentTreeLayerState(
                hidden=x.clone(),
                key_padding_mask=padding,
                action_values=torch.randn(2, 3, 2),
            )
        )
    torch.testing.assert_close(diagnostics.hidden, reference)
    assert observed and all(item is None for item in observed)
    for row in range(2):
        tokens = x[row : row + 1, ~padding[row]]
        trimmed = model(LayerState(tokens)).hidden
        torch.testing.assert_close(
            diagnostics.hidden[row, ~padding[row]], trimmed[0], rtol=2e-5, atol=2e-5
        )
