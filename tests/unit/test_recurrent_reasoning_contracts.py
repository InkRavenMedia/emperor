"""Cross-variant tests for the shared handoff and independent conditioning."""

import pytest
import torch

from emperor.layers import (
    EnergyDescentRecurrentConfig,
    FixedPointRecurrentConfig,
    FlowReasoningRecurrentConfig,
    GlobalWorkspaceRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    MultiRateRecurrentConfig,
    NormalizationOptions,
)
from support.recurrent import RecordingBlockConfig


@pytest.mark.parametrize(
    "variant, extra, probes",
    [
        (MultiRateRecurrentConfig, {}, 2),
        (FixedPointRecurrentConfig, {}, 1),
        (GlobalWorkspaceRecurrentConfig, {}, 2),
        (EnergyDescentRecurrentConfig, {}, 2),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}, 4),
    ],
)
def test_caller_loss_remains_differentiable_through_the_untracked_prefix(
    variant, extra, probes
):
    model = (
        variant(
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            no_gradient_transition_count=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 3, 4)
    incoming = torch.tensor(0.125, requires_grad=True)
    result = model(LayerState(x, loss=incoming))
    assert result.loss.item() == 0.125 + probes * 0.25
    assert result.loss.requires_grad
    assert torch.autograd.grad(result.loss, incoming)[0].item() == 1


@pytest.mark.parametrize(
    "variant, extra",
    [
        (MultiRateRecurrentConfig, {}),
        (FixedPointRecurrentConfig, {}),
        (GlobalWorkspaceRecurrentConfig, {}),
        (EnergyDescentRecurrentConfig, {}),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}),
    ],
)
def test_role_preserves_sequence_layout_for_a_direct_rank_three_adaptive_stack(
    variant, extra
):
    from emperor._validation import RecurrentSlotLayout
    from models._projection_model import default_adaptive_projection
    from support.layers import linear_stack_config

    config = linear_stack_config(32, bias_flag=True)
    config.layer_config.layer_model_config = default_adaptive_projection(
        hidden_dim=8, num_layers=2
    )
    model = (
        variant(
            input_dim=32,
            output_dim=32,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=config,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 4, 32, requires_grad=True)
    saved = RecurrentSlotLayout.current_batch_first()
    out = model(LayerState(x))
    assert out.hidden.shape == x.shape
    out.hidden.square().sum().backward()
    generator = model.block_model.layers[0].model.adaptive_behaviour.bias_model
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in generator.parameters()
    )
    assert RecurrentSlotLayout.current_batch_first() is saved


def test_workspace_bounds_owned_allocations_before_slot_creation_or_score_products():
    common = dict(
        input_dim=4,
        output_dim=4,
        max_steps=1,
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=RecordingBlockConfig(),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        max_workspace_elements=24,
    )
    with pytest.raises(ValueError, match="max_workspace_elements"):
        GlobalWorkspaceRecurrentConfig(**common, workspace_slots=7).build()
    model = GlobalWorkspaceRecurrentConfig(**common, workspace_slots=2).build()
    with pytest.raises(ValueError, match="max_workspace_elements"):
        model(LayerState(torch.ones(2, 8, 4)))
    assert not model.block_model.calls


@pytest.mark.parametrize("adaptive", [False, True])
def test_masked_direct_experts_preserve_padding_layout_and_auxiliary_gradients(
    adaptive,
):
    from emperor.attention import AttentionLayerState
    from support.hierarchical_embedding import moe_config

    config = MultiRateRecurrentConfig(
        input_dim=32,
        output_dim=32,
        max_steps=2,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        block_config=moe_config(32, 32, adaptive=adaptive),
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
    )
    model = config.build().eval()
    x = torch.randn(2, 4, 32, requires_grad=True)
    mask = torch.tensor([[False, False, True, True], [True, True, True, True]])
    result = model(AttentionLayerState(hidden=x, key_padding_mask=mask))
    assert result.key_padding_mask is mask and result.hidden.shape == x.shape
    trimmed = model(AttentionLayerState(hidden=x[:1, :2]))
    torch.testing.assert_close(result.hidden[:1, :2], trimmed.hidden)
    result.hidden[:1, :2].sum().backward()
    assert x.grad[0, :2].abs().sum() > 0 and x.grad[mask].count_nonzero() == 0


@pytest.mark.parametrize(
    "variant,extra",
    [
        (FixedPointRecurrentConfig, {}),
        (EnergyDescentRecurrentConfig, {}),
        (FlowReasoningRecurrentConfig, {"solution_classes": 3}),
        (GlobalWorkspaceRecurrentConfig, {}),
    ],
)
def test_full_context_variant_rejects_implicit_decoder(variant, extra):
    from emperor.transformer import TransformerDecoderLayerState

    model = (
        variant(
            input_dim=4,
            output_dim=4,
            max_steps=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            block_config=RecordingBlockConfig(),
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            **extra,
        )
        .build()
        .eval()
    )
    with pytest.raises(ValueError, match="causal|decoder"):
        model(TransformerDecoderLayerState(torch.randn(2, 3, 4)))
    assert not model.block_model.calls
