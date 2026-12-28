"""Masks on layer-owned recurrent states must reach real encoder attention."""

import pytest
import torch

import emperor.layers as layers
from emperor.attention import AttentionLayerState
from emperor.layers import (
    AttentionResidualConfig,
    CallStackLayerState,
    CallStackRecurrentConfig,
    EvolvingGraphLayerState,
    EvolvingGraphRecurrentConfig,
    FlowReasoningLayerState,
    FlowReasoningRecurrentConfig,
    GuidedParticlesLayerState,
    GuidedParticlesRecurrentConfig,
    LatentTreeLayerState,
    LatentTreeRecurrentConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.transformer import TransformerEncoderLayerState
from tests.unit.test_recurrent_composition_blocks import _encoder_block, _self_attention


def _processor():
    return _encoder_block(4, _self_attention(4, 4))


def _recurrent(option, steps=1, **overrides):
    return (
        option(
            input_dim=4,
            output_dim=4,
            initial_iterations=steps,
            max_steps=steps,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.RMS_NORM,
            block_config=_processor(),
            **overrides,
        )
        .build()
        .eval()
    )


def _record_masks(block, observed):
    def observe(module, args, kwargs):
        observed.append((kwargs["k_padding_mask"], kwargs["attention_mask"]))

    return block.model.self_attention_model.register_forward_pre_hook(
        observe, with_kwargs=True
    )


def _padding():
    return torch.tensor([[False, True, False, False], [True, False, True, False]])


@pytest.mark.parametrize("kind", ["layer", "attention", "encoder"])
def test_encoder_receives_both_masks_and_matches_trimmed_rows(kind):
    torch.manual_seed(182)
    block = _processor().build().eval()
    x = torch.randn(2, 4, 4, requires_grad=True)
    padding = _padding()
    pair_mask = torch.zeros(4, 4, dtype=torch.bool)
    pair_mask[0, 3] = pair_mask[3, 0] = True
    state_type = {
        "attention": AttentionLayerState,
        "encoder": TransformerEncoderLayerState,
    }.get(kind)
    if state_type is None:
        state_type = layers.MaskedSequenceLayerState
    state = state_type(x, key_padding_mask=padding, attention_mask=pair_mask)
    observed = []
    with _record_masks(block, observed):
        result = block(state)
    assert len(observed) == 1
    torch.testing.assert_close(observed[0][0], padding)
    torch.testing.assert_close(observed[0][1], pair_mask)
    assert type(result) is state_type
    assert isinstance(result, layers.MaskedSequenceLayerState)
    assert result.key_padding_mask is padding and result.attention_mask is pair_mask
    if kind == "encoder":
        assert (
            result.sequence_expansions == ()
            and result.expansion_padding_mask is padding
        )
    for row, active in enumerate(~padding):
        trimmed = AttentionLayerState(
            x[row : row + 1, active], attention_mask=pair_mask[active][:, active]
        )
        expected = block(trimmed).hidden[0]
        torch.testing.assert_close(result.hidden[row, active], expected)
    (grad,) = torch.autograd.grad(result.hidden[~padding].square().sum(), x)
    assert torch.isfinite(grad).all() and grad[~padding].count_nonzero()
    assert not grad[padding].count_nonzero()


def test_only_native_encoder_states_can_expand_and_record_the_new_mask():
    from tests.unit.test_sequence_expansion import block_config, prefer_count

    torch.manual_seed(164)
    block = block_config().build().eval()
    prefer_count(block, 1)
    x = torch.randn(2, 3, 4)
    padding = torch.tensor([[False, False, True], [False, False, False]])
    bare = layers.MaskedSequenceLayerState(x, key_padding_mask=padding)
    observed = []
    with _record_masks(block, observed):
        with pytest.raises(TypeError, match="TransformerEncoderLayerState"):
            block(bare)
        assert not observed and bare.hidden is x and bare.key_padding_mask is padding
        native = block(TransformerEncoderLayerState(x, key_padding_mask=padding))
    expected = torch.tensor([[False, False, False, True], [False, False, False, False]])
    assert len(observed) == 1 and len(native.sequence_expansions) == 1
    torch.testing.assert_close(
        native.sequence_expansions[0].input_padding_mask, padding
    )
    torch.testing.assert_close(native.expansion_padding_mask, expected)
    torch.testing.assert_close(observed[0][0], expected)


@pytest.mark.parametrize(
    ("option", "state_type", "settings"),
    [
        (CallStackRecurrentConfig, CallStackLayerState, {}),
        (EvolvingGraphRecurrentConfig, EvolvingGraphLayerState, {"edge_slots": 1}),
        (
            FlowReasoningRecurrentConfig,
            FlowReasoningLayerState,
            {"solution_classes": 3},
        ),
        (
            GuidedParticlesRecurrentConfig,
            GuidedParticlesLayerState,
            {"noise_scale": 0.0},
        ),
        (LatentTreeRecurrentConfig, LatentTreeLayerState, {"tree_depth": 1}),
    ],
)
def test_typed_recurrent_adapter_preserves_padding_in_every_encoder_call(
    option, state_type, settings
):
    torch.manual_seed(281)
    model = _recurrent(option, **settings)
    x = torch.randn(2, 4, 4)
    padding = _padding()
    extras = {}
    if state_type is FlowReasoningLayerState:
        extras["initial_noise"] = torch.randn(2, 4, 3)
    observed = []
    with _record_masks(model.block_model, observed):
        result = model(state_type(x, key_padding_mask=padding, **extras))
    assert observed and result.key_padding_mask is padding
    for seen, _ in observed:
        torch.testing.assert_close(seen, padding)
    for row, active in enumerate(~padding):
        fields = {k: v[row : row + 1, active] for k, v in extras.items()}
        trimmed = model(state_type(x[row : row + 1, active], **fields))
        torch.testing.assert_close(
            result.hidden[row, active], trimmed.hidden[0], rtol=2e-5, atol=2e-5
        )


@pytest.mark.parametrize("kind", ["layer", "encoder", "graph"])
def test_attention_residual_retains_padding_across_the_untracked_prefix(kind):
    torch.manual_seed(608)
    option = EvolvingGraphRecurrentConfig if kind == "graph" else RecurrentLayerConfig
    settings = (
        {"edge_slots": 1}
        if kind == "graph"
        else {"reinject_original_hidden_flag": False}
    )
    model = _recurrent(
        option,
        steps=3,
        gradient_transition_count=2,
        residual_config=AttentionResidualConfig(block_size=2, rms_norm_epsilon=1e-6),
        **settings,
    )
    x = torch.randn(2, 4, 4)
    padding = _padding()
    state_type = {
        "encoder": TransformerEncoderLayerState,
        "graph": EvolvingGraphLayerState,
    }.get(kind)
    if state_type is None:
        state_type = layers.MaskedSequenceLayerState
    observed = []
    with _record_masks(model.block_model, observed):
        result = model(state_type(x, key_padding_mask=padding))
    assert len(observed) == 3 and result.key_padding_mask is padding
    for seen, _ in observed:
        torch.testing.assert_close(seen, padding)
    for row, active in enumerate(~padding):
        trimmed = model(LayerState(x[row : row + 1, active]))
        torch.testing.assert_close(
            result.hidden[row, active], trimmed.hidden[0], rtol=2e-5, atol=2e-5
        )
    result.hidden[~padding].square().sum().backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero()
        for p in model.block_model.parameters()
    )
