from dataclasses import replace

import pytest
import torch

from emperor.layers import LayerState
from emperor.transformer import (
    FeedForwardConfig,
    SequenceExpansion,
    SequenceExpansionConfig,
    TransformerDecoderBlockLayer,
    TransformerDecoderLayerState,
    TransformerEncoderLayerState,
)
from support.attention import make_mixture_of_experts_model_config
from unit.test_sequence_expansion import (
    block_config,
    decoder_expansion_config,
    decoder_state,
    expansion_config,
    prefer_count,
)


def test_installed_dimensions_are_independent_of_reused_expansion_template():
    template = expansion_config(max_new_tokens=2)
    first = template.build().eval()
    hidden = torch.randn(2, 3, 4)
    expected = first(hidden)
    template.max_new_tokens = 3
    template.embedding_dim = 5
    second = template.build().eval()

    actual = first(hidden)
    torch.testing.assert_close(actual.hidden, expected.hidden)
    torch.testing.assert_close(
        actual.expansion.count_logits, expected.expansion.count_logits
    )
    assert second(torch.randn(2, 3, 5)).expansion.count_logits.shape == (2, 3)
    assert (
        first.count_predictor.weight_params is not second.count_predictor.weight_params
    )


def test_expansion_requires_matching_config_and_overrides_before_resolving():
    with pytest.raises(TypeError, match="SequenceExpansionConfig"):
        SequenceExpansion(FeedForwardConfig())
    with pytest.raises(TypeError, match="SequenceExpansionConfig"):
        expansion_config().build(FeedForwardConfig())

    template = expansion_config()
    overridden = template.build(SequenceExpansionConfig(max_new_tokens=1))
    assert overridden.max_new_tokens == 1
    assert template.max_new_tokens == 3
    with pytest.raises(ValueError, match="max_new_tokens"):
        template.build(SequenceExpansionConfig(max_new_tokens=0))


@pytest.mark.parametrize("build_config", [block_config, decoder_expansion_config])
def test_invalid_expansion_bound_precedes_initializing_transformer_children(
    build_config,
):
    cfg = build_config()
    cfg.sequence_expansion_config.max_new_tokens = 0
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="max_new_tokens"):
        cfg.build()
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("additive", [False, True])
def test_failed_decoder_expansion_can_retry_the_original_state(additive):
    cfg = decoder_expansion_config(max_new_tokens=2)
    cfg.layer_model_config.cross_attention_config.target_sequence_length = 4
    model = cfg.build().eval()
    prefer_count(model, 2)
    state = decoder_state(additive=additive)
    state.loss = torch.tensor(1.0, requires_grad=True)
    state = replace(state, _expansion_position_offset=torch.tensor([2, 3]))
    before = vars(state).copy()
    tensors = {
        name: value.detach().clone()
        for name, value in before.items()
        if isinstance(value, torch.Tensor)
    }
    for _ in range(2):
        with pytest.raises(ValueError, match="Runtime target_sequence_length.*exceeds"):
            model(state)
        for name, value in before.items():
            assert getattr(state, name) is value
        for name, value in tensors.items():
            torch.testing.assert_close(getattr(state, name), value)

    prefer_count(model, 1)
    assert model(state) is state
    assert len(state.sequence_expansions) == 1
    assert state.hidden.shape == (2, 4, 4)
    torch.testing.assert_close(state.expansion_position_offset, torch.tensor([3, 4]))
    (state.hidden.square().sum() + state.loss).backward()
    assert before["hidden"].grad is not None
    assert before["loss"].grad == 1


@pytest.mark.parametrize("decoder", [False, True])
def test_expanded_sparse_feed_forward_only_routes_valid_tokens(decoder):
    torch.manual_seed(42)
    config = decoder_expansion_config() if decoder else block_config()
    experts = make_mixture_of_experts_model_config(
        4, 4, top_k=1, num_experts=3, expert_stack_num_layers=1, num_layers=1
    )
    experts.stack_config.layer_config.layer_model_config.sampler_config.switch_loss_weight = 1.0
    config.layer_model_config.feed_forward_config.stack_config = experts
    model = config.build().eval()
    prefer_count(model, 1)
    state = decoder_state(explicit_masks=False)
    if not decoder:
        state = TransformerEncoderLayerState(
            state.hidden, key_padding_mask=state.target_key_padding_mask
        )

    feed_forward = model.model.feed_forward_model
    routed = []
    observed = []
    with (
        feed_forward.model.register_forward_pre_hook(
            lambda module, args: routed.append(args[0].hidden)
        ),
        feed_forward.register_forward_hook(
            lambda module, args, output: observed.append((args[0], output))
        ),
    ):
        result = model(state)
    valid = ~result.expansion_padding_mask
    assert valid.shape == (2, 4)
    assert valid.sum() == 7
    [(hidden, (actual, actual_loss))] = observed
    [rows] = routed
    torch.testing.assert_close(rows, hidden[valid])
    reference_input = hidden.detach().requires_grad_()
    expected, expected_loss = feed_forward(reference_input, padding_mask=~valid)
    torch.testing.assert_close(actual[valid], expected[valid])
    torch.testing.assert_close(actual_loss, expected_loss)
    parameters = tuple(feed_forward.parameters())

    def gradients(output, loss, inputs):
        objective = output[valid].square().sum() + loss
        return torch.autograd.grad(objective, (inputs, *parameters), allow_unused=True)

    actual_grads = gradients(actual, actual_loss, hidden)
    expected_grads = gradients(expected, expected_loss, reference_input)
    torch.testing.assert_close(actual_grads, expected_grads)
    assert torch.count_nonzero(actual_grads[0][~valid]) == 0


def test_expansion_and_decoder_mask_checks_dispatch_through_subclasses():
    calls = []

    class InputValidator(SequenceExpansion.VALIDATOR):
        @staticmethod
        def _validate_padding_mask(hidden, padding):
            calls.append("padding")

    class DecoderValidator(TransformerDecoderBlockLayer.VALIDATOR):
        @staticmethod
        def _validate_target_attention_mask(mask, target_sequence_length, dtype):
            calls.append("target")

    class Expansion(SequenceExpansion):
        VALIDATOR = InputValidator

    class DecoderBlock(TransformerDecoderBlockLayer):
        VALIDATOR = DecoderValidator

    Expansion(expansion_config())(torch.randn(2, 3, 4))
    DecoderBlock(decoder_expansion_config())(decoder_state())
    assert calls == ["padding", "target"]


def test_expansion_aligns_noncontiguous_features_and_restores_original_labels():
    tokens = torch.randn(2, 4, 3).transpose(1, 2).requires_grad_()
    padding = torch.tensor([[False, True, False], [False] * 3])
    state = TransformerEncoderLayerState(tokens, key_padding_mask=padding)
    assert state.gather_input_tokens(tokens) is tokens
    expander = expansion_config(max_new_tokens=1).build()
    state.apply_expansion(expander(tokens, padding))
    restored = state.gather_input_tokens(state.hidden)
    torch.testing.assert_close(restored, tokens.masked_fill(padding[:, :, None], 0))
    aligned = state.align_recurrent_hidden(tokens)
    torch.testing.assert_close(aligned[0, :2], tokens[0, [0, 2]])
    torch.testing.assert_close(aligned[1, :3], tokens[1])
    assert torch.count_nonzero(aligned[:, 3:]) == 0
    restored.sum().backward()
    torch.testing.assert_close(
        tokens.grad, (~padding[:, :, None]).expand_as(tokens).float()
    )
    with pytest.raises(ValueError, match="requires the source_state"):
        state.align_recurrent_hidden(tokens[:, :2])
    with pytest.raises(ValueError, match="preserve hidden shape"):
        state.validate_recurrent_shape(tokens[:, :, :2])
    with pytest.raises(TypeError, match="TransformerEncoderLayerState"):
        state.commit_recurrent_context(decoder_state())


def test_linear_predictor_loss_remains_differentiable_and_is_returned_once(monkeypatch):
    expander = expansion_config().build()
    weight = torch.tensor(2.0, requires_grad=True)
    calls = []

    def auxiliary_loss():
        calls.append(True)
        return weight.square()

    monkeypatch.setattr(
        expander.count_predictor, "get_auxiliary_loss", auxiliary_loss, raising=False
    )
    result = expander(torch.randn(2, 3, 4))
    result.loss.backward()
    assert weight.grad == 4
    assert calls == [True]


def test_invalid_context_fails_before_count_predictor():
    expander = expansion_config().build()
    calls = []
    with expander.count_predictor.register_forward_pre_hook(
        lambda module, args: calls.append(True)
    ):
        with pytest.raises(ValueError, match="finite"):
            expander(torch.full((2, 3, 4), torch.nan))
        with pytest.raises(ValueError, match="position_offset"):
            expander(torch.randn(2, 3, 4), position_offset=torch.tensor([1, 3]))
    assert calls == []


@pytest.mark.parametrize("invalid", ["tokens", "mask"])
def test_decoder_rejects_malformed_input_before_expansion(invalid):
    model = decoder_expansion_config().build()
    state = decoder_state(additive=True)
    if invalid == "tokens":
        state.hidden = state.hidden[0]
        message = "SequenceExpansion requires floating"
    else:
        state.cross_attention_mask[:, 0] = torch.inf
        message = "finite values or -inf"
    with pytest.raises(ValueError, match=message):
        model(state)
    assert not state.sequence_expansions


def test_fixed_token_consumer_checks_the_entire_stack():
    from unit.test_transformer import encoder_stack

    stack = encoder_stack(embedding_dim=4)
    validate = SequenceExpansion.VALIDATOR.validate_fixed_token_output
    assert validate(stack, "classification") is None
    stack.layer_config.sequence_expansion_config = expansion_config()
    with pytest.raises(ValueError, match="classification requires unchanged"):
        validate(stack, "classification")


@pytest.mark.parametrize("option", ["compression", "gate", "residual"])
def test_recurrent_expansion_rejects_unsupported_controllers(option):
    from emperor.layers import (
        GateConfig,
        RecurrentCompressionConfig,
        WeightedResidualConfig,
    )
    from unit.test_transformer import encoder_stack, recurrent

    stack = encoder_stack(embedding_dim=4, num_layers=1)
    stack.layer_config.sequence_expansion_config = expansion_config()
    config = recurrent(stack)
    if option == "compression":
        config.compression_config = RecurrentCompressionConfig()
    elif option == "gate":
        config.gate_config = GateConfig()
    else:
        config.residual_config = WeightedResidualConfig()
    with pytest.raises(ValueError, match="Sequence ?Expansion"):
        config.build()


def test_expanding_encoder_accepts_only_batch_first_mixer():
    from emperor.attention import MixerAttentionConfig
    from unit.test_transformer import linear_stack

    config = block_config()
    mixer = MixerAttentionConfig(
        embedding_dim=4,
        sequence_length=6,
        batch_first_flag=True,
        mixing_model_config=linear_stack(6, 6),
    )
    config.layer_model_config.attention_config = mixer
    model = config.build()
    prefer_count(model, 1)
    assert model(TransformerEncoderLayerState(torch.randn(2, 3, 4))).hidden.shape == (
        2,
        4,
        4,
    )
    mixer.batch_first_flag = False
    with pytest.raises(ValueError, match="batch-first MixerAttention"):
        config.build()


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("config", "sequence_expansion_config"),
        ("layer", "TransformerEncoderLayerConfig"),
        ("width", "consistent transformer embedding"),
        ("feed_forward", "pointwise feed-forward module"),
        ("stack", "pointwise feed-forward stack"),
        ("projection", "linear, adaptive linear, or expert"),
        ("shared_gate", "shared_gate_config"),
        ("recurrent", "recurrent attention"),
    ],
)
def test_expanding_block_rejects_unsupported_components_before_construction(
    invalid, message
):
    from emperor.layers import GateConfig
    from unit.test_transformer import linear_stack, recurrent

    cfg = block_config()
    layer = cfg.layer_model_config
    ff = layer.feed_forward_config
    if invalid == "config":
        cfg.sequence_expansion_config = FeedForwardConfig()
    elif invalid == "layer":
        cfg.layer_model_config = ff
    elif invalid == "width":
        layer.embedding_dim = 7
    elif invalid == "feed_forward":
        layer.feed_forward_config = None
    elif invalid == "stack":
        ff.stack_config = None
    elif invalid == "projection":
        ff.stack_config.layer_config.layer_model_config = expansion_config()
    elif invalid == "shared_gate":
        ff.stack_config.shared_gate_config = GateConfig()
    elif invalid == "recurrent":
        layer.attention_config.projection_model_config = recurrent(linear_stack(4, 4))
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError), match=message):
        cfg.build()
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("invalid", ["layout", "positions"])
def test_decoder_expansion_checks_cross_attention_contract(invalid):
    cfg = decoder_expansion_config()
    cross = cfg.layer_model_config.cross_attention_config
    if invalid == "layout":
        cross.batch_first_flag = False
        message = "batch-first Independent"
    else:
        cross.relative_positional_embedding_config = object()
        message = "cross-attention positions"
    with pytest.raises(ValueError, match=message):
        cfg.build()


def test_expanding_decoder_ignores_cross_mask_without_encoder_or_cross_attention():
    model = decoder_expansion_config(cross_attention=False).build().eval()
    prefer_count(model, 1)
    target = decoder_state(explicit_masks=False)
    target.encoder_output = None
    target.encoder_padding_mask = None
    unused = torch.zeros(3, 5)
    unused[1, :] = 1
    control = model(replace(target))
    state = replace(target, cross_attention_mask=unused)
    result = model(state)
    assert result is state
    torch.testing.assert_close(result.hidden, control.hidden)
    torch.testing.assert_close(result.loss, control.loss)
    assert state.cross_attention_mask is unused


@pytest.mark.parametrize("decoder", [False, True])
def test_expansion_block_rejects_another_blocks_overrides_before_construction(decoder):
    encoder = block_config()
    target = decoder_expansion_config()
    config, other = (target, encoder) if decoder else (encoder, target)
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="overrides"):
        config.build(type(other)(dropout_probability=0.25))
    assert torch.equal(torch.random.get_rng_state(), before)


def test_recurrent_context_validation_preserves_mask_and_decoder_error_order():
    state = TransformerDecoderLayerState(
        hidden=torch.randn(1, 2, 4),
        target_key_padding_mask=torch.tensor([[False, True]]),
        encoder_output=torch.randn(1, 2, 4),
    )
    clone = replace(
        state, target_key_padding_mask=state.target_key_padding_mask.clone()
    )
    assert state.validate_recurrent_context(clone) is None
    changed = replace(clone, encoder_output=state.encoder_output.clone())
    with pytest.raises(ValueError, match="must preserve encoder_output"):
        state.validate_recurrent_context(changed)
    changed.target_key_padding_mask.logical_not_()
    with pytest.raises(ValueError, match="must preserve target_key_padding_mask"):
        state.validate_recurrent_context(changed)
    with pytest.raises(TypeError, match="Expected TransformerDecoderLayerState"):
        state.validate_recurrent_context(LayerState(state.hidden))
    assert state.target_key_padding_mask.tolist() == [[False, True]]


def test_expansion_state_can_specialize_recurrent_validation():
    class RecordingValidator(TransformerEncoderLayerState.VALIDATOR):
        @staticmethod
        def validate_recurrent_masks(state, output):
            raise RuntimeError("specialized mask check")

    class RecordingState(TransformerEncoderLayerState):
        VALIDATOR = RecordingValidator

    state = RecordingState(torch.ones(1, 2, 4))
    with pytest.raises(RuntimeError, match="specialized mask check"):
        state.validate_recurrent_context(replace(state))
    assert state.validate_recurrent_shape(state.hidden) is None
    with pytest.raises(ValueError, match="preserve hidden shape"):
        state.validate_recurrent_shape(state.hidden[..., :2])
