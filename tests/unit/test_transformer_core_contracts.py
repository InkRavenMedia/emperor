"""Public behavior at Transformer layer and feed-forward seams."""

from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.augmentations.adaptive_parameters import AdaptiveParameterInputOrderOptions
from emperor.transformer import (
    FeedForwardConfig,
    SwiGLUFeedForwardConfig,
    TransformerDecoderLayerConfig,
    TransformerEncoderLayerConfig,
)
from unit.test_expert_soft_moe import feed_forward_config as soft_feed_forward
from unit.test_transformer import decoder_stack, encoder_stack, feed_forward
from unit.test_transformer_adaptive_grouping import (
    adaptive_leaves,
    decoder_config,
    encoder_config,
)


def test_decoder_rejects_conflicting_layouts_before_initialization():
    config = decoder_stack().layer_config.layer_model_config
    config.cross_attention_config.batch_first_flag = False
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="batch_first_flag"):
        config.build()
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("source_length", [2, 3])
def test_direct_decoder_preserves_sample_independence(batch_first, source_length):
    config = decoder_stack().layer_config.layer_model_config
    config.self_attention_config.batch_first_flag = batch_first
    config.cross_attention_config.batch_first_flag = batch_first
    model = config.build().eval()
    query = torch.randn(2, 2, 8)
    memory = torch.randn(2, source_length, 8, requires_grad=True)

    def decode_first(source):
        if batch_first:
            return model(query, source)[0][0]
        return model(query.transpose(0, 1), source.transpose(0, 1))[0][:, 0]

    output = decode_first(memory)
    changed = memory.detach().clone()
    changed[1] += 5
    torch.testing.assert_close(output, decode_first(changed), rtol=0, atol=0)
    gradient = torch.autograd.grad(output.square().sum(), memory)[0]
    assert gradient[0].abs().sum() > 0
    assert gradient[1].count_nonzero() == 0


def test_recurrent_layout_is_authoritative_when_attention_defers():
    config = encoder_config(grouped_feed_forward=False)
    config.attention_config.batch_first_flag = None
    model = config.build().eval()
    tokens = torch.randn(4, 1, 4)
    padding = torch.zeros(1, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="batch_first_flag"):
        model(tokens, source_key_padding_mask=padding)
    with RecurrentSlotLayout.bind(4, batch_first=False):
        assert model(tokens, source_key_padding_mask=padding)[0].shape == tokens.shape


@pytest.mark.parametrize(
    "deferred", ["self_attention_config", "cross_attention_config"]
)
def test_deferred_decoder_layout_must_agree_with_other_active_role(deferred):
    config = decoder_stack().layer_config.layer_model_config
    getattr(config, deferred).batch_first_flag = None
    model = config.build().eval()
    query = torch.randn(2, 2, 8)
    with RecurrentSlotLayout.bind(2, batch_first=False):
        with pytest.raises(ValueError, match="batch_first_flag"):
            model(query, query)
    with RecurrentSlotLayout.bind(2, batch_first=True):
        assert model(query, query)[0].shape == query.shape


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("floating", [False, True])
def test_direct_grouping_rejects_exclusions_before_generating(batch_first, floating):
    config = encoder_config().feed_forward_config
    augmentation = (
        config.stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    )
    order = AdaptiveParameterInputOrderOptions
    augmentation.grouping_config = replace(
        augmentation.grouping_config,
        input_order=order.BATCH_FIRST if batch_first else order.SEQUENCE_FIRST,
    )
    model = config.build().eval()
    tokens = torch.randn(2, 4, 4)
    if not batch_first:
        tokens = tokens.transpose(0, 1)
    padding = torch.tensor([[True, True, True, False], [False, False, False, True]])
    if floating:
        padding = torch.zeros_like(padding, dtype=torch.float).masked_fill(
            padding, -torch.inf
        )
    generator = adaptive_leaves(model)[0].adaptive_behaviour.bias_model
    calls = []
    with generator.register_forward_pre_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="all-valid"):
            model(tokens, padding_mask=padding, batch_first=batch_first)
        assert not calls
        valid = torch.full_like(padding, -0.5 if floating else False)
        output = model(tokens, padding_mask=valid, batch_first=batch_first)[0]
        assert calls
    torch.testing.assert_close(output, model(tokens)[0])


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("fully_excluded", [False, True])
def test_direct_row_compaction_restores_order_and_excludes_gradients(
    batch_first, fully_excluded
):
    model = feed_forward(4).build().eval()
    tokens = torch.randn(2, 4, 4, requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [False, False, False, True]])
    if fully_excluded:
        mask.fill_(True)
    ordered = tokens if batch_first else tokens.transpose(0, 1)
    output, _ = model(ordered, padding_mask=mask, batch_first=batch_first)
    if not batch_first:
        output = output.transpose(0, 1)
    assert output[mask].count_nonzero() == 0
    torch.testing.assert_close(output[~mask], model(tokens)[0][~mask])
    output.sum().backward()
    assert tokens.grad[mask].count_nonzero() == 0


def test_direct_masked_feed_forward_requires_sequence_input():
    model = feed_forward(4).build()
    with pytest.raises(ValueError, match="rank-three"):
        model(torch.randn(3, 4), padding_mask=torch.zeros(3, 4, dtype=torch.bool))


def test_soft_decoder_ignores_mask_for_absent_cross_attention_only():
    config = decoder_config()
    config.feed_forward_config = soft_feed_forward(4)
    model = config.build().eval()
    tokens = torch.randn(2, 4, 4)
    unused = torch.zeros(4, 3)
    torch.testing.assert_close(
        model(tokens, encoder_attention_mask=unused), model(tokens)
    )
    with pytest.raises(ValueError, match="pairwise"):
        model(tokens, attention_mask=torch.zeros(4, 4))


@pytest.mark.parametrize("grouped", [True, False])
def test_replacing_template_cannot_change_installed_grouping(grouped):
    config = encoder_config(grouped_feed_forward=grouped)
    model = config.build().eval()
    config.feed_forward_config = encoder_config(
        grouped_feed_forward=not grouped
    ).feed_forward_config
    tokens = torch.randn(2, 4, 4)
    padding = torch.tensor([[True, True, True, False], [False, False, False, True]])
    if grouped:
        with pytest.raises(ValueError, match="all-valid"):
            model(tokens, source_key_padding_mask=padding)
    else:
        assert model(tokens, source_key_padding_mask=padding)[0].shape == tokens.shape


def test_swiglu_uses_installed_dimensions_after_template_mutation():
    config = SwiGLUFeedForwardConfig(input_dim=4, hidden_dim=8, output_dim=3)
    first, second = config.build(), config.build()
    assert not set(first.parameters()).intersection(second.parameters())
    features = torch.randn(2, 5, 4)
    expected = first(features)
    config.input_dim = 9
    config.output_dim = 8
    torch.testing.assert_close(first(features), expected)
    with pytest.raises(ValueError, match="input width"):
        second(torch.randn(2, 5, 9))


@pytest.mark.parametrize("owner", [encoder_stack, decoder_stack])
@pytest.mark.parametrize("invalid", ["wrong_type", "empty_stack", "missing_hidden"])
def test_invalid_feed_forward_fails_before_attention_initializes(owner, invalid):
    config = owner().layer_config.layer_model_config
    if invalid == "wrong_type":
        config.feed_forward_config = encoder_config().attention_config
    elif invalid == "missing_hidden":
        config.feed_forward_config = SwiGLUFeedForwardConfig()
    else:
        config.feed_forward_config = FeedForwardConfig()
    rng = torch.get_rng_state()
    with pytest.raises(
        (TypeError, ValueError), match="feed_forward_config|stack_config|hidden_dim"
    ):
        config.build()
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize(
    "config, invalid",
    [
        (encoder_config(), TransformerDecoderLayerConfig(dropout_probability=0.25)),
        (decoder_config(), TransformerEncoderLayerConfig(dropout_probability=0.25)),
        (feed_forward(4), object()),
        (SwiGLUFeedForwardConfig(input_dim=4, hidden_dim=8, output_dim=4), object()),
    ],
)
def test_wrong_override_family_is_rejected_before_allocation(config, invalid):
    rng = torch.get_rng_state()
    with pytest.raises(TypeError, match="overrides"):
        config.build(invalid)
    assert torch.equal(rng, torch.get_rng_state())


def test_feed_forward_rejects_an_unrelated_configuration_before_binding():
    from emperor.transformer import FeedForward

    with pytest.raises(TypeError, match="cfg must be FeedForwardConfig"):
        FeedForward(encoder_config())


def test_unbatched_grouping_without_explicit_layout_preserves_token_order():
    config = encoder_config()
    config.attention_config.batch_first_flag = None
    augmentation = config.feed_forward_config.stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    augmentation.grouping_config = replace(
        augmentation.grouping_config,
        input_order=AdaptiveParameterInputOrderOptions.SEQUENCE_FIRST,
    )
    model = config.build().eval()
    tokens = torch.randn(4, 4)
    with RecurrentSlotLayout.bind(4, batch_first=False):
        reference = model(tokens[:, None])[0]
    torch.testing.assert_close(model(tokens)[0], reference[:, 0])


def test_soft_feed_forward_requires_explicit_layout_before_build():
    config = encoder_config(grouped_feed_forward=False)
    config.attention_config.batch_first_flag = None
    config.feed_forward_config = soft_feed_forward(4)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="explicit batch_first_flag"):
        config.build()
    assert torch.equal(torch.get_rng_state(), rng)


def test_grouped_feed_forward_checks_feature_width_before_flattening():
    model = encoder_config().feed_forward_config.build()
    with pytest.raises(ValueError, match="feature dimension"):
        model(torch.randn(2, 4, 8))


def test_standalone_rows_grouping_accepts_flat_features_only():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions,
        SumGroupingConfig,
    )

    config = encoder_config().feed_forward_config
    augmentation = (
        config.stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    )
    augmentation.grouping_config = SumGroupingConfig(
        scope=AdaptiveParameterGroupingScopeOptions.ROWS,
        chunk_size=2,
    )
    model = config.build()
    tokens = torch.randn(2, 4, 4)
    with pytest.raises(ValueError, match="SEQUENCE"):
        model(tokens)
    assert model(tokens.flatten(0, 1))[0].shape == (8, 4)


def test_routed_row_groups_keep_expert_ownership_and_exclude_padding():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterGroupingScopeOptions,
        SumGroupingConfig,
    )
    from support.attention import make_mixture_of_experts_model_config

    config = encoder_config()
    expert_stack = config.feed_forward_config.stack_config
    augmentation = (
        expert_stack.layer_config.layer_model_config.adaptive_augmentation_config
    )
    augmentation.grouping_config = SumGroupingConfig(
        scope=AdaptiveParameterGroupingScopeOptions.ROWS,
        chunk_size=2,
    )
    mixture = make_mixture_of_experts_model_config(
        4, 4, top_k=1, num_experts=2, num_layers=1
    )
    mixture.stack_config.layer_config.layer_model_config.expert_model_config = (
        expert_stack
    )
    config.feed_forward_config.stack_config = mixture
    model = config.build().eval()
    tokens = torch.randn(2, 4, 4)
    assert model(tokens)[0].shape == tokens.shape
    with pytest.raises(ValueError, match="all-valid"):
        model(tokens, source_key_padding_mask=torch.ones(2, 4, dtype=torch.bool))


def test_grouping_uses_the_installed_mixer_mask_contract():
    from unit.test_attention_model_mixer import _mixer_config

    config = encoder_config()
    config.attention_config = _mixer_config(embedding_dim=4, sequence_length=4)
    model = config.build()
    with pytest.raises(
        RuntimeError, match="MixerAttention does not support attention masks"
    ):
        model(torch.randn(2, 4, 4), attention_mask=torch.zeros(4, 4))


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_square_grouped_features_require_layout_to_match_grouping(batch_first, masked):
    config = encoder_config().feed_forward_config
    augmentation = (
        config.stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    )
    order = AdaptiveParameterInputOrderOptions
    augmentation.grouping_config = replace(
        augmentation.grouping_config,
        input_order=order.BATCH_FIRST if batch_first else order.SEQUENCE_FIRST,
    )
    model = config.build().eval()
    features = torch.randn(4, 4, 4, requires_grad=True)
    padding = torch.zeros(4, 4, dtype=torch.bool) if masked else None
    with pytest.raises(ValueError, match="input_order"):
        model(features, padding_mask=padding, batch_first=not batch_first)
    inferred, _ = model(features, padding_mask=padding)
    declared, _ = model(features, padding_mask=padding, batch_first=batch_first)
    torch.testing.assert_close(inferred, declared)
    first = inferred[0] if batch_first else inferred[:, 0]
    gradient = torch.autograd.grad(first.sum(), features)[0]
    other = gradient[1:] if batch_first else gradient[:, 1:]
    assert other.count_nonzero() == 0


def test_mutating_a_nested_grouping_template_cannot_disable_the_installed_guard():
    config = encoder_config().feed_forward_config
    model = config.build().eval()
    config.stack_config.layer_config.layer_model_config.adaptive_augmentation_config.grouping_config = None
    padding = torch.tensor([[False, True, True, True], [False, False, False, True]])
    with pytest.raises(ValueError, match="all-valid"):
        model(torch.randn(2, 4, 4), padding_mask=padding)


def test_empty_batch_preserves_shape_and_zero_auxiliary_loss():
    model = feed_forward(4).build().eval()
    features = torch.empty(0, 4, 4, requires_grad=True)
    mask = torch.zeros(0, 4, dtype=torch.bool)
    output, loss = model(features, padding_mask=mask)
    assert output.shape == features.shape
    assert loss.item() == 0
    output.sum().backward()
    assert features.grad.shape == features.shape


@pytest.mark.parametrize("wrapped", [False, True])
def test_mutating_original_group_layout_does_not_change_built_consumers(wrapped):
    owner = encoder_config()
    feed_forward = owner.feed_forward_config
    config = owner if wrapped else feed_forward
    model = config.build().eval()
    tokens = torch.randn(2, 4, 4)
    expected = model(tokens)
    augmentation = feed_forward.stack_config.layer_config.layer_model_config.adaptive_augmentation_config
    augmentation.grouping_config.input_order = (
        AdaptiveParameterInputOrderOptions.SEQUENCE_FIRST
    )
    augmentation.grouping_config.sequence_length = 8
    torch.testing.assert_close(model(tokens), expected)
