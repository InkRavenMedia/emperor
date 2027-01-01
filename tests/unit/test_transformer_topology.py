"""Public stack construction, sample isolation and expanded memory coordinates."""

from dataclasses import replace

import pytest
import torch

from emperor.layers import (
    HierarchicalReasoningModelRecurrentConfig,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.transformer import (
    FeedForwardConfig,
    SoftMoEStackBuilder,
    Transformer,
    TransformerConfig,
)
from unit.test_sequence_expansion import expansion_config
from unit.test_transformer import decoder_stack, encoder_stack, recurrent


def paired_stacks(encoder_first, decoder_first, cross_first):
    source = encoder_stack(num_layers=1)
    target = decoder_stack(
        num_layers=1, include_cross_attention=cross_first is not None
    )
    source.layer_config.layer_model_config.attention_config.batch_first_flag = (
        encoder_first
    )
    decoder = target.layer_config.layer_model_config
    decoder.self_attention_config.batch_first_flag = decoder_first
    if cross_first is not None:
        decoder.cross_attention_config.batch_first_flag = cross_first
    return TransformerConfig(encoder_stack_config=source, decoder_stack_config=target)


@pytest.mark.parametrize(
    "layouts", [(True, False, False), (False, True, True), (True, True, False)]
)
def test_conflicting_connected_layouts_rejected_before_registration(layouts):
    cfg = paired_stacks(*layouts)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="batch_first"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("source_length,target_length", [(2, 2), (5, 3)])
def test_connected_layout_preserves_output_and_gradient_isolation(
    batch_first, source_length, target_length
):
    torch.manual_seed(26)
    model = paired_stacks(batch_first, batch_first, batch_first).build().eval()
    source = torch.randn(2, source_length, 8, requires_grad=True)
    target = torch.randn(2, target_length, 8)

    def first_sample(inputs):
        if batch_first:
            return model(inputs, target)[0][0]
        return model(inputs.transpose(0, 1), target.transpose(0, 1))[0][:, 0]

    changed = source.detach().clone()
    changed[1] = torch.randn_like(changed[1])
    output = first_sample(source)
    torch.testing.assert_close(first_sample(changed), output, atol=0, rtol=0)
    gradient = torch.autograd.grad(output[0, 0], source)[0]
    assert gradient[0].count_nonzero() > 0
    assert gradient[1].count_nonzero() == 0


def test_independent_streams_can_have_different_layouts():
    model = paired_stacks(False, True, None).build().eval()
    target = torch.randn(2, 3, 8)
    output, _ = model(torch.randn(5, 2, 8), target)
    assert output.shape == target.shape


def hierarchical_decoder(high, low):
    return HierarchicalReasoningModelRecurrentConfig(
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        input_dim=8,
        output_dim=8,
        high_block_config=high,
        low_block_config=low,
        high_cycles=1,
        initial_iterations=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        low_cycles=1,
        initialization_standard_deviation=0.0,
    )


@pytest.mark.parametrize("branch", ["high", "low"])
def test_every_decoder_transition_requires_an_encoder_before_initialization(branch):
    decoder = hierarchical_decoder(
        decoder_stack(include_cross_attention=branch == "high"),
        decoder_stack(include_cross_attention=branch == "low"),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="cross-attention requires encoder"):
        TransformerConfig(decoder_stack_config=decoder).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_independent_recurrent_decoder_branches_must_agree_on_target_axis():
    cfg = paired_stacks(True, False, None)
    high = decoder_stack(include_cross_attention=False)
    decoder = hierarchical_decoder(high, cfg.decoder_stack_config)
    with pytest.raises(ValueError, match="batch_first"):
        TransformerConfig(decoder_stack_config=decoder).build()


@pytest.mark.parametrize("invalid", [object(), FeedForwardConfig()])
def test_transformer_rejects_unrelated_override(invalid):
    cfg = TransformerConfig(encoder_stack_config=encoder_stack())
    with pytest.raises(TypeError, match="TransformerConfig"):
        Transformer(cfg, invalid)


def test_wrong_config_family_and_normalization_fail_early():
    with pytest.raises(TypeError, match="TransformerConfig"):
        Transformer(FeedForwardConfig())
    with pytest.raises(TypeError, match="final_normalization"):
        TransformerConfig(
            encoder_stack_config=encoder_stack(), final_normalization="wrong"
        ).build()


def test_soft_builder_rejects_unrelated_options_and_recurrent_template():
    from emperor.experts import SoftMixtureOfExpertsConfig

    disabled = SoftMoEStackBuilder(None, 8)
    stack = encoder_stack()
    assert disabled.build(stack) is stack
    with pytest.raises(TypeError, match="SoftMixtureOfExpertsConfig"):
        replace(disabled, soft_moe_config=object()).build(stack)
    with pytest.raises(ValueError, match="direct feed-forward"):
        SoftMoEStackBuilder(SoftMixtureOfExpertsConfig(), 8).build(
            recurrent(encoder_stack())
        )


def expanded_transformer(layers=1):
    source = encoder_stack(4, num_layers=layers)
    source.layer_config.sequence_expansion_config = expansion_config(max_new_tokens=1)
    return (
        TransformerConfig(
            encoder_stack_config=source,
            decoder_stack_config=decoder_stack(4, num_layers=1),
        )
        .build()
        .eval()
    )


@pytest.mark.parametrize("width,layers", [(4, 1), (5, 1), (5, 2)])
def test_pairwise_columns_address_final_memory_after_compaction(width, layers):
    torch.manual_seed(211)
    model = expanded_transformer(layers)
    source = torch.randn(2, width, 4, requires_grad=True)
    target = torch.randn(2, 3, 4)
    padding = torch.tensor([[False, True, False, False], [True, False, False, False]])
    padding = torch.nn.functional.pad(padding, (0, width - 4), value=True)
    original = torch.zeros_like(padding)
    original[:, 2] = True
    memory_exclusion = torch.zeros(3, 3 + layers, dtype=torch.bool)
    memory_exclusion[:, 1] = True
    ref = model(
        source,
        target,
        source_key_padding_mask=padding,
        encoder_key_padding_mask=original,
    )[0]
    actual = model(
        source,
        target,
        source_key_padding_mask=padding,
        encoder_attention_mask=memory_exclusion,
    )[0]
    torch.testing.assert_close(ref, actual)
    actual.square().sum().backward()
    assert torch.isfinite(source.grad).all()
    assert source.grad[padding].count_nonzero() == 0


@pytest.mark.parametrize(
    "keyword,mask,match",
    [
        ("encoder_key_padding_mask", torch.zeros(2, 6), "original or expanded"),
        (
            "encoder_key_padding_mask",
            torch.zeros(2, 3, dtype=torch.long),
            "Boolean or floating",
        ),
        ("encoder_attention_mask", torch.zeros(3, 3), "expanded encoder"),
    ],
)
def test_bad_expansion_masks_rejected_before_decoder(keyword, mask, match):
    model = expanded_transformer()
    calls = []
    model.decoder_model.register_forward_pre_hook(lambda *_: calls.append(True))
    with pytest.raises(ValueError, match=match):
        model(torch.randn(2, 3, 4), torch.randn(2, 3, 4), **{keyword: mask})
    assert not calls


@pytest.mark.parametrize("stream", ["encoder", "decoder"])
def test_deferred_stack_layout_agrees_with_connected_roles(stream):
    from emperor._validation import RecurrentSlotLayout

    cfg = (
        paired_stacks(None, True, True)
        if stream == "encoder"
        else paired_stacks(True, None, True)
    )
    if stream == "decoder":
        cfg.decoder_stack_config.layer_config.layer_model_config.cross_attention_config.batch_first_flag = None
    model = cfg.build().eval()
    tokens = torch.randn(2, 2, 8)
    with RecurrentSlotLayout.bind(2, batch_first=False):
        with pytest.raises(ValueError, match="batch_first_flag"):
            model(tokens, tokens)
    with RecurrentSlotLayout.bind(2, batch_first=True):
        assert model(tokens, tokens)[0].shape == tokens.shape


@pytest.mark.parametrize("missing", ["stack", "layer", "experts"])
def test_soft_builder_rejects_incomplete_mixture_template(missing):
    from unit.test_expert_soft_moe import expert_config, model_config

    config = model_config()
    if missing == "stack":
        config.stack_config = None
    elif missing == "layer":
        config.stack_config.layer_config = None
    else:
        config.stack_config.layer_config.layer_model_config = FeedForwardConfig()
    with pytest.raises(ValueError, match="expert"):
        SoftMoEStackBuilder(expert_config(), 3).build(config)


def test_soft_builder_binds_a_private_copy_of_the_expert_body():
    from unit.test_expert_soft_moe import expert_config, model_config

    cfg = model_config()
    template = expert_config(experts=3)
    original = cfg.stack_config.layer_config.layer_model_config
    result = SoftMoEStackBuilder(template, 3).build(cfg)
    mixture = result.stack_config.layer_config.layer_model_config
    assert mixture.num_experts == 3
    assert original.num_experts == 2
    assert mixture.expert_model_config == original.expert_model_config
    assert mixture.expert_model_config is not original.expert_model_config
    assert mixture.expert_model_config is not template.expert_model_config


@pytest.mark.parametrize(
    "field,invalid,error,message",
    [
        (
            "self_attention_config",
            FeedForwardConfig(),
            TypeError,
            "self_attention_config",
        ),
        (
            "cross_attention_config",
            FeedForwardConfig(),
            TypeError,
            "cross_attention_config",
        ),
        ("feed_forward_config", FeedForwardConfig(), ValueError, "stack_config"),
    ],
)
def test_invalid_decoder_configuration_fails_before_initializing_encoder(
    field, invalid, error, message
):
    cfg = paired_stacks(True, True, True)
    setattr(cfg.decoder_stack_config.layer_config.layer_model_config, field, invalid)
    before = torch.random.get_rng_state()
    with pytest.raises(error, match=message):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_disabled_cross_attention_ignores_masks_when_both_stacks_expand():
    cfg = paired_stacks(True, True, None)
    for stack in (cfg.encoder_stack_config, cfg.decoder_stack_config):
        stack.layer_config.sequence_expansion_config = expansion_config(
            max_new_tokens=1
        )
    model = cfg.build().eval()
    source = torch.randn(2, 3, 8)
    target = torch.randn(2, 3, 8)
    expected = model(source, target)
    actual = model(
        source,
        target,
        encoder_key_padding_mask=torch.zeros(2, 9),
        encoder_attention_mask=torch.zeros(3, 9),
    )
    torch.testing.assert_close(actual, expected)


def compressed_stacks(batch_first):
    from emperor.layers import RecurrentCompressionConfig

    source = encoder_stack(4, num_layers=1)
    target = decoder_stack(4, num_layers=1)
    source.layer_config.layer_model_config.attention_config.batch_first_flag = (
        batch_first
    )
    decoder = target.layer_config.layer_model_config
    decoder.self_attention_config.batch_first_flag = batch_first
    decoder.cross_attention_config.batch_first_flag = batch_first
    encoder = recurrent(source)
    decoder = recurrent(target)
    for stack in (encoder, decoder):
        stack.compression_config = RecurrentCompressionConfig(max_slots=2)
    return (
        TransformerConfig(encoder_stack_config=encoder, decoder_stack_config=decoder)
        .build()
        .eval()
    )


@pytest.mark.parametrize("shape", [(4, 4, 4), (2, 3, 4)])
def test_compression_rejects_an_ambiguous_batch_axis_before_routing(shape):
    model = compressed_stacks(None)
    tokens = torch.randn(*shape)
    with pytest.raises(ValueError, match="batch_first_flag"):
        model(tokens, tokens)


@pytest.mark.parametrize("batch_first", [False, True])
def test_compression_uses_explicit_or_enclosing_layout_without_mixing(batch_first):
    from emperor._validation import RecurrentSlotLayout

    torch.manual_seed(791)
    reference = compressed_stacks(batch_first)
    deferred = compressed_stacks(None)
    deferred.load_state_dict(reference.state_dict(), strict=True)
    source = torch.randn(4, 4, 4, requires_grad=True)
    target = torch.randn(4, 4, 4)
    expected = reference(source, target)
    with RecurrentSlotLayout.bind(4, batch_first=batch_first):
        actual = deferred(source, target)
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual[0][0, 0, 0], source)[0]
    other = gradient[1] if batch_first else gradient[:, 1]
    assert other.count_nonzero() == 0
    assert gradient.count_nonzero() > 0


@pytest.mark.parametrize(
    "defect,message",
    [
        ("count", "max_new_tokens"),
        ("heads", "divisible"),
        ("cross_heads", "divisible"),
        ("rope", "even attention head dimension"),
    ],
)
def test_invalid_decoder_bounds_leave_encoder_rng_untouched(defect, message):
    width = 6 if defect == "rope" else 4
    encoder = encoder_stack(width, num_layers=1)
    decoder = decoder_stack(width, num_layers=1)
    block = decoder.layer_config
    layer = block.layer_model_config
    if defect == "count":
        block.sequence_expansion_config = expansion_config(max_new_tokens=0)
    elif defect == "heads":
        layer.self_attention_config.num_heads = 3
    elif defect == "cross_heads":
        layer.cross_attention_config.num_heads = 3
    else:
        layer.self_attention_config.rotary_base = 10000.0
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=message):
        TransformerConfig(
            encoder_stack_config=encoder, decoder_stack_config=decoder
        ).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_wrong_expansion_template_fails_before_initializing_encoder():
    cfg = paired_stacks(True, True, True)
    cfg.decoder_stack_config.layer_config.sequence_expansion_config = (
        FeedForwardConfig()
    )
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="sequence_expansion_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("batch_first", [False, True])
def test_disabled_self_transformer_keeps_cross_and_final_norms(batch_first):
    from emperor.transformer import DisabledSelfAttentionConfig

    torch.manual_seed(814)
    cfg = paired_stacks(batch_first, batch_first, batch_first)
    encoder = cfg.encoder_stack_config.layer_config.layer_model_config
    decoder = cfg.decoder_stack_config.layer_config.layer_model_config
    encoder.attention_config = DisabledSelfAttentionConfig(batch_first, False)
    decoder.self_attention_config = DisabledSelfAttentionConfig(batch_first, True)
    model = cfg.build().eval()
    source = torch.randn(2, 5, 8)
    target = torch.randn(2, 3, 8)
    if not batch_first:
        source, target = source.transpose(0, 1), target.transpose(0, 1)
    output, loss = model(source, target)
    assert model.encoder_layer_norm is not None and model.decoder_layer_norm is not None
    assert output.shape == target.shape and loss.ndim == 0
    assert not torch.allclose(model(-source, target)[0], output)
    with model.encoder_model.register_forward_pre_hook(
        lambda *_: pytest.fail("self masks must reject before running the encoder")
    ):
        for name in ("source_attention_mask", "target_attention_mask"):
            with pytest.raises(ValueError, match="self-attention"):
                model(source, target, **{name: torch.zeros(3, 3)})
    encoder.attention_config.batch_first_flag = not batch_first
    with pytest.raises(ValueError, match="batch_first"):
        cfg.build()


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("causal", [True, False])
def test_recurrent_layout_discovers_disabled_self(batch_first, causal):
    from emperor._validation import RecurrentSequenceLayout
    from emperor.transformer import DisabledSelfAttentionConfig

    stack = decoder_stack(num_layers=1, include_cross_attention=False)
    layer = stack.layer_config.layer_model_config
    layer.self_attention_config = DisabledSelfAttentionConfig(batch_first, causal)
    recurrent_stack = recurrent(stack).build().eval()
    hidden = torch.randn(2, 3, 8)
    if not batch_first:
        hidden = hidden.transpose(0, 1)
    assert RecurrentSequenceLayout.block_layout(recurrent_stack, hidden) == (
        batch_first,
        causal,
    )


def test_disabled_self_does_not_relax_sequence_expansion():
    from emperor.transformer import DisabledSelfAttentionConfig

    stack = encoder_stack(4, num_layers=1)
    stack.layer_config.sequence_expansion_config = expansion_config(max_new_tokens=1)
    stack.layer_config.layer_model_config.attention_config = (
        DisabledSelfAttentionConfig(True, False)
    )
    with pytest.raises(ValueError, match="SequenceExpansion requires"):
        stack.build()
