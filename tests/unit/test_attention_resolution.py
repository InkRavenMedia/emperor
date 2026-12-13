"""Public guarantees of causal routing, layout, and resolved attention settings."""

from dataclasses import replace

import pytest
import torch

from emperor._validation import RecurrentSlotLayout
from emperor.attention import (
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from tests.support.attention import build_attention_config


def attention_template(kind=SelfAttentionConfig, **options):
    config = build_attention_config(
        kind,
        batch_size=8,
        num_heads=2,
        embedding_dim=8,
        source_sequence_length=8,
        target_sequence_length=8,
        **options,
    )
    config.batch_first_flag = False
    return config


@pytest.mark.parametrize("expert_kv", [False, True])
def test_causal_attention_rejects_global_capacity_before_initialization(expert_kv):
    config = attention_template(
        SparseTopKAttentionConfig,
        use_kv_expert_models_flag=expert_kv,
        causal_attention_mask_flag=True,
    )
    config.experts_config.capacity_factor = 0.5
    initial_state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="capacity_factor"):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), initial_state)
    replace(config, causal_attention_mask_flag=False).build()


def test_batched_inputs_require_an_authoritative_layout():
    config = attention_template()
    config.batch_first_flag = None
    layer = config.build()
    tokens = torch.randn(4, 2, 8)
    with pytest.raises(ValueError, match="batch_first_flag"):
        layer(tokens, tokens, tokens)
    with RecurrentSlotLayout.bind(4, batch_first=False):
        result = layer(tokens, tokens, tokens)[0]
    single = tokens[:, 0]
    torch.testing.assert_close(result[:, 0], layer(single, single, single)[0])


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("batch_size", [2, 4])
def test_explicit_layout_isolates_short_batches(batch_first, batch_size):
    config = replace(attention_template(), batch_first_flag=batch_first)
    layer = config.build().eval()
    tokens = torch.randn(4, batch_size, 16)[..., ::2]
    changed = tokens.clone()
    changed[:, 1] += 10

    def first_sample(sequence):
        inputs = sequence.transpose(0, 1) if batch_first else sequence
        output = layer(inputs, inputs, inputs)[0]
        return output[0] if batch_first else output[:, 0]

    torch.testing.assert_close(first_sample(tokens), first_sample(changed))


def test_template_mutation_cannot_change_an_installed_projection():
    template = attention_template()
    fused = template.build()
    template.projection_strategy = SelfAttentionProjectionStrategy.SEPARATE
    separate = template.build()
    query, context = torch.randn(2, 4, 2, 8).unbind()
    with pytest.raises(RuntimeError, match="FUSED requires"):
        fused(query, context, context)
    other_context = -context
    assert not torch.equal(
        separate(query, context, context)[0],
        separate(query, other_context, other_context)[0],
    )


@pytest.mark.parametrize("flag, error", [("False", TypeError), (True, ValueError)])
def test_invalid_memory_is_rejected_before_projection_initialization(flag, error):
    config = replace(attention_template(), source_memory_flag=flag)
    initial_state = torch.random.get_rng_state()
    with pytest.raises(error, match="source_memory"):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), initial_state)


@pytest.mark.parametrize("per_head", [False, True])
@pytest.mark.parametrize("additive", [False, True])
def test_explicit_causal_masks_also_reject_global_assignment_limits(per_head, additive):
    config = attention_template(SparseTopKAttentionConfig)
    config.experts_config.capacity_factor = 0.5
    layer = config.build()
    tokens = torch.randn(4, 2, 8)
    mask = torch.ones(4, 4, dtype=torch.bool).triu(diagonal=1)
    if additive:
        mask = torch.zeros_like(mask, dtype=tokens.dtype).masked_fill(mask, -torch.inf)
    if per_head:
        mask = mask.expand(4, -1, -1)
    with pytest.raises(ValueError, match="capacity_factor"):
        layer(tokens, tokens, tokens, attention_mask=mask)
    layer(tokens, tokens, tokens, attention_mask=torch.zeros_like(mask))


def test_override_cannot_silently_change_algorithm_or_drop_settings():
    from emperor.attention import IndependentAttentionConfig, MultiHeadAttentionConfig

    template = attention_template(IndependentAttentionConfig)
    for wrong in [SelfAttentionConfig(return_attention_weights_flag=True), object()]:
        with pytest.raises(TypeError, match="overrides"):
            template.build(wrong)
    assert template.build(MultiHeadAttentionConfig(batch_size=3)).batch_size == 3
    assert template.batch_size == 8


def test_expert_only_attention_does_not_consume_a_placeholder_stack():
    from emperor.layers import LayerStackConfig

    config = attention_template(
        SparseTopKAttentionConfig, use_kv_expert_models_flag=True
    )
    config.projection_model_config = None
    layer = config.build()
    tokens = torch.randn(4, 2, 8)
    assert layer(tokens, tokens, tokens)[0].shape == tokens.shape
    config.projection_model_config = LayerStackConfig(num_layers=-3)
    with pytest.raises(ValueError, match="projection_model_config"):
        config.build()


@pytest.mark.parametrize("route", ["sparse", "soft"])
@pytest.mark.parametrize("stack", ["scorer", "projection"])
def test_malformed_stacks_fail_without_initializing_other_projections(route, stack):
    from tests.unit.test_attention_soft_moe import attention_config

    config = (
        attention_config()
        if route == "soft"
        else attention_template(SparseTopKAttentionConfig)
    )
    experts = config.experts_config
    if stack == "projection":
        target = config.projection_model_config
    elif route == "soft":
        target = experts.router_config.model_config
    else:
        target = experts.sampler_config.router_config.model_config
    target.num_layers = -5
    initial_state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="num_layers"):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), initial_state)


def test_explicit_causal_mask_with_memory_columns_rejects_global_capacity():
    from tests.unit.test_attention_source_memory import source_memory_config

    config = attention_template(SparseTopKAttentionConfig)
    config.experts_config.capacity_factor = 0.5
    config.source_memory_flag = True
    config.source_memory_config = source_memory_config(chunk_size=2)
    layer = config.build()
    tokens = torch.randn(4, 2, 8)
    mask = torch.ones(4, 6, dtype=torch.bool).triu(diagonal=1)
    with pytest.raises(ValueError, match="capacity_factor"):
        layer(tokens, tokens, tokens, attention_mask=mask)


def test_fully_blocked_heads_do_not_imply_causal_routing():
    config = attention_template(SparseTopKAttentionConfig)
    config.experts_config.capacity_factor = 0.5
    layer = config.build()
    tokens = torch.randn(4, 2, 8)
    mask = torch.ones(4, 4, dtype=torch.bool)
    output, _, _ = layer(tokens, tokens, tokens, attention_mask=mask)
    assert torch.isfinite(output).all()


def test_noncausal_capped_attention_allows_cross_attention_and_no_mask():
    config = attention_template(SparseTopKAttentionConfig)
    config.experts_config.capacity_factor = 0.5
    layer = config.build().eval()
    query = torch.randn(3, 2, 8)
    context = torch.randn(4, 2, 8)
    output, _, _ = layer(query, context, context)
    masked, _, _ = layer(query, context, context, attention_mask=torch.zeros(3, 4))
    torch.testing.assert_close(output, masked)


@pytest.mark.parametrize("route", ["sparse", "soft"])
def test_invalid_expert_stack_does_not_initialize_bias_vectors(route):
    from tests.unit.test_attention_soft_moe import attention_config

    config = (
        attention_config()
        if route == "soft"
        else attention_template(SparseTopKAttentionConfig)
    )
    config.add_key_value_bias_flag = True
    config.experts_config.expert_model_config.num_layers = -1
    initial_state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="num_layers"):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), initial_state)


@pytest.mark.parametrize("capacity", [-1.0, float("nan")])
def test_invalid_sparse_capacity_does_not_initialize_bias_vectors(capacity):
    config = attention_template(SparseTopKAttentionConfig, add_key_value_bias_flag=True)
    config.experts_config.capacity_factor = capacity
    initial_state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="capacity_factor"):
        config.build()
    assert torch.equal(torch.random.get_rng_state(), initial_state)
