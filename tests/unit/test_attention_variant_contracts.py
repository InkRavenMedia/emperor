"""Construction and runtime boundaries between attention variants."""

import pytest
import torch

from emperor.attention import (
    MixerAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from emperor.attention._runtime import MultiHeadAttentionInputs
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    SumGroupingConfig,
)
from emperor.embedding.relative import DynamicPositionalBiasConfig
from tests.support.attention import (
    build_attention_config,
    make_experts_config,
    make_projection_model_config,
)
from tests.unit.test_attention_adaptive_grouping import grouped_projection_model_config
from tests.unit.test_attention_soft_moe import attention_config as soft_attention_config


def rotary_config(*, embedding_dim=8, **options):
    config = build_attention_config(
        SelfAttentionConfig,
        embedding_dim=embedding_dim,
        num_heads=2,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
        **options,
    )
    config.rotary_base = 10000.0
    return config


@pytest.mark.parametrize("base", [True, "10000", float("nan"), float("inf"), 0, -1.0])
def test_rotary_base_requires_a_finite_positive_number(base):
    config = rotary_config()
    config.rotary_base = base
    with pytest.raises(ValueError, match="rotary_base must be finite and positive"):
        config.build()


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"embedding_dim": 6}, "even attention head dimension"),
        (
            {"relative_positional_embedding_config_cls": DynamicPositionalBiasConfig},
            "relative positional logits",
        ),
        ({"zero_attention_flag": True}, "synthetic key/value positions"),
        ({"add_key_value_bias_flag": True}, "synthetic key/value positions"),
    ],
)
def test_rotary_rejects_incompatible_position_settings(options, reason):
    with pytest.raises(ValueError, match=reason):
        rotary_config(**options).build()


@pytest.mark.parametrize("static_input", ["static_k", "static_v"])
def test_rotary_rejects_cached_positions(static_input):
    model = rotary_config().build()
    tokens = torch.randn(5, 2, 8)
    cache = torch.randn(4, 5, 4)
    with pytest.raises(ValueError, match="static KV positions"):
        model(tokens, tokens, tokens, **{static_input: cache})


def test_rotary_requires_one_sequence_even_with_separate_projections():
    model = rotary_config().build()
    query = torch.randn(5, 2, 8)
    context = query.clone()
    with pytest.raises(ValueError, match="same full sequence"):
        model(query, context, context)


def test_mixer_rejects_self_attention_overrides():
    config = MixerAttentionConfig(
        embedding_dim=8,
        sequence_length=5,
        batch_first_flag=True,
        mixing_model_config=make_projection_model_config(),
    )
    with pytest.raises(TypeError, match="Mixer attention overrides"):
        config.build(SelfAttentionConfig(embedding_dim=8))


def test_sparse_shared_keys_and_values_require_a_projection_template():
    config = build_attention_config(SparseTopKAttentionConfig)
    config.projection_model_config = None
    with pytest.raises(ValueError, match="Shared key/value projections require"):
        config.build()


def test_soft_attention_rejects_sparse_experts():
    config = soft_attention_config(experts_config=make_experts_config(8, 8))
    with pytest.raises(TypeError, match="SoftMixtureOfExpertsConfig"):
        config.build()


def test_soft_attention_requires_a_slot_router():
    config = soft_attention_config()
    config.experts_config.router_config = None
    with pytest.raises(ValueError, match="router_config is required"):
        config.build()


def grouped_projection(grouping):
    projection = grouped_projection_model_config()
    adaptive_layer = projection.layer_config.layer_model_config
    adaptive_layer.adaptive_augmentation_config.grouping_config = grouping
    return projection


def test_token_projections_reject_cross_sample_row_grouping():
    config = build_attention_config(SelfAttentionConfig)
    config.projection_model_config = grouped_projection(
        SumGroupingConfig(
            scope=AdaptiveParameterGroupingScopeOptions.ROWS, group_count=2
        )
    )
    with pytest.raises(ValueError, match="requires SEQUENCE grouping"):
        config.build()


def test_grouping_cannot_assume_a_sequence_length_before_layout_resolution():
    config = build_attention_config(SelfAttentionConfig)
    config.projection_model_config = grouped_projection_model_config()
    model = config.build()
    tokens = torch.randn(4, 2, 12)
    inputs = MultiHeadAttentionInputs(query=tokens, key=tokens, value=tokens)
    with pytest.raises(RuntimeError, match="resolved runtime layout"):
        model.VALIDATOR.validate_grouping_forward_inputs(model, inputs)


def test_causal_soft_attention_rejects_context_sharing_in_the_router():
    config = soft_attention_config(causal_attention_mask_flag=True)
    config.experts_config.router_config.model_config = grouped_projection(
        SumGroupingConfig(
            scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
            sequence_length=5,
            chunk_size=2,
        )
    )
    with pytest.raises(
        ValueError, match="grouping is unsupported for causal attention"
    ):
        config.build()


def test_grouped_soft_projections_ignore_padding_in_outputs_and_gradients():
    projection = grouped_projection(
        SumGroupingConfig(
            scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
            input_order=AdaptiveParameterInputOrderOptions.SEQUENCE_FIRST,
            sequence_length=5,
            chunk_size=2,
        )
    )
    model = soft_attention_config(projection_model_config=projection).build().eval()
    padding = torch.tensor([[False, True, False, False, True], [True] * 5])
    tokens = torch.randn(2, 5, 8)
    padded = tokens.masked_fill(padding.unsqueeze(-1), torch.nan).requires_grad_()
    output, _, _ = model(padded, padded, padded, k_padding_mask=padding)
    with torch.no_grad():
        expected, _, _ = model(tokens, tokens, tokens, k_padding_mask=padding)
    torch.testing.assert_close(output, expected)
    assert output[padding].count_nonzero() == 0
    output.square().sum().backward()
    assert torch.isfinite(padded.grad).all()
    assert padded.grad[padding].count_nonzero() == 0
    assert padded.grad[~padding].count_nonzero() > 0
