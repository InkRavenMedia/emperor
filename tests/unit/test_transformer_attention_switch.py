"""Configuration switches inside a real Transformer layer with unchanged channel paths."""

from dataclasses import replace

import pytest
import torch

from emperor import attention
from emperor.layers import AdditiveResidualConfig
from tests.support.attention import build_attention_config, make_projection_model_config
from tests.unit.test_transformer_adaptive_grouping import decoder_config, encoder_config


def _attention(family, *, length=4, causal=False):
    family = getattr(attention, family)
    if issubclass(family, attention.TokenMixerConfig):
        cfg = family(
            embedding_dim=4,
            sequence_length=4,
            batch_first_flag=True,
            causal_attention_mask_flag=causal,
        )
        if isinstance(cfg, attention.LearnedTokenMixerConfig):
            cfg.projection_model_config = make_projection_model_config(bias_flag=False)
        if isinstance(
            cfg, (attention.RecurrentMixerConfig, attention.DynamicConvolutionConfig)
        ):
            cfg.num_heads = 2
        return cfg
    return build_attention_config(
        family,
        embedding_dim=4,
        num_heads=2,
        batch_size=2,
        target_sequence_length=4,
        source_sequence_length=length,
        batch_first_flag=True,
        causal_attention_mask_flag=causal,
        self_attention_projection_strategy=attention.SelfAttentionProjectionStrategy.SEPARATE,
    )


@pytest.mark.parametrize(
    "family,causal",
    [
        ("LinearAttentionConfig", False),
        ("LinearAttentionConfig", True),
        ("PerformerAttentionConfig", True),
        ("DifferentialAttentionConfig", False),
        ("SynthesizerAttentionConfig", True),
        ("LinformerAttentionConfig", False),
        ("FourierMixerConfig", False),
        ("GMLPMixerConfig", False),
        ("DepthwiseMixerConfig", True),
        ("DynamicConvolutionConfig", True),
        ("HyenaMixerConfig", True),
        ("MambaMixerConfig", True),
        ("RetentionConfig", True),
        ("GatedDeltaNetConfig", True),
    ],
)
def test_transformer_preserves_feed_forward_and_uses_selected_variant(family, causal):
    torch.manual_seed(899)
    cfg = _attention(family, causal=causal)
    base = decoder_config() if causal else encoder_config(grouped_feed_forward=False)
    layer = replace(
        base, **{"self_attention_config" if causal else "attention_config": cfg}
    ).build()
    assert type(layer.self_attention_model) is cfg.registry_owner()
    assert layer.feed_forward_layer.causal_prefix_flag is causal
    x = torch.randn(2, 4, 4, requires_grad=True)
    mask = torch.tensor([[False, False, True, False], [False] * 4])
    result, loss = layer(
        x, **{"key_padding_mask" if causal else "source_key_padding_mask": mask}
    )
    assert result.shape == x.shape
    assert loss.ndim == 0 and loss.isfinite()
    value = (result * torch.randn_like(x)).sum() + loss
    gradients = torch.autograd.grad(value, (x, *layer.parameters()))
    assert all(grad.isfinite().all() for grad in gradients)
    if causal:
        alternate = x.detach().clone()
        alternate[:, 3] += torch.arange(4)
        after = layer(alternate, key_padding_mask=mask)[0]
        torch.testing.assert_close(result[:, :3], after[:, :3], rtol=2e-5, atol=1e-6)


@pytest.mark.parametrize(
    "family",
    [
        "LinearAttentionConfig",
        "PerformerAttentionConfig",
        "DifferentialAttentionConfig",
        "LinformerAttentionConfig",
        "SynthesizerAttentionConfig",
        "SelfAttentionConfig",
    ],
)
def test_transformer_decoder_cross_attention_consumes_rectangular_memory(family):
    torch.manual_seed(308)
    config = _attention(family, length=5)
    if isinstance(config, attention.SelfAttentionConfig):
        config.num_key_value_heads = 1
    template = decoder_config(cross_attention_config=config)
    layer = replace(template, residual_config=AdditiveResidualConfig()).build()
    assert type(layer.cross_attention_model) is config.registry_owner()
    memory = torch.randn(2, 5, 4, requires_grad=True)
    x = torch.randn(2, 3, 4, requires_grad=True)
    mask = torch.tensor([[False, True, False, False, False], [True] * 5])
    out, loss = layer(x, encoder_output=memory, encoder_padding_mask=mask)
    objective = (out * torch.randn_like(out)).sum() + loss
    gx, source = torch.autograd.grad(objective, (x, memory))
    assert gx.count_nonzero() and gx.isfinite().all() and source.isfinite().all()
    assert source[~mask].count_nonzero() and not source[mask].count_nonzero()


@pytest.mark.parametrize(
    "family", ["DepthwiseMixerConfig", "GMLPMixerConfig", "RetentionConfig"]
)
def test_self_only_transform_rejected_for_cross_before_construction(family):
    cfg = decoder_config(cross_attention_config=_attention(family, length=5))
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="self-processing only"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "option",
    [
        {"window_radius": 1},
        {"rotary_base": 100.0},
        {"projection_strategy": attention.SelfAttentionProjectionStrategy.FUSED},
    ],
)
def test_self_tied_score_policy_rejected_for_cross(option):
    cfg = replace(_attention("SelfAttentionConfig", length=5), **option)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="cross-attention"):
        decoder_config(cross_attention_config=cfg).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_implicit_local_window_blocks_unmasked_grouped_feed_forward():
    cfg = encoder_config()
    cfg.attention_config.window_radius = 0
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="window"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_position_only_cross_read_is_target_invariant_without_a_residual():
    config = _attention("SynthesizerAttentionConfig", length=5)
    layer = decoder_config(cross_attention_config=config).build()
    source = torch.randn(2, 5, 4)
    first, second = torch.randn(2, 2, 3, 4)
    torch.testing.assert_close(
        layer(first, source), layer(second, source), atol=0, rtol=0
    )


def test_rotary_validation_uses_projected_width_per_query_head():
    cfg = encoder_config(grouped_feed_forward=False)
    cfg.attention_config.num_key_value_heads = 1
    cfg.attention_config.query_key_projection_dim = 6
    cfg.attention_config.rotary_base = 100.0
    with pytest.raises(ValueError, match="even"):
        cfg.build()


@pytest.mark.parametrize("kind", ["LinearAttentionConfig", "PerformerAttentionConfig"])
def test_causal_summary_cannot_use_distinct_encoder_memory(kind):
    cross = _attention(kind, length=5, causal=True)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="cross-attention"):
        decoder_config(cross_attention_config=cross).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_public_attention_families_are_discoverable_per_transformer_role():
    from typing import get_args

    encoder = set(get_args(attention.AttentionVariants.Bidirectional))
    causal = set(get_args(attention.AttentionVariants.Causal))
    cross = set(get_args(attention.AttentionVariants.Cross))
    assert encoder | causal == set(get_args(attention.AttentionVariants.SelfProcessing))
    assert encoder - causal == {
        attention.FourierMixerConfig,
        attention.MixerAttentionConfig,
        attention.LinformerAttentionConfig,
    }
    assert causal - encoder == {
        attention.RetentionConfig,
        attention.GatedDeltaNetConfig,
        attention.MambaMixerConfig,
        attention.HyenaMixerConfig,
    }
    assert cross == {
        attention.SelfAttentionConfig,
        attention.IndependentAttentionConfig,
        attention.SparseTopKAttentionConfig,
        attention.LinearAttentionConfig,
        attention.PerformerAttentionConfig,
        attention.LinformerAttentionConfig,
        attention.SynthesizerAttentionConfig,
        attention.DifferentialAttentionConfig,
    }
    assert encoder & causal == {
        attention.SelfAttentionConfig,
        attention.SparseTopKAttentionConfig,
        attention.SoftMixtureAttentionConfig,
        attention.LinearAttentionConfig,
        attention.PerformerAttentionConfig,
        attention.SynthesizerAttentionConfig,
        attention.DifferentialAttentionConfig,
        attention.GMLPMixerConfig,
        attention.DepthwiseMixerConfig,
        attention.DynamicConvolutionConfig,
    }


@pytest.mark.parametrize("role", ["encoder", "self", "cross"])
@pytest.mark.parametrize(
    "family",
    ["DifferentialAttentionConfig", "LinearAttentionConfig", "SelfAttentionConfig"],
)
def test_parent_and_child_feature_widths_agree_before_layer_construction(role, family):
    cfg = _attention(family)
    cfg.embedding_dim = 8
    if role == "encoder":
        owner = replace(
            encoder_config(grouped_feed_forward=False), attention_config=cfg
        )
    elif role == "self":
        owner = replace(decoder_config(), self_attention_config=cfg)
    else:
        owner = decoder_config(cross_attention_config=cfg)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="embedding_dim"):
        owner.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    ("family", "attribute", "value"),
    [
        ("PerformerAttentionConfig", "feature_count", 0),
        ("SelfAttentionConfig", "num_key_value_heads", 3),
        ("LinearAttentionConfig", "epsilon", -1.0),
        ("DifferentialAttentionConfig", "rms_epsilon", -1.0),
        ("LinformerAttentionConfig", "rank", 0),
        ("SynthesizerAttentionConfig", "query_offset", -1),
    ],
)
def test_bad_cross_settings_reject_before_initializing_self_sibling(
    family, attribute, value
):
    cross = replace(_attention(family, length=5), **{attribute: value})
    cfg = decoder_config(cross_attention_config=cross)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=attribute):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "family",
    ["LinearAttentionConfig", "PerformerAttentionConfig", "LinformerAttentionConfig"],
)
def test_bad_cross_pair_mask_rejects_before_running_decoder_dropout(family):
    cfg = decoder_config(cross_attention_config=_attention(family, length=5))
    cfg.dropout_probability = 0.25
    layer = cfg.build().train()
    target = torch.randn(2, 4, 4)
    source = torch.randn(2, 5, 4)
    calls = []

    def record(module, args):
        calls.append(module)

    before = torch.random.get_rng_state()
    with layer.self_attention_model.register_forward_pre_hook(record):
        with pytest.raises(ValueError, match="pair|attention_mask"):
            layer(
                target,
                source,
                encoder_attention_mask=torch.zeros(4, 5, dtype=torch.bool),
            )
    assert not calls
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("causal", [True, False])
def test_synthesizer_must_not_advance_the_causal_frontier_at_aligned_positions(causal):
    cfg = _attention("SynthesizerAttentionConfig", causal=causal)
    cfg.query_offset = 1
    base = decoder_config() if causal else encoder_config(grouped_feed_forward=False)
    layer = replace(
        base, **{"self_attention_config" if causal else "attention_config": cfg}
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="query_offset"):
        layer.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("with_source", [False, True])
@pytest.mark.parametrize("additive", [False, True])
def test_bad_target_padding_rejects_before_running_decoder_siblings(
    with_source, additive
):
    from tests.unit.test_attention_projection_roles import plain_config

    cross = plain_config(attention.SparseTopKAttentionConfig)
    cross.experts_config.capacity_factor = 0.5
    cfg = decoder_config(cross_attention_config=cross)
    cfg.dropout_probability = 0.25
    layer = cfg.build().train()
    q, source = torch.randn(2, 3, 4), torch.randn(2, 4, 4)
    padding = torch.tensor([[False, True, True], [False, False, True]])
    if additive:
        padding = torch.zeros_like(padding, dtype=q.dtype).masked_fill(
            padding, -torch.inf
        )
    source_padding = torch.zeros(2, 4, dtype=torch.bool) if with_source else None
    calls = []

    def record(module, args):
        calls.append(module)

    before = torch.random.get_rng_state()
    with layer.self_attention_model.register_forward_pre_hook(record):
        with pytest.raises(ValueError, match="cross-attention queries"):
            layer(
                q, source, key_padding_mask=padding, encoder_padding_mask=source_padding
            )
    assert not calls
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "coupling", ["capacity", "branch", "nested_capacity", "nested_branch"]
)
def test_causal_self_attention_forbids_coupled_cross_queries(coupling):
    from tests.unit.test_attention_sparse_isolation import (
        configure_coupling,
        sparse_config,
    )

    cross = sparse_config()
    configure_coupling(cross, coupling)
    cfg = decoder_config(cross_attention_config=cross)
    cfg.self_attention_config.causal_attention_mask_flag = True
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"independent token routing.*experts_config"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("coupling", ["branch", "capacity"])
def test_masked_target_queries_cannot_couple_through_sparse_cross_routing(coupling):
    from tests.unit.test_attention_sparse_isolation import (
        configure_coupling,
        sparse_config,
    )

    cross = sparse_config()
    configure_coupling(cross, coupling)
    layer = decoder_config(cross_attention_config=cross).build().eval()
    source = torch.randn(2, 5, 4)
    q = torch.randn(2, 4, 4)
    triangle = torch.ones(4, 4, dtype=torch.bool).triu(diagonal=1)
    events = []

    def record(module, args):
        events.append(module)

    with layer.self_attention_model.register_forward_pre_hook(record):
        with pytest.raises(
            ValueError, match="independent token routing|capacity_factor"
        ):
            layer(q, source, attention_mask=triangle)
    assert not events
    valid, _ = layer(q, source, attention_mask=torch.zeros_like(triangle))
    assert valid.isfinite().all()


@pytest.mark.parametrize("coupling", ["capacity", "branch", "nested_branch"])
@pytest.mark.parametrize("restriction", ["whole", "additive", "per_sample", "per_head"])
def test_fully_excluded_self_edges_cannot_bypass_cross_query_isolation(
    coupling, restriction
):
    from tests.unit.test_attention_sparse_isolation import (
        configure_coupling,
        sparse_config,
    )

    cross = sparse_config()
    cross.experts_config.weighted_parameters_flag = True
    configure_coupling(cross, coupling)
    cfg = decoder_config(cross_attention_config=cross)
    cfg.residual_config = AdditiveResidualConfig()
    layer = cfg.build().train()
    target, source = torch.randn(2, 4, 4), torch.randn(2, 5, 4)
    if restriction == "whole":
        mask = torch.ones(4, 4, dtype=torch.bool)
    elif restriction == "additive":
        mask = torch.full((4, 4), -torch.inf)
    else:
        mask = torch.zeros(4, 4, 4, dtype=torch.bool)
        mask[:2] = True
        if restriction == "per_head":
            mask[1] = False
            mask[2] = True
    calls = []

    def record(module, args):
        calls.append(module)

    before = torch.random.get_rng_state()
    with layer.self_attention_model.register_forward_pre_hook(record):
        with pytest.raises(
            ValueError, match="independent token routing|capacity_factor"
        ):
            layer(target, source, attention_mask=mask)
    assert not calls and torch.equal(before, torch.random.get_rng_state())
    bias = torch.full(mask.shape, -0.5)
    valid, _ = layer(target, source, attention_mask=bias)
    assert valid.isfinite().all()


def _disabled(*, batch_first=True, causal=False):
    from emperor.transformer import DisabledSelfAttentionConfig

    return DisabledSelfAttentionConfig(
        batch_first_flag=batch_first, causal_attention_mask_flag=causal
    )


@pytest.mark.parametrize("role", ["encoder", "decoder", "cross"])
@pytest.mark.parametrize("position", ["BEFORE", "AFTER", "DISABLED"])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("swiglu", [True, False])
def test_disabled_self_runs_only_retained_sublayers(role, position, residual, swiglu):
    from emperor.layers import LayerNormPositionOptions
    from emperor.transformer import (
        SwiGLUFeedForwardConfig,
        TransformerDecoderLayerState,
        TransformerEncoderLayerState,
    )

    torch.manual_seed(361)
    cross = (
        _attention("IndependentAttentionConfig", length=5) if role == "cross" else None
    )
    if role == "encoder":
        cfg = encoder_config(grouped_feed_forward=False)
        cfg.attention_config = _disabled()
    else:
        cfg = decoder_config(cross_attention_config=cross)
        cfg.self_attention_config = _disabled(causal=True)
    cfg.layer_norm_position = LayerNormPositionOptions[position]
    cfg.dropout_probability = 0.3
    if residual:
        cfg.residual_config = AdditiveResidualConfig()
    if swiglu:
        cfg.feed_forward_config = SwiGLUFeedForwardConfig(hidden_dim=7)
    layer = cfg.build().train()
    assert layer.self_attention_layer is None and layer.self_attention_model is None
    assert all("self_attention" not in name for name, _ in layer.named_modules())
    assert all("self_attention" not in key for key in layer.state_dict())
    x = torch.randn(2, 3, 4, requires_grad=True)
    memory = torch.randn(2, 5, 4, requires_grad=True)
    source_padding = torch.tensor([[False] * 5, [False] * 4 + [True]])
    target_padding = torch.tensor([[False] * 3, [False, True, False]])
    pair_mask = torch.zeros(3, 5, dtype=torch.bool)
    pair_mask[:, 1] = True
    if role == "encoder":
        state = TransformerEncoderLayerState(hidden=x, key_padding_mask=target_padding)
        inputs = dict(source_key_padding_mask=target_padding)
    else:
        state = TransformerDecoderLayerState(
            hidden=x,
            target_key_padding_mask=target_padding,
            encoder_output=memory,
            encoder_padding_mask=source_padding,
            cross_attention_mask=pair_mask,
        )
        inputs = dict(key_padding_mask=target_padding)
        if cross is not None:
            inputs.update(
                encoder_output=memory,
                encoder_padding_mask=source_padding,
                encoder_attention_mask=pair_mask,
            )
    rng = torch.random.get_rng_state()
    output, loss = layer(x, **inputs)
    after = torch.random.get_rng_state()
    torch.random.set_rng_state(rng)
    if cross is not None:
        state = layer.cross_attention_layer(state)
    expected = layer.feed_forward_layer(state)
    torch.testing.assert_close(output, expected.hidden, atol=0, rtol=0)
    torch.testing.assert_close(loss, expected.loss)
    assert torch.equal(after, torch.random.get_rng_state())
    assert output.isfinite().all() and loss.ndim == 0 and loss.isfinite()
    sources = (x, memory) if cross is not None else (x,)
    gradients = torch.autograd.grad(
        (output * torch.randn_like(output)).sum() + loss,
        (*sources, *layer.parameters()),
    )
    assert all(gradient.isfinite().all() for gradient in gradients)
    if cross is not None:
        assert (
            gradients[1].count_nonzero()
            and not gradients[1][source_padding].count_nonzero()
        )
        assert not gradients[1][:, 1].count_nonzero()


def test_explicit_partial_override_and_strict_state_round_trip():
    from emperor.transformer import TransformerEncoderLayerConfig

    cfg = encoder_config(grouped_feed_forward=False)
    partial = TransformerEncoderLayerConfig(attention_config=_disabled())
    off = cfg.build(partial)
    assert isinstance(cfg.attention_config, attention.SelfAttentionConfig)
    restored = off.cfg.build(TransformerEncoderLayerConfig(dropout_probability=0.1))
    assert restored.self_attention_layer is None
    restored.load_state_dict(off.state_dict(), strict=True)
    x = torch.randn(2, 3, 4)
    torch.testing.assert_close(restored.eval()(x), off(x))
    torch.manual_seed(23)
    default = cfg.build()
    torch.manual_seed(23)
    enabled = restored.cfg.build(cfg)
    torch.testing.assert_close(
        default.state_dict(), enabled.state_dict(), rtol=0, atol=0
    )
    default.load_state_dict(enabled.state_dict(), strict=True)
    for source, target in [(off, enabled), (enabled, off)]:
        with pytest.raises(RuntimeError, match="self_attention"):
            target.load_state_dict(source.state_dict(), strict=True)


@pytest.mark.parametrize("bad_flag", ["batch_first_flag", "causal_attention_mask_flag"])
def test_disabled_self_requires_explicit_boolean_flags(bad_flag):
    cfg = decoder_config()
    cfg.self_attention_config = replace(_disabled(), **{bad_flag: 1})
    with pytest.raises(TypeError, match=bad_flag):
        cfg.build()


def test_disabled_self_is_neither_a_mechanism_nor_a_cross_option():
    disabled = _disabled()
    assert not isinstance(disabled, attention.AttentionVariants.SelfProcessing)
    with pytest.raises(NotImplementedError):
        disabled.build()
    with pytest.raises(TypeError, match="cross_attention_config"):
        decoder_config(cross_attention_config=disabled).build()
    with pytest.raises(ValueError, match="self_attention_config"):
        replace(decoder_config(), self_attention_config=None).build()


@pytest.mark.parametrize("batch_first", [False, True])
def test_disabled_self_preflights_masks_before_siblings(batch_first):
    cross = _attention("IndependentAttentionConfig", length=5)
    cross.batch_first_flag = batch_first
    cfg = decoder_config(cross_attention_config=cross)
    cfg.self_attention_config = _disabled(batch_first=batch_first, causal=True)
    cfg.dropout_probability = 0.25
    layer = cfg.build().train()
    target, memory = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    if not batch_first:
        target, memory = target.transpose(0, 1), memory.transpose(0, 1)
    padding = torch.zeros(2, 3)
    invalid = (
        (target, dict(attention_mask=torch.zeros(3, 3)), "self-attention"),
        (target, dict(key_padding_mask=padding.T), "shape"),
        (target, dict(key_padding_mask=padding.long()), "Boolean"),
        (target, dict(key_padding_mask=padding - 1), "0/-inf"),
        (target, dict(key_padding_mask=padding.to("meta")), "device"),
        (target.long(), {}, "floating"),
        (target[None], {}, "rank"),
        (torch.tensor(0.0), {}, "rank"),
    )
    before = torch.random.get_rng_state()
    for tokens, kwargs, message in invalid:
        with pytest.raises((ValueError, RuntimeError, TypeError), match=message):
            layer(tokens, memory, **kwargs)
    for source, message in [
        (torch.tensor(0.0), "rank"),
        (memory.double(), "dtypes"),
        (memory.to("meta"), "devices"),
        (memory.long(), "floating"),
    ]:
        with pytest.raises((ValueError, RuntimeError, TypeError), match=message):
            layer(target, source)
    assert torch.equal(torch.random.get_rng_state(), before)
    padding[0, 1] = -torch.inf
    assert layer(target, memory, key_padding_mask=padding)[0].isfinite().all()


@pytest.mark.parametrize(
    "coupling", ["capacity", "branch", "nested_capacity", "nested_branch"]
)
@pytest.mark.parametrize("role", ["encoder", "decoder", "cross"])
def test_disabled_causal_self_rejects_row_coupling_before_initialization(
    role, coupling
):
    from tests.support.attention import make_mixture_of_experts_model_config
    from tests.unit.test_attention_sparse_isolation import (
        configure_coupling,
        sparse_config,
    )

    sparse = sparse_config()
    configure_coupling(sparse, coupling)
    if role == "encoder":
        cfg = encoder_config(grouped_feed_forward=False)
        cfg.attention_config = _disabled(causal=True)
    else:
        cfg = decoder_config(cross_attention_config=sparse if role == "cross" else None)
        cfg.self_attention_config = _disabled(causal=True)
    if role != "cross":
        model = make_mixture_of_experts_model_config(4, 4)
        model.stack_config.layer_config.layer_model_config = sparse.experts_config
        cfg.feed_forward_config.stack_config = model
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="independent token routing"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_disabled_self_keeps_noncausal_grouping_guards():
    cfg = replace(encoder_config(), attention_config=_disabled())
    layer = cfg.build()
    x = torch.randn(2, 4, 4)
    assert layer(x)[0].shape == x.shape
    with pytest.raises(ValueError, match="all-valid"):
        layer(x, source_key_padding_mask=torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="grouping"):
        replace(cfg, attention_config=_disabled(causal=True)).build()


def test_disabled_self_counts_each_live_router_loss_once():
    from tests.support.attention import make_mixture_of_experts_model_config
    from tests.unit.test_attention_sparse_isolation import sparse_config

    cross = sparse_config()
    cross.experts_config.sampler_config.zero_centred_loss_weight = 0.1
    cfg = decoder_config(cross_attention_config=cross)
    cfg.self_attention_config = _disabled(causal=True)
    mixture = make_mixture_of_experts_model_config(4, 4, num_layers=1)
    leaf = mixture.stack_config.layer_config.layer_model_config
    leaf.sampler_config.zero_centred_loss_weight = 0.1
    cfg.feed_forward_config.stack_config = mixture
    torch.manual_seed(321)
    layer = cfg.build().eval()
    observed = []

    def capture(module, args, outputs):
        observed.append(outputs[-1])

    with (
        layer.cross_attention_model.register_forward_hook(capture),
        layer.feed_forward_model.register_forward_hook(capture),
    ):
        output, loss = layer(torch.randn(2, 3, 4), torch.randn(2, 5, 4))
    assert output.isfinite().all() and loss.ndim == 0
    assert len(observed) == 2 and all(value > 0 for value in observed)
    torch.testing.assert_close(loss, sum(observed))
    gradients = torch.autograd.grad(loss, observed)
    assert all(gradient.item() == 1 for gradient in gradients)


def test_disabled_self_keeps_cross_mask_restrictions_and_causal_prefix():
    from tests.unit.test_expert_soft_moe import feed_forward_config

    cross = _attention("IndependentAttentionConfig", length=5, causal=True)
    cfg = decoder_config(cross_attention_config=cross)
    cfg.self_attention_config = _disabled(causal=False)
    cfg.feed_forward_config = feed_forward_config(4)
    layer = cfg.build()
    assert layer.feed_forward_layer.causal_prefix_flag
    target, memory = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
    with pytest.raises(ValueError, match="Soft MoE.*pairwise"):
        layer(target, memory, encoder_attention_mask=torch.zeros(3, 5))
    with pytest.raises(ValueError, match="rank-three"):
        layer(target[0], memory[0])


@pytest.mark.parametrize("role", ["residual", "expert"])
def test_disabled_causal_self_rejects_nested_grouping(role):
    from emperor.layers import ActivationOptions, WeightedResidualConfig
    from tests.support.attention import make_mixture_of_experts_model_config
    from tests.unit.test_transformer_adaptive_grouping import grouped_feed_forward_stack

    cfg = replace(decoder_config(), self_attention_config=_disabled(causal=True))
    if role == "residual":
        cfg.residual_config = WeightedResidualConfig(
            coefficient_activation=ActivationOptions.SIGMOID,
            model_config=grouped_feed_forward_stack(),
        )
    else:
        mixture = make_mixture_of_experts_model_config(4, 4)
        leaf = mixture.stack_config.layer_config.layer_model_config
        leaf.expert_model_config = grouped_feed_forward_stack()
        cfg.feed_forward_config.stack_config = mixture
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="grouping"):
        cfg.build()
    assert torch.equal(before, torch.random.get_rng_state())
