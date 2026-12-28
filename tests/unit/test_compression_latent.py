"""Learned latent reads and independent original-position cross-attention writes."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from emperor.attention import (
    AttentionLayerState,
    DifferentialAttentionConfig,
    GMLPMixerConfig,
    IndependentAttentionConfig,
    LinearAttentionConfig,
    LinformerAttentionConfig,
    PerformerAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
)
from emperor.compression import (
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DecoderQueryOptions,
    LatentResamplerConfig,
    LocalPoolConfig,
)
from emperor.layers import LayerState
from emperor.linears import LinearLayerConfig
from support.attention import (
    build_attention_config,
    make_adaptive_projection_model_config,
    make_projection_model_config,
)
from support.recurrent import RecordingBlockConfig


def _latent(width=4, slots=3, **reader):
    return CompressionConfig(
        option=CompressionOptions.LATENT_RESAMPLER,
        input_dim=width,
        max_slots=slots,
        method_config=LatentResamplerConfig(**reader),
    )


def test_native_output_queries_are_call_local_between_latent_reads():
    model = _latent().build().double()
    x = torch.randn(2, 7, 4, dtype=torch.float64)
    slots, _, context = model._compress(x, LayerState)
    model._compress(x[:, :2], LayerState)
    restored, _ = model._decompress(slots.square(), context, LayerState)
    expected = _attention(model.decoder.attention.model, x, slots.square())
    torch.testing.assert_close(restored, expected)


def _attention(model, query, source):
    """Direct projection, softmax and head concatenation reference."""
    heads = model.num_heads
    head_dim = query.size(-1) // heads
    weights = model.in_proj_weight.chunk(3)
    biases = model.in_proj_bias.chunk(3)
    query, key, value = [
        F.linear(x, w, b).unflatten(-1, (heads, head_dim)).transpose(1, 2)
        for x, w, b in zip((query, source, source), weights, biases, strict=True)
    ]
    scores = query @ key.transpose(-2, -1) / head_dim**0.5
    values = (scores.softmax(-1) @ value).transpose(1, 2).flatten(-2)
    return F.linear(values, model.out_proj.weight, model.out_proj.bias)


@pytest.mark.parametrize("length", [1, 2, 7])
def test_projected_latent_refinement_processes_only_the_learned_slots(length):
    torch.manual_seed(14)
    model = _latent(num_heads=2, read_iterations=2).build().double()
    block = RecordingBlockConfig().build().double()
    with torch.no_grad():
        block.scale.fill_(-0.75)
    x = torch.randn(2, 4, length, dtype=torch.double).transpose(1, 2).requires_grad_()
    state = LayerState(x, x.new_tensor(0.5))
    result = model(block, state)
    slots = model.latents[: min(3, length)].expand(2, -1, -1)
    for _ in range(2):
        slots = slots + _attention(model.reader.model, slots, x)
    assert len(block.calls) == 1
    torch.testing.assert_close(block.calls[0].hidden, slots)
    expected = _attention(model.decoder.attention.model, x, slots * block.scale)
    torch.testing.assert_close(result.hidden, expected)
    assert result.loss.item() == 0.75
    assert state.hidden is x
    inputs = (x, block.scale, *model.parameters())
    actual_grads = torch.autograd.grad(result.hidden.square().sum(), inputs)
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    torch.testing.assert_close(actual_grads, expected_grads)
    assert actual_grads[1].abs() > 0


@pytest.mark.parametrize(
    "device", ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
)
def test_vit_sized_latents_preserve_independent_values_and_gradients_across_calls(
    device,
):
    torch.manual_seed(127)
    model = (
        _latent(
            width=32,
            slots=32,
            num_heads=4,
            output_config=CrossAttentionDecoderConfig(
                query_option=DecoderQueryOptions.LEARNED, max_positions=101, num_heads=2
            ),
        )
        .build()
        .to(device=device, dtype=torch.double)
    )
    block = RecordingBlockConfig().build().to(device=device, dtype=torch.double)
    x = torch.randn(3, 101, 32, dtype=torch.double, device=device, requires_grad=True)
    weight = torch.randn_like(x)
    result = model(block, LayerState(x)).hidden
    assert block.calls[0].hidden.shape == (3, 32, 32)
    model(block, LayerState(x[:, :5]))
    changed = x.detach().clone()
    changed[0] += 10
    reordered = model(block, LayerState(changed.flip(0))).hidden.flip(0)
    torch.testing.assert_close(result[1:], reordered[1:])
    independent = torch.stack([model(block, LayerState(row)).hidden for row in x])
    torch.testing.assert_close(result, independent)
    inputs = (x, block.scale, *model.parameters())
    gradients = torch.autograd.grad(result, inputs, weight)
    reference = torch.autograd.grad(independent, inputs, weight)
    torch.testing.assert_close(gradients, reference)
    assert all(gradient.isfinite().all() for gradient in gradients)


@pytest.mark.parametrize("option", list(DecoderQueryOptions))
def test_cross_attention_restores_by_original_position_after_compacting_padding(option):
    torch.manual_seed(27)
    config = CompressionConfig(
        input_dim=5,
        max_slots=2,
        decoder_option=DecoderOptions.CROSS_ATTENTION,
        decoder_config=CrossAttentionDecoderConfig(
            query_option=option,
            max_positions=6 if option is DecoderQueryOptions.LEARNED else None,
        ),
    )
    model = config.build().double()
    block = RecordingBlockConfig().build().double()
    x = torch.randn(3, 6, 5, dtype=torch.double, requires_grad=True)
    valid = torch.tensor(
        [[1, 0, 0, 1, 1, 0], [0, 1, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0]],
        dtype=torch.bool,
    )
    state = AttentionLayerState(x, key_padding_mask=~valid)
    result = model(block, state)
    assert len(block.calls) == 1
    assert block.calls[0].hidden.shape == (2, 2, 5)
    positions = valid.nonzero()[:, 1].reshape(2, 3)
    queries = x[valid].view(2, 3, 5)
    if option is DecoderQueryOptions.LEARNED:
        queries = model.decoder.query_embeddings.weight[positions]
    elif option is DecoderQueryOptions.POSITIONAL:
        queries = torch.stack(
            [
                (positions.double() / 10000 ** (2 * (i // 2) / 5)).cos()
                if i % 2
                else (positions.double() / 10000 ** (i / 5)).sin()
                for i in range(5)
            ],
            dim=-1,
        )
    expected = _attention(model.decoder.attention.model, queries, block.calls[0].hidden)
    torch.testing.assert_close(result.hidden[valid], expected.flatten(0, 1))
    assert not result.hidden[~valid].count_nonzero()
    result.hidden.square().sum().backward()
    assert not x.grad[~valid].count_nonzero()
    if option is DecoderQueryOptions.LEARNED:
        active = model.decoder.query_embeddings.weight.grad.abs().sum(-1) > 0
        torch.testing.assert_close(active, valid.any(0))


@pytest.mark.parametrize(
    ("attention_type", "batch_first"),
    [
        (IndependentAttentionConfig, None),
        (LinformerAttentionConfig, False),
        (PerformerAttentionConfig, True),
        (SelfAttentionConfig, False),
        (SparseTopKAttentionConfig, True),
    ],
)
def test_custom_attention_is_independent_preserves_templates_and_counts_each_loss(
    attention_type, batch_first
):
    torch.manual_seed(29)
    template = build_attention_config(
        config_class=attention_type,
        num_heads=2,
        embedding_dim=4,
        batch_first_flag=batch_first,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.FUSED_KEY_VALUE,
    )
    template.projection_model_config = make_adaptive_projection_model_config(
        num_layers=2, hidden_dim=7
    )
    config = _latent(
        read_iterations=2,
        attention_config=template,
        output_config=CrossAttentionDecoderConfig(attention_config=template),
    )
    original = deepcopy(config)
    model = config.build().eval()
    assert config == original
    reader = model.reader.model
    writer = model.decoder.attention.model
    assert type(reader) is type(writer) is template.registry_owner()
    assert reader.cfg.projection_model_config == template.projection_model_config
    assert not set(reader.parameters()).intersection(writer.parameters())
    calls = []

    def attach_auxiliary(module, args, output):
        calls.append((module, args[0].shape, args[1].shape))
        assert args[1] is args[2]
        return *output[:2], output[0].new_tensor(0.125)

    reader.register_forward_hook(attach_auxiliary)
    writer.register_forward_hook(attach_auxiliary)
    block = RecordingBlockConfig().build()
    x = torch.randn(2, 6, 4, requires_grad=True)
    result = model(block, LayerState(x, x.new_tensor(0.5)))
    query = (3, 2, 4) if batch_first is False else (2, 3, 4)
    source = (6, 2, 4) if batch_first is False else (2, 6, 4)
    assert calls == [(reader, query, source)] * 2 + [(writer, source, query)]
    assert result.loss.item() == 0.5 + 0.25 + 3 * 0.125
    result.hidden[0].square().sum().backward()
    assert x.grad[0].abs().sum() > 0
    assert not x.grad[1].count_nonzero()
    assert model.latents.grad.abs().sum() > 0
    assert config == original


@pytest.mark.parametrize("attention_type", [None, IndependentAttentionConfig])
def test_repeated_prefixes_and_mixed_precision_preserve_causality(attention_type):
    torch.manual_seed(13)
    template = (
        build_attention_config(
            config_class=attention_type, embedding_dim=4, num_heads=2
        )
        if attention_type
        else None
    )
    model = (
        _latent(
            attention_config=template,
            output_config=CrossAttentionDecoderConfig(
                query_option=DecoderQueryOptions.POSITIONAL, attention_config=template
            ),
        )
        .build()
        .eval()
    )
    x = torch.randn(2, 6, 4, requires_grad=True)
    mask = torch.ones(6, 6, dtype=torch.bool).triu(1)
    block = RecordingBlockConfig().build()
    result = model(block, AttentionLayerState(x, attention_mask=mask))
    expected = torch.cat(
        [model(block, LayerState(x[:, :i])).hidden[:, -1:] for i in range(1, 7)],
        dim=1,
    )
    torch.testing.assert_close(result.hidden, expected)
    result.hidden[0, 2].sum().backward()
    assert x.grad[0, :3].abs().sum() > 0
    assert not x.grad[0, 3:].count_nonzero()
    assert not x.grad[1].count_nonzero()
    changed = x.detach().clone()
    changed[:, 3:] *= -7
    second = model(block, AttentionLayerState(changed, attention_mask=mask))
    torch.testing.assert_close(second.hidden[:, :3], result.hidden[:, :3])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = model(block, LayerState(x)).hidden
    reference = model(block, LayerState(x)).hidden
    torch.testing.assert_close(mixed.float(), reference, rtol=0.03, atol=0.01)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"read_iterations": False}, "read_iterations"),
        ({"read_iterations": 0}, "read_iterations"),
        ({"num_heads": True}, "num_heads"),
        ({"num_heads": 3}, "num_heads"),
        ({"attention_config": object()}, "attention_config"),
        (
            {"attention_config": build_attention_config(embedding_dim=8)},
            "embedding_dim",
        ),
        (
            {
                "attention_config": build_attention_config(
                    config_class=SelfAttentionConfig, embedding_dim=4
                )
            },
            "FUSED",
        ),
        (
            {
                "attention_config": build_attention_config(
                    embedding_dim=4, causal_attention_mask_flag=True
                )
            },
            "causal_attention_mask_flag",
        ),
        ({"output_config": CrossAttentionDecoderConfig(num_heads=0)}, "num_heads"),
        ({"output_config": CrossAttentionDecoderConfig(max_positions=1)}, "LEARNED"),
        (
            {
                "output_config": CrossAttentionDecoderConfig(
                    query_option=DecoderQueryOptions.LEARNED
                )
            },
            "max_positions",
        ),
        (
            {"output_config": CrossAttentionDecoderConfig(query_option=1)},
            "query_option",
        ),
    ],
)
def test_invalid_cross_attention_fails_before_initialization(changes, message):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=message):
        _latent(**changes).build()
    torch.testing.assert_close(before, torch.random.get_rng_state())


@pytest.mark.parametrize("reader", [True, False])
def test_token_mixers_are_not_cross_attention_templates(reader):
    mixer = GMLPMixerConfig()
    config = (
        _latent(attention_config=mixer)
        if reader
        else _latent(output_config=CrossAttentionDecoderConfig(attention_config=mixer))
    )
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="attention_config.*independent queries"):
        config.build()
    torch.testing.assert_close(before, torch.random.get_rng_state())


def test_learned_query_capacity_counts_physical_positions():
    template = CrossAttentionDecoderConfig(
        query_option=DecoderQueryOptions.LEARNED, max_positions=5
    )
    model = replace(
        _latent(),
        decoder_option=DecoderOptions.CROSS_ATTENTION,
        decoder_config=template,
    ).build()
    block = RecordingBlockConfig().build()
    x = torch.randn(1, 6, 4)
    with pytest.raises(ValueError, match="max_positions"):
        model(block, LayerState(x))
    with pytest.raises(ValueError, match="max_positions"):
        model(block, AttentionLayerState(x, key_padding_mask=torch.arange(6)[None] < 2))
    assert not block.calls
    assert model(block, LayerState(x[:, :5])).hidden.shape == (1, 5, 4)


def test_custom_decoder_binds_only_parent_dimensions_and_accepts_explicit_overrides():
    torch.manual_seed(89)
    attention = replace(
        build_attention_config(
            query_key_projection_dim=6,
            value_projection_dim=2,
            batch_first_flag=False,
        ),
        source_sequence_length=None,
        embedding_dim=None,
        num_heads=None,
        target_dtype=torch.float64,
    )
    template = CrossAttentionDecoderConfig(
        num_heads=1,
        query_option=DecoderQueryOptions.LEARNED,
        max_positions=8,
        attention_config=attention,
    )
    original = deepcopy(template)
    overrides = CrossAttentionDecoderConfig(input_dim=4, max_slots=3, num_heads=2)
    decoder = template.build(overrides)
    clone = template.build(overrides)
    clone.load_state_dict(decoder.state_dict(), strict=True)
    child = decoder.attention.model
    assert child.cfg == replace(
        attention, source_sequence_length=3, embedding_dim=4, num_heads=2
    )
    x = torch.randn(2, 8, 4)
    source = torch.randn(2, 3, 4)
    output, loss = decoder(x, source, None, LayerState)
    assert output.dtype == x.dtype
    assert loss is None
    query = decoder.query_embeddings.weight[:, None, :].expand(-1, 2, -1).double()
    values = source.transpose(0, 1).double()
    expected, _, _ = child(query, values, values)
    torch.testing.assert_close(output, expected.transpose(0, 1).float())
    torch.testing.assert_close(output, clone(x, source, None, LayerState)[0])
    assert template == original
    with pytest.raises(ValueError, match="max_positions"):
        decoder.VALIDATOR.validate_length(decoder.cfg, 9)
    with pytest.raises(ValueError, match="max_slots"):
        decoder(x, x, None, LayerState)
    with pytest.raises(ValueError, match="positions"):
        decoder(x, source, torch.arange(8), LayerState)


def test_reader_uses_independent_attention_projection_roles():
    template = replace(
        build_attention_config(
            embedding_dim=4,
            num_heads=2,
            query_key_projection_dim=6,
            value_projection_dim=2,
        ),
        target_sequence_length=None,
        projection_model_config=None,
        query_model_config=LinearLayerConfig(bias_flag=False),
        key_model_config=make_projection_model_config(num_layers=2, hidden_dim=7),
        value_model_config=make_adaptive_projection_model_config(),
        output_model_config=LinearLayerConfig(bias_flag=True),
    )
    model = _latent(attention_config=template).build()
    reader = model.reader.model
    assert reader.cfg.target_sequence_length == 3
    assert reader.projector.query_model.weight_params.shape == (4, 6)
    assert reader.projector.query_model.bias_params is None
    assert reader.projector.output_model.weight_params.shape == (2, 4)
    assert len(reader.projector.key_model) == 2
    result = model(RecordingBlockConfig().build(), LayerState(torch.randn(2, 7, 4)))
    result.hidden.square().sum().backward()
    for role in ("query", "key", "value", "output"):
        projection = getattr(reader.projector, f"{role}_model")
        assert any(p.grad.abs().sum() > 0 for p in projection.parameters())
    assert template.target_sequence_length is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"query_key_projection_dim": 2}, "query_key_projection_dim"),
        ({"value_projection_dim": 2}, "value_projection_dim"),
        ({"rotary_base": 10000.0}, "rotary_base"),
        ({"window_radius": 0}, "window_radius"),
        ({"entmax_alpha": 1.5}, "entmax_alpha"),
        ({"target_sequence_length": 2}, "target_sequence_length"),
        ({"source_memory_flag": True}, "source_memory_flag"),
        ({"source_memory_flag": 0}, "source_memory_flag"),
        (
            {"source_memory_config": LinearLayerConfig()},
            "source_memory_config|AttentionSourceMemoryConfig",
        ),
        (
            {
                "projection_strategy": SelfAttentionProjectionStrategy.FUSED_KEY_VALUE,
                "key_model_config": LinearLayerConfig(bias_flag=False),
            },
            "key_model_config",
        ),
        (
            {
                "projection_model_config": replace(
                    make_projection_model_config(),
                    compression_config=CompressionConfig(max_slots=2),
                )
            },
            "flattened attention projection rows",
        ),
    ],
)
def test_incompatible_projection_cannot_consume_decoder_rng(changes, message):
    attention = build_attention_config(
        config_class=SelfAttentionConfig,
        embedding_dim=4,
        num_heads=2,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
    )
    template = _latent(attention_config=replace(attention, **changes))
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=message):
        template.build()
    torch.testing.assert_close(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "kind,settings",
    [
        (DifferentialAttentionConfig, dict(dropout_probability=0.1)),
        (LinearAttentionConfig, dict(zero_attention_flag=True)),
    ],
)
def test_reader_uses_complete_attention_validation_before_writer_allocation(
    kind, settings
):
    reader = build_attention_config(
        config_class=kind, embedding_dim=4, num_heads=2, **settings
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match="dropout_probability|zero attention|zero_attention_flag"
    ):
        _latent(attention_config=reader).build()
    torch.testing.assert_close(before, torch.random.get_rng_state())


def test_writer_capacity_uses_actual_local_group_count():
    writer = build_attention_config(
        embedding_dim=4,
        num_heads=2,
        target_sequence_length=7,
        source_sequence_length=2,
    )
    model = CompressionConfig(
        input_dim=4,
        max_slots=5,
        sequence_length=7,
        option=CompressionOptions.LOCAL_POOL,
        method_config=LocalPoolConfig(group_size=4),
        decoder_config=CrossAttentionDecoderConfig(attention_config=writer),
    ).build()
    block = RecordingBlockConfig().build()
    output = model(block, LayerState(torch.randn(1, 7, 4)))
    assert block.calls[0].hidden.shape == (1, 2, 4)
    assert output.hidden.shape == (1, 7, 4)


@pytest.mark.parametrize("target,source", [(3, 5), (7, 2)])
def test_fixed_writer_capacity_rejected_before_projection(target, source):
    writer = build_attention_config(
        embedding_dim=4,
        num_heads=2,
        target_sequence_length=target,
        source_sequence_length=source,
    )
    config = CompressionConfig(
        input_dim=4,
        max_slots=5,
        sequence_length=7,
        option=CompressionOptions.TOKEN_MIXER,
        decoder_config=CrossAttentionDecoderConfig(attention_config=writer),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="sequence_length"):
        config.build()
    torch.testing.assert_close(before, torch.random.get_rng_state())
