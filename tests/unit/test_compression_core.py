"""Public behavior shared by compression placements."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.attention import AttentionLayerState
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions as Scope,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterInputOrderOptions as Order,
)
from emperor.augmentations.adaptive_parameters import (
    ExponentialDecayConfig,
    MeanGroupingConfig,
)
from emperor.compression import (
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DecoderQueryOptions,
    LatentResamplerConfig,
    LocalProjectionConfig,
    PatchLayoutConfig,
    RestorationOptions,
    SoftClusterConfig,
    TokenFuserDecoderConfig,
)
from emperor.compression._projection import TokenProjection
from emperor.compression._variants.soft_slot import SoftSlotCompression
from emperor.experts import RoutingInitializationMode
from emperor.layers import LayerState, RecurrentCompressionConfig
from emperor.linears import LinearLayerConfig
from support.attention import build_attention_config
from support.layers import linear_stack_config, recurrent_config, weighted_memory_config
from support.recurrent import RecordingBlockConfig, inner_thinking_config, set_router
from tests.unit.test_compression_token_mixer import _expert_model, adaptive_projection
from tests.unit.test_recurrent_composition_config import _minimal_variant_configs


@pytest.mark.parametrize("adaptive", [False, True])
def test_native_soft_slot_preserves_sorted_masked_batch_schedule(adaptive):
    torch.manual_seed(17)
    template = adaptive_projection()
    template.input_dim = template.output_dim = 2
    scorer = template.layer_config.layer_model_config if adaptive else None
    model = (
        CompressionConfig(input_dim=2, max_slots=2, scorer_config=scorer)
        .build()
        .double()
    )
    block = template.build().double()
    reference, reference_block = deepcopy((model, block))
    values = (
        torch.arange(40, dtype=torch.double).reshape(4, 5, 2).sin().requires_grad_()
    )
    lengths = torch.tensor([5, 2, 4, 5])
    valid = torch.arange(5)[None, :] < lengths[:, None]
    actual = model(block, AttentionLayerState(values, key_padding_mask=~valid)).hidden
    expected = torch.zeros_like(values)
    for length in (2, 4, 5):
        rows = lengths == length
        expected[rows, :length] = reference(
            reference_block, LayerState(values[rows, :length])
        ).hidden
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.state_dict(), reference.state_dict())
    torch.testing.assert_close(block.state_dict(), reference_block.state_dict())
    gradients = torch.autograd.grad(
        actual.sum(),
        (values, *model.parameters(), *block.parameters()),
        allow_unused=True,
    )
    expected_gradients = torch.autograd.grad(
        expected.sum(),
        (values, *reference.parameters(), *reference_block.parameters()),
        allow_unused=True,
    )
    assert gradients[0].abs().sum() > 0
    torch.testing.assert_close(gradients, expected_gradients)


@pytest.mark.parametrize("role", ["reader", "writer", "expansion", "scorer"])
@pytest.mark.parametrize("invalid", [None, "generator", "decay", "nonlinear_generator"])
def test_nested_adaptive_template_validates_before_sibling_initialization(
    role, invalid
):
    template = adaptive_projection()
    augmentation = template.layer_config.layer_model_config.adaptive_augmentation_config
    if invalid == "generator":
        augmentation.bias_config.model_config.num_layers = 2
        augmentation.bias_config.model_config.layer_config.dropout_probability = -1.0
    elif invalid == "decay":
        augmentation.bias_config.decay_config = ExponentialDecayConfig(decay_rate=-1.0)
    elif invalid == "nonlinear_generator":
        augmentation.bias_config.model_config.layer_config.layer_model_config = (
            adaptive_projection().layer_config.layer_model_config
        )
    attention = build_attention_config(embedding_dim=4, num_heads=2)
    attention.projection_model_config = template
    if role == "reader":
        options = dict(
            option=CompressionOptions.LATENT_RESAMPLER,
            method_config=LatentResamplerConfig(attention_config=attention),
        )
    elif role == "writer":
        options = dict(
            option=CompressionOptions.LOCAL_POOL,
            decoder_config=CrossAttentionDecoderConfig(attention_config=attention),
        )
    elif role == "expansion":
        options = dict(
            option=CompressionOptions.LOCAL_PROJECTION,
            method_config=LocalProjectionConfig(decompression_model_config=template),
        )
    else:
        options = dict(
            option=CompressionOptions.SOFT_CLUSTER,
            method_config=SoftClusterConfig(scorer_config=template),
            decoder_option=DecoderOptions.TOKEN_FUSER,
        )
    config = CompressionConfig(input_dim=4, max_slots=2, **options)
    if invalid is None:
        model = config.build()
        assert (
            model(torch.nn.Identity(), LayerState(torch.randn(1, 5, 4)))
            .hidden.isfinite()
            .all()
        )
        return
    before = torch.random.get_rng_state()
    with pytest.raises((ValueError, TypeError)):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_soft_slot_preserves_initialization_and_synthetic_checkpoint():
    torch.manual_seed(27)
    original = RecurrentCompressionConfig(input_dim=2, max_slots=3).build()
    expected_next = torch.rand(1)
    checkpoint = {
        "scorer.weight_params": torch.tensor(
            [[0.3456, 0.8955, 0.4099], [0.1338, 0.8936, -0.5461]]
        ),
        "scorer.bias_params": torch.zeros(3),
    }
    torch.testing.assert_close(original.state_dict(), checkpoint, atol=5e-5, rtol=0)
    torch.manual_seed(27)
    explicit = CompressionConfig(
        option=CompressionOptions.SOFT_SLOT, max_slots=3
    ).build(CompressionConfig(input_dim=2))
    torch.testing.assert_close(torch.rand(1), expected_next, atol=0, rtol=0)
    torch.testing.assert_close(
        original.state_dict(), explicit.state_dict(), atol=0, rtol=0
    )
    explicit.load_state_dict(checkpoint, strict=True)
    state = LayerState(torch.arange(8.0).reshape(1, 4, 2))
    result = explicit(RecordingBlockConfig().build(), state)
    torch.testing.assert_close(
        result.hidden,
        torch.tensor(
            [[[5.1638, 6.1638], [5.8919, 6.8919], [5.9397, 6.9397], [5.9424, 6.9424]]]
        ),
        atol=1e-3,
        rtol=0,
    )


def test_recurrent_forward_sequence_retains_batch_for_stack_only_compression():
    block = linear_stack_config(2)
    block.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER, max_slots=3, sequence_length=5
    )
    model = replace(_minimal_variant_configs()[0], block_config=block).build().eval()
    hidden = torch.randn(4, 5, 2)
    packed = model.forward_sequence(hidden).hidden
    expected = torch.cat([model.forward_sequence(x).hidden for x in hidden.split(1)])
    torch.testing.assert_close(packed, expected)


def test_feature_compression_carries_the_wrapped_row_mask():
    mask = torch.tensor([[False], [True]])

    class RowSampler(torch.nn.Module):
        def forward(self, state):
            assert state.skip_mask is mask
            state.skip_mask = ~mask
            return state

    compressor = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE,
        input_dim=7,
        max_slots=3,
    ).build()
    state = LayerState(torch.randn(2, 7))
    state.skip_mask = mask
    result = compressor(RowSampler(), state)
    torch.testing.assert_close(result.skip_mask, ~mask)
    assert state.skip_mask is mask


@pytest.mark.parametrize("padded", [False, True])
def test_inner_thinking_recovery_uses_selected_original_position_ids(padded):
    torch.manual_seed(7)
    model = (
        inner_thinking_config(
            max_steps=2,
            initial_iterations=2,
            selection_ratio=0.5,
            compression_config=RecurrentCompressionConfig(
                option=CompressionOptions.LOCAL_POOL,
                max_slots=4,
                decoder_config=CrossAttentionDecoderConfig(
                    query_option=DecoderQueryOptions.LEARNED,
                    max_positions=8,
                ),
            ),
        )
        .build()
        .double()
        .eval()
    )
    set_router(model, 0, 1.0)
    tokens = torch.arange(16, dtype=torch.double).reshape(1, 8, 2)
    padding = torch.tensor([[False, True, False, False, False, True, False, False]])
    state = (
        AttentionLayerState(tokens, key_padding_mask=padding)
        if padded
        else LayerState(tokens)
    )
    sampled = []
    positions = []
    with (
        model.samplers[0].register_forward_hook(
            lambda _, args, out: sampled.append(out)
        ),
        model.step.compressor.decoder.query_embeddings.register_forward_pre_hook(
            lambda _, args: positions.append(args[0])
        ),
    ):
        model(state)
    assert len(positions) == 2 and len(sampled) == 1
    expected = sampled[0].indices[sampled[0].valid]
    torch.testing.assert_close(positions[1].flatten(), expected)


def test_inner_thinking_rejects_fixed_length_layer_inside_sampled_transition():
    block = linear_stack_config(2)
    block.layer_config.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER, max_slots=3, sequence_length=5
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="variable lengths"):
        inner_thinking_config(block_config=block).build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_feature_soft_slot_scores_scalars_and_restores_each_row_independently():
    torch.manual_seed(38)
    compressor = (
        CompressionConfig(
            axis=CompressionAxisOptions.FEATURE,
            input_dim=7,
            max_slots=3,
            scorer_config=LinearLayerConfig(bias_flag=False),
        )
        .build()
        .double()
    )
    values = torch.randn(4, 7, 5, dtype=torch.double).transpose(1, 2).requires_grad_()
    block = RecordingBlockConfig().build().double()
    result = compressor(block, LayerState(values, values.new_tensor(0.75)))
    assert result.loss.item() == 1
    assert compressor.scorer.weight_params.shape == (1, 3)
    scores = values.unsqueeze(-1) * compressor.scorer.weight_params
    pooled = (scores.softmax(-2) * values.unsqueeze(-1)).sum(-2)
    torch.testing.assert_close(block.calls[0].hidden, pooled)
    expected = (scores.softmax(-1) * pooled.unsqueeze(-2)).sum(-1)
    torch.testing.assert_close(result.hidden, expected)
    result.hidden[0, 0].sum().backward()
    assert values.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(values.grad.flatten(0, 1)[1:]) == 0


@pytest.mark.parametrize("mask_name", ["attention_mask", "key_padding_mask"])
def test_outer_soft_slot_cannot_hide_unsupported_masks_from_inner_mixer(mask_name):
    inner = linear_stack_config(2)
    inner.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER, max_slots=2, sequence_length=4
    )
    outer = CompressionConfig(input_dim=2, max_slots=4).build()
    hidden = torch.randn(2, 6, 2)
    mask = (
        torch.ones(6, 6, dtype=torch.bool).triu(1)
        if mask_name == "attention_mask"
        else torch.tensor([[False] * 6, [False] * 4 + [True, True]])
    )
    state = AttentionLayerState(hidden, **{mask_name: mask})
    calls = []
    with outer.scorer.register_forward_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match=mask_name):
            outer(inner.build(), state)
    assert not calls


def test_compression_override_selects_only_the_requested_variant():
    template = CompressionConfig(max_slots=2, input_dim=3)
    mixer = template.build(
        CompressionConfig(option=CompressionOptions.TOKEN_MIXER, sequence_length=7)
    )
    assert not hasattr(mixer, "scorer")
    assert template.option is None and template.sequence_length is None
    ordinary = template.build()
    assert not hasattr(ordinary, "compression_model")
    with pytest.raises(RuntimeError, match="Missing key"):
        mixer.load_state_dict(ordinary.state_dict(), strict=True)


@pytest.mark.parametrize(
    "changes, error",
    [
        (dict(input_dim=True), ValueError),
        (dict(option="SOFT_SLOT"), TypeError),
        (dict(axis="FEATURE"), TypeError),
        (dict(axis=CompressionAxisOptions.FEATURE, max_slots=8), ValueError),
        (dict(share_parameters_flag=2), TypeError),
        (dict(compression_model_config=LinearLayerConfig()), ValueError),
        (dict(option=CompressionOptions.TOKEN_MIXER, sequence_length=1), ValueError),
        (
            dict(
                option=CompressionOptions.TOKEN_MIXER, scorer_config=LinearLayerConfig()
            ),
            ValueError,
        ),
    ],
)
def test_bad_templates_fail_without_allocating_parameters(changes, error):
    template = replace(CompressionConfig(max_slots=2, input_dim=3), **changes)
    before = torch.random.get_rng_state()
    with pytest.raises(error):
        template.build()
    torch.testing.assert_close(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("decoder", list(DecoderOptions))
def test_mixer_checks_channel_sharing_before_building_an_independent_decoder(decoder):
    template = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        input_dim=4,
        max_slots=2,
        sequence_length=5,
        share_parameters_flag=True,
        decoder_option=decoder,
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="share_parameters_flag"):
        template.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize(
    "method", [CompressionOptions.TOKEN_MIXER, CompressionOptions.SOFT_SLOT]
)
def test_legacy_recovery_models_validate_before_sibling_initialization(method, append):
    invalid = LinearLayerConfig(bias_flag="no")
    if not append and method is CompressionOptions.SOFT_SLOT:
        settings = dict(decoder_config=TokenFuserDecoderConfig(scorer_config=invalid))
    elif append:
        settings = dict(
            sequence_length=5,
            generator_model_config=invalid,
            restoration_option=RestorationOptions.PRESERVE_AND_APPEND,
        )
    else:
        settings = dict(sequence_length=5, decompression_model_config=invalid)
    config = CompressionConfig(option=method, input_dim=4, max_slots=2, **settings)
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="bias_flag"):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("child", ["sparse", "soft", "weight_config", "bias_config"])
def test_custom_expansion_checks_nested_models_before_allocating_the_projection(child):
    if child in ("soft", "sparse"):
        template = _expert_model(child)
        template.stack_config.num_layers = 0
    else:
        template = adaptive_projection()
        augmentation = (
            template.layer_config.layer_model_config.adaptive_augmentation_config
        )
        getattr(augmentation, child).model_config.num_layers = 0
    config = CompressionConfig(
        input_dim=4,
        max_slots=2,
        option=CompressionOptions.LOCAL_PROJECTION,
        method_config=LocalProjectionConfig(decompression_model_config=template),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="num_layers"):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("child", ["weight_config", "bias_config"])
@pytest.mark.parametrize(
    "invalid", ["dropout", "activation", "bias", "last_bias", "width"]
)
def test_custom_expansion_checks_generator_layer_options_before_rng(child, invalid):
    template = adaptive_projection()
    augmentation = template.layer_config.layer_model_config.adaptive_augmentation_config
    generator = getattr(augmentation, child).model_config
    generator.num_layers = 2
    if invalid == "dropout":
        generator.layer_config.dropout_probability = -1.0
    elif invalid == "activation":
        generator.layer_config.activation = 4
    elif invalid == "bias":
        generator.layer_config.layer_model_config.bias_flag = 1
    elif invalid == "last_bias":
        generator.last_layer_bias_option = 1
    else:
        generator.hidden_dim = 0
    config = CompressionConfig(
        input_dim=4,
        max_slots=2,
        option=CompressionOptions.LOCAL_PROJECTION,
        method_config=LocalProjectionConfig(decompression_model_config=template),
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("role", ["scorer", "decoder"])
@pytest.mark.parametrize("order", [None, Order.SEQUENCE_FIRST])
def test_projection_grouping_checked_before_parameter_allocation(role, order):
    scorer = adaptive_projection().layer_config.layer_model_config
    scorer.adaptive_augmentation_config.grouping_config = (
        MeanGroupingConfig(scope=Scope.ROWS, group_count=1)
        if order is None
        else MeanGroupingConfig(
            scope=Scope.SEQUENCE, sequence_length=5, group_count=1, input_order=order
        )
    )
    settings = (
        dict(option=CompressionOptions.SOFT_CLUSTER, scorer_config=scorer)
        if role == "scorer"
        else dict(
            option=CompressionOptions.LOCAL_POOL,
            decoder_config=TokenFuserDecoderConfig(scorer_config=scorer),
        )
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="SEQUENCE grouping|input_order"):
        CompressionConfig(input_dim=5, max_slots=3, **settings).build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("recurrent", [False, True])
def test_nested_spatial_layout_rejected_after_sequence_compression(recurrent):
    stack = linear_stack_config(4)
    if recurrent:
        outer = recurrent_config()
        outer.input_dim = outer.output_dim = 4
        outer.block_config = stack
        inner = stack
    else:
        outer, inner = stack, stack.layer_config
    outer.compression_config = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        max_slots=5,
    )
    inner.compression_config = CompressionConfig(
        option=CompressionOptions.SUPER_TOKEN,
        max_slots=3,
        patch_layout=PatchLayoutConfig(rows=2, columns=2, prefix_tokens=1),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="patch"):
        outer.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_invalid_projection_gate_reports_the_child_configuration():
    template = linear_stack_config(4)
    template.layer_config.gate_config = LinearLayerConfig()
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match="gate_config"):
        CompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER,
            input_dim=4,
            max_slots=3,
            method_config=SoftClusterConfig(scorer_config=template),
        ).build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_custom_scorer_checks_experts_before_allocating_the_decoder():
    template = _expert_model("sparse")
    template.stack_config.layer_config.layer_model_config.num_experts = 0
    config = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        input_dim=4,
        max_slots=2,
        method_config=SoftClusterConfig(scorer_config=template),
        decoder_option=DecoderOptions.TOKEN_FUSER,
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="num_experts"):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "invalid", ["missing_sampler", "top_k", "depth", "dropout", "soft_memory"]
)
def test_scorer_preflights_expert_routing_and_inner_layers(invalid):
    template = _expert_model("soft" if invalid == "soft_memory" else "sparse")
    layer = template.stack_config.layer_config
    leaf = layer.layer_model_config
    if invalid == "soft_memory":
        layer.memory_config = weighted_memory_config(4)
    elif invalid == "depth":
        leaf.expert_model_config.num_layers = 0
    elif invalid == "dropout":
        leaf.expert_model_config.layer_config.dropout_probability = 2.0
    else:
        leaf.routing_initialization_mode = RoutingInitializationMode.SHARED
        if invalid == "top_k":
            leaf.sampler_config.top_k = 1
        else:
            leaf.sampler_config = None
    config = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        input_dim=4,
        max_slots=4,
        method_config=SoftClusterConfig(scorer_config=template),
        decoder_option=DecoderOptions.TOKEN_FUSER,
    )
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        config.build()
    assert torch.equal(before, torch.random.get_rng_state())


def test_token_mixer_rejects_mismatched_runtime_layouts_before_projection():
    mixer = CompressionConfig(
        input_dim=3,
        sequence_length=7,
        max_slots=2,
        option=CompressionOptions.TOKEN_MIXER,
    ).build()
    block = RecordingBlockConfig().build()
    with pytest.raises(ValueError, match="sequence_length"):
        mixer(block, LayerState(torch.randn(4, 6, 3)))
    with pytest.raises(ValueError, match="batch-first"):
        mixer(block, LayerState(torch.randn(7, 3)))
    block.cfg.causal_attention_mask_flag = True
    with pytest.raises(ValueError, match="causal"):
        mixer(block, LayerState(torch.randn(2, 7, 3)))
    assert not block.calls


def _grouped_block(axis, option, grouping):
    cfg = adaptive_projection()
    cfg.input_dim = cfg.output_dim = cfg.hidden_dim = 5
    cfg.layer_config.layer_model_config.adaptive_augmentation_config.grouping_config = (
        grouping
    )
    cfg.compression_config = CompressionConfig(
        axis=axis,
        option=option,
        max_slots=3,
        sequence_length=7
        if axis is CompressionAxisOptions.SEQUENCE
        and option is CompressionOptions.TOKEN_MIXER
        else None,
    )
    return cfg


@pytest.mark.parametrize(
    "axis,option",
    [
        (axis, option)
        for axis in CompressionAxisOptions
        for option in CompressionOptions
        if axis is CompressionAxisOptions.SEQUENCE or option.supports_features
    ],
)
@pytest.mark.parametrize("misconfiguration", ["ROWS", "SEQUENCE_FIRST"])
def test_wrapped_grouping_cannot_mix_images(axis, option, misconfiguration):
    grouping = MeanGroupingConfig(scope=Scope.ROWS, group_count=1)
    if misconfiguration == "SEQUENCE_FIRST":
        grouping = MeanGroupingConfig(
            scope=Scope.SEQUENCE,
            group_count=1,
            sequence_length=7,
            input_order=Order.SEQUENCE_FIRST,
        )
    cfg = _grouped_block(axis, option, grouping)
    if option is CompressionOptions.SUPER_TOKEN:
        cfg.compression_config.patch_layout = PatchLayoutConfig(
            rows=2, columns=3, prefix_tokens=1
        )
    with pytest.raises(ValueError, match=misconfiguration):
        cfg.build().eval().forward_sequence(torch.randn(2, 7, 5))


def test_wrapped_experts_reject_grouping_across_routed_rows():
    stack = _expert_model("adaptive").stack_config
    expert = stack.layer_config.layer_model_config.expert_model_config
    augmentation = expert.layer_config.layer_model_config.adaptive_augmentation_config
    augmentation.grouping_config = MeanGroupingConfig(scope=Scope.ROWS, chunk_size=2)
    compressor = CompressionConfig(input_dim=7, max_slots=3).build()
    with pytest.raises(ValueError, match="ROWS"):
        compressor.configure_block(stack)


def test_sequence_compression_rejects_dynamic_masks_before_scorer():
    compressor = CompressionConfig(input_dim=5, max_slots=3).build()
    state = LayerState(torch.randn(2, 7, 5))
    state.skip_mask = torch.ones(2, 7, 1, dtype=torch.bool)
    state.skip_mask[0, 3] = False
    calls = []
    with compressor.scorer.register_forward_hook(lambda *_: calls.append(True)):
        with pytest.raises(ValueError, match="skip_mask"):
            compressor(torch.nn.Identity(), state)
    assert not calls


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(
    "method", [method for method in CompressionOptions if method.uses_scorer]
)
def test_feature_adaptive_scorer_advances_once_per_image(grouped, method):
    scorer = adaptive_projection().layer_config.layer_model_config
    if grouped:
        scorer.adaptive_augmentation_config.grouping_config = MeanGroupingConfig(
            scope=Scope.SEQUENCE,
            sequence_length=5,
            group_count=1,
            input_order=Order.BATCH_FIRST,
        )
    cfg = linear_stack_config(5)
    cfg.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE,
        option=method,
        max_slots=3,
        scorer_config=scorer,
    )
    model = cfg.build().double()
    serial = deepcopy(model)
    hidden = torch.randn(4, 7, 5, dtype=torch.double)
    packed = model.forward_sequence(hidden).hidden
    expected = torch.cat(
        [serial.forward_sequence(image).hidden for image in hidden.split(1)]
    )
    torch.testing.assert_close(packed, expected)
    counters = [
        b.item() for name, b in model.named_buffers() if name.endswith("decay_step")
    ]
    assert counters == [3]
    torch.testing.assert_close(model.state_dict(), serial.state_dict())


def test_feature_wrapped_grouping_checks_actual_length_before_pooling():
    grouping = MeanGroupingConfig(
        scope=Scope.SEQUENCE,
        group_count=1,
        sequence_length=14,
        input_order=Order.BATCH_FIRST,
    )
    model = (
        _grouped_block(
            CompressionAxisOptions.FEATURE, CompressionOptions.SOFT_SLOT, grouping
        )
        .build()
        .eval()
    )
    with pytest.raises(ValueError, match="sequence_length"):
        model.forward_sequence(torch.randn(2, 7, 5))
    with pytest.raises(ValueError, match="sequence_length"):
        model.forward_hidden(torch.randn(14, 5))


@pytest.mark.parametrize("axis", CompressionAxisOptions)
def test_wrapped_grouping_binds_to_physical_positions_per_image(axis):
    grouping = MeanGroupingConfig(
        scope=Scope.SEQUENCE,
        group_count=1,
        sequence_length=7,
        input_order=Order.BATCH_FIRST,
    )
    model = _grouped_block(axis, CompressionOptions.SOFT_SLOT, grouping).build().eval()
    values = torch.randn(2, 7, 5, requires_grad=True)
    packed = model.forward_sequence(values).hidden
    expected = torch.cat([model.forward_sequence(x).hidden for x in values.split(1)])
    torch.testing.assert_close(packed, expected)
    packed[0].sum().backward()
    assert torch.count_nonzero(values.grad[1]) == 0


def test_fixed_layout_admission_skips_child_lookup_for_unrestricted_inputs():
    class StrictOwner(torch.nn.Module):
        def modules(self):
            raise AssertionError("unexpected child walk")

    validator = SoftSlotCompression.VALIDATOR
    compression = CompressionConfig(input_dim=2, max_slots=1).build()
    state = LayerState(hidden=torch.ones(2, 4, 2))
    self_only = StrictOwner()
    assert (
        validator.validate_fixed_sequence(
            compression, self_only, state, True, False, None
        )
        is None
    )
    with pytest.raises(ValueError, match="batch-first"):
        validator.validate_fixed_sequence(compression, self_only, state, False, True, 3)
    with pytest.raises(ValueError, match="sequence_length=3, got 4"):
        validator.validate_fixed_sequence(compression, self_only, state, True, False, 3)


def test_token_projection_template_validation_precedes_build_and_substitution():
    class RejectingValidator(TokenProjection.VALIDATOR):
        @staticmethod
        def validate_projection_template(config):
            raise RuntimeError("projection template")

    class RejectingProjection(TokenProjection):
        VALIDATOR = RejectingValidator

    source = LinearLayerConfig()
    before = deepcopy(source)
    with pytest.raises(RuntimeError, match="projection template"):
        RejectingProjection(2, True, False).prepare(source, 4, 2)
    assert source == before


def test_scorer_validation_rejects_input_before_output_without_rng_use():
    scorer = LinearLayerConfig(input_dim=3, output_dim=5)
    before = torch.get_rng_state().clone()
    validator = SoftSlotCompression.VALIDATOR
    with pytest.raises(ValueError, match="scorer input_dim must be 2, got 3"):
        validator.validate_scorer(scorer, 2, 4)
    assert torch.equal(before, torch.get_rng_state())
    assert validator.validate_scorer(LinearLayerConfig(), 2, 4) is None
