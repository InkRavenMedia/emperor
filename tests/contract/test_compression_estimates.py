"""Compare the preflight increment with parameters registered on real compressors."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from emperor.attention import (
    AttentionScoreOptions,
    DifferentialAttentionConfig,
    IndependentAttentionConfig,
    LinformerAttentionConfig,
    PerformerAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
    SynthesizerAttentionConfig,
    SynthesizerModeOptions,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
)
from emperor.compression import (
    Compression,
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DecoderQueryOptions,
    DynamicChunkConfig,
    LatentResamplerCompressionConfig,
    LatentResamplerConfig,
    LocalPoolConfig,
    LocalPoolOptions,
    LocalProjectionCompressionConfig,
    LocalProjectionConfig,
    OptimalTransportConfig,
    SoftClusterCompressionConfig,
    SoftClusterConfig,
    SuperTokenCompressionConfig,
    SuperTokenConfig,
    TokenFuserDecoderConfig,
    TokenMergeConfig,
)
from emperor.embedding.relative import DynamicPositionalBiasConfig
from emperor.halting import HaltingHiddenStateModeOptions, SoftHaltingConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
    MirroredLayerStackConfig,
    NormalizationOptions,
    ParallelGateConfig,
    WeightedResidualConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import InspectionError, InspectionRequest, inspect_model
from model_runtime.inspection.preflight import preflight_inspection_configuration
from model_runtime.packages import ModelPackage
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from support.adaptive_generation import weight_mixture_config
from support.attention import (
    build_attention_config,
    make_mixture_of_experts_model_config,
    make_projection_model_config,
    make_recurrent_projection_model_config,
)
from support.layers import weighted_memory_config


def test_inspection_rejects_projection_depth_before_resolving_layer_templates():
    package = model_package("vit/linear")
    assert package is not None
    config = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        max_slots=3,
        method_config=SoftClusterConfig(
            scorer_config=make_projection_model_config(257, 7)
        ),
    )
    with pytest.raises(InspectionError, match="num_layers"):
        preflight_inspection_configuration(
            package,
            {"stack_compression_config": config},
            package.default_preset,
        )


def test_inspection_bounds_performer_features_before_allocating_projection():
    package = model_package("vit/linear")
    assert package is not None
    reader = build_attention_config(
        config_class=PerformerAttentionConfig, embedding_dim=32
    )
    reader.feature_count = 2**31
    config = CompressionConfig(
        option=CompressionOptions.LATENT_RESAMPLER,
        max_slots=3,
        method_config=LatentResamplerConfig(attention_config=reader),
    )
    with pytest.raises(InspectionError, match="feature_count"):
        preflight_inspection_configuration(
            package,
            {"stack_compression_config": config},
            package.default_preset,
        )


@pytest.mark.parametrize("size, neighbors, copies", [(256, 65_536, 1), (64, 128, 4)])
def test_super_token_neighborhood_storage_checked_without_building_model(
    size, neighbors, copies
):
    package = model_package("vit/linear")
    assert package is not None
    config = CompressionConfig(
        option=CompressionOptions.SUPER_TOKEN,
        max_slots=size * size + 1,
        method_config=SuperTokenConfig(neighbors=neighbors),
    )
    settings = dict(
        image_height=size,
        image_patch_size=1,
        stack_num_layers=copies,
        layer_compression_config=config,
    )
    bound = package.build_configuration(config_overrides=settings)
    with pytest.raises(InspectionError, match="neighborhood"):
        preflight_inspection_configuration(
            package,
            settings,
            package.default_preset,
            effective_configuration=bound,
        )


@pytest.mark.parametrize("reader", [True, False])
def test_performer_projection_storage_includes_layer_copies(reader):
    package = model_package("vit/linear")
    assert package is not None
    attention = build_attention_config(
        config_class=PerformerAttentionConfig, embedding_dim=32, num_heads=1
    )
    attention.feature_count = 16_384
    config = CompressionConfig(
        option=CompressionOptions.LATENT_RESAMPLER,
        max_slots=3,
        method_config=LatentResamplerConfig(
            attention_config=attention if reader else None,
            output_config=CrossAttentionDecoderConfig(
                attention_config=None if reader else attention
            ),
        ),
    )
    settings = dict(
        image_patch_size=14, stack_num_layers=2, layer_compression_config=config
    )
    bound = package.build_configuration(config_overrides=settings)
    with pytest.raises(InspectionError, match="Performer"):
        preflight_inspection_configuration(
            package,
            settings,
            package.default_preset,
            effective_configuration=bound,
        )


def _counts(
    name: str = "vit/linear",
    *,
    base: dict[str, int | bool] | None = None,
    **settings: CompressionConfig | bool,
) -> tuple[int, int]:
    package = model_package(name)
    assert package is not None
    preset = package.default_preset
    if base is None:
        base = {"image_patch_size": 14} if name == "vit/linear" else {}
    plain = package.build_configuration(preset, config_overrides=base)
    baseline = preflight_inspection_configuration(
        package, base, preset, effective_configuration=plain
    )
    overrides = base | settings
    config = package.build_configuration(preset, config_overrides=overrides)
    estimate = preflight_inspection_configuration(
        package, overrides, preset, effective_configuration=config
    )
    model = package.build_model(config)
    compressors = [child for child in model.modules() if isinstance(child, Compression)]
    assert compressors
    parameters = {param for child in compressors for param in child.parameters()}
    return estimate - baseline, sum(param.numel() for param in parameters)


@pytest.mark.parametrize("method", CompressionOptions)
@pytest.mark.parametrize("decoder", [None, *DecoderOptions])
def test_method_and_decoder_budget_only_registered_components(method, decoder):
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            max_slots=3, option=method, decoder_option=decoder
        )
    )
    assert estimate == actual


@pytest.mark.parametrize(
    ("method", "settings"),
    [
        (
            CompressionOptions.SOFT_CLUSTER,
            SoftClusterConfig(scorer_config=make_projection_model_config(2, 11)),
        ),
        (
            CompressionOptions.OPTIMAL_TRANSPORT,
            OptimalTransportConfig(scorer_config=LinearLayerConfig(bias_flag=False)),
        ),
        (
            CompressionOptions.LOCAL_POOL,
            LocalPoolConfig(pooling=LocalPoolOptions.LEARNED, group_size=5),
        ),
        (
            CompressionOptions.SUPER_TOKEN,
            SuperTokenConfig(
                similarity_model_config=make_projection_model_config(2, 13)
            ),
        ),
        (
            CompressionOptions.TOKEN_MERGE,
            TokenMergeConfig(
                similarity_model_config=LinearLayerConfig(bias_flag=False)
            ),
        ),
        (
            CompressionOptions.DYNAMIC_CHUNK,
            DynamicChunkConfig(
                boundary_model_config=make_projection_model_config(2, 7)
            ),
        ),
        (CompressionOptions.LATENT_RESAMPLER, LatentResamplerConfig(read_iterations=3)),
    ],
)
def test_custom_method_and_fuser_models_are_independent(method, settings):
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=method,
            max_slots=3,
            method_config=settings,
            decoder_config=TokenFuserDecoderConfig(
                scorer_config=make_projection_model_config(2, 17, bias_flag=False),
                mix_slots_flag=True,
            ),
        )
    )
    assert estimate == actual


@pytest.mark.parametrize(
    "spec",
    [
        SoftClusterCompressionConfig(
            max_slots=3, scorer_config=make_projection_model_config(2, 11)
        ),
        LocalProjectionCompressionConfig(
            max_slots=3,
            group_size=2,
            compression_model_config=make_projection_model_config(2, 11),
            decompression_model_config=make_projection_model_config(2, 13),
        ),
        SuperTokenCompressionConfig(
            max_slots=3,
            neighbors=2,
            similarity_model_config=make_projection_model_config(2, 13),
        ),
        LatentResamplerCompressionConfig(
            max_slots=3,
            num_heads=2,
            output_config=CrossAttentionDecoderConfig(
                query_option=DecoderQueryOptions.LEARNED,
                max_positions=5,
            ),
        ),
    ],
)
def test_concrete_configs_count_custom_models_on_both_sides(spec):
    estimate, actual = _counts(stack_compression_config=spec)
    assert estimate == actual


def test_feature_axis_and_nested_local_projection_use_effective_group_width():
    estimate, actual = _counts(
        "linears/linear",
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            max_slots=11,
            method_config=LocalPoolConfig(pooling=LocalPoolOptions.LEARNED),
        ),
        layer_compression_config=CompressionConfig(
            option=CompressionOptions.LOCAL_PROJECTION,
            max_slots=4,
            method_config=LocalProjectionConfig(
                compression_model_config=make_projection_model_config(2, 13),
                decompression_model_config=LinearLayerConfig(bias_flag=False),
            ),
        ),
    )
    assert estimate == actual


@pytest.mark.parametrize("name", ["vit/linear", "gpt/linear", "transformer/linear"])
def test_clustered_model_counts_only_instantiated_neurons_and_independent_stages(name):
    nucleus = {}
    if name != "gpt/linear":
        nucleus = {
            "cluster_nucleus_compression_flag": True,
            "cluster_nucleus_compression_config": CompressionConfig(
                max_slots=5,
                option=CompressionOptions.SPECTRAL,
                decoder_option=DecoderOptions.CROSS_ATTENTION,
            ),
        }
    estimate, actual = _counts(
        name,
        base={
            "cluster_flag": True,
            "cluster_x_axis_total_neurons": 3,
            "cluster_initial_x_axis_total_neurons": 2,
            "cluster_y_axis_total_neurons": 2,
            "cluster_z_axis_total_neurons": 1,
        },
        stack_compression_config=CompressionConfig(
            max_slots=3, option=CompressionOptions.LOCAL_PROJECTION
        ),
        layer_compression_config=CompressionConfig(
            max_slots=2,
            option=CompressionOptions.DYNAMIC_CHUNK,
            decoder_option=DecoderOptions.TOKEN_FUSER,
        ),
        **nucleus,
    )
    assert 0 < actual == estimate


@pytest.mark.parametrize("mirrored", [False, True])
def test_projection_budget_respects_final_bias_and_layer_postprocessing(mirrored):
    projection = make_projection_model_config(3, 11, bias_flag=False)
    if mirrored:
        projection = MirroredLayerStackConfig(
            num_layers=3,
            hidden_dim=11,
            layer_config=projection.layer_config,
            apply_output_postprocessing_flag=False,
        )
    projection.layer_config.layer_norm_position = LayerNormPositionOptions.BEFORE
    projection.layer_config.normalization = NormalizationOptions.LAYER_NORM
    projection.layer_config.gate_config = ParallelGateConfig(
        model_config=LinearLayerConfig(bias_flag=False),
    )
    projection.last_layer_bias_option = LastLayerBiasOptions.ENABLED
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER,
            max_slots=3,
            method_config=SoftClusterConfig(scorer_config=projection),
        )
    )
    assert estimate == actual


def test_auxiliary_models_of_a_shared_recurrent_projection_count_once():
    projection = make_recurrent_projection_model_config()
    projection.recurrent_layer_norm_position = LayerNormPositionOptions.BEFORE
    projection.residual_config = WeightedResidualConfig(
        coefficient_activation=ActivationOptions.SIGMOID,
        model_config=LinearLayerConfig(bias_flag=False),
    )
    stack = make_projection_model_config(2, 32)
    stack.shared_memory_config = weighted_memory_config(32)
    stack.shared_halting_config = SoftHaltingConfig(
        min_steps=1,
        threshold=0.999,
        ponder_cost_weight=1.0,
        hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
    )
    projection.block_config = stack
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.TOKEN_MERGE,
            max_slots=3,
            method_config=TokenMergeConfig(similarity_model_config=projection),
        )
    )
    assert estimate == actual


@pytest.mark.parametrize("reader", [True, False])
@pytest.mark.parametrize("variant", ["cosine", "grouped", "synthesizer"])
def test_attention_counts_inherited_heads_and_slot_capacity(reader, variant):
    template = build_attention_config(
        config_class=(
            SynthesizerAttentionConfig
            if variant == "synthesizer"
            else SelfAttentionConfig
        ),
        embedding_dim=32,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.SEPARATE,
    )
    template.num_heads = None
    if reader:
        template.target_sequence_length = None
    else:
        template.source_sequence_length = None
    if variant == "synthesizer":
        template.mode = SynthesizerModeOptions.QUERY_CONDITIONED
    elif variant == "grouped":
        template.num_key_value_heads = 1
    else:
        template.score_mode = AttentionScoreOptions.COSINE
    settings = (
        dict(
            option=CompressionOptions.LATENT_RESAMPLER,
            method_config=LatentResamplerConfig(num_heads=4, attention_config=template),
        )
        if reader
        else dict(
            option=CompressionOptions.SOFT_CLUSTER,
            decoder_config=CrossAttentionDecoderConfig(
                num_heads=4, attention_config=template
            ),
        )
    )
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(max_slots=3, **settings)
    )
    assert estimate == actual
    assert template.num_heads is None


@pytest.mark.parametrize("reader", [True, False])
@pytest.mark.parametrize(
    "kind,shared",
    [
        (DifferentialAttentionConfig, None),
        (LinformerAttentionConfig, False),
        (LinformerAttentionConfig, True),
    ],
)
def test_attention_counts_per_head_parameters(reader, kind, shared):
    config = build_attention_config(config_class=kind, embedding_dim=32, num_heads=4)
    if isinstance(config, LinformerAttentionConfig):
        config.share_heads_flag = shared
        config.rank = 2 if shared else None
        # A writer inherits the slot budget when no source length is supplied.
        if not reader:
            config.source_sequence_length = None
    settings = (
        dict(
            option=CompressionOptions.LATENT_RESAMPLER,
            method_config=LatentResamplerConfig(attention_config=config),
        )
        if reader
        else dict(
            option=CompressionOptions.SOFT_CLUSTER,
            decoder_config=CrossAttentionDecoderConfig(attention_config=config),
        )
    )
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(max_slots=3, **settings)
    )
    assert estimate == actual


@pytest.mark.parametrize(
    "attention_type",
    [IndependentAttentionConfig, SelfAttentionConfig, SparseTopKAttentionConfig],
)
def test_latent_reads_and_writes_count_custom_attention_projections_once(
    attention_type,
):
    reader = build_attention_config(
        config_class=attention_type,
        embedding_dim=32,
        add_key_value_bias_flag=True,
        relative_positional_embedding_config_cls=DynamicPositionalBiasConfig,
        self_attention_projection_strategy=SelfAttentionProjectionStrategy.FUSED_KEY_VALUE,
    )
    reader.projection_model_config = make_projection_model_config(2, 9)
    writer = build_attention_config(
        embedding_dim=32,
        query_key_projection_dim=12,
        value_projection_dim=20,
    )
    writer.value_model_config = make_projection_model_config(3, 11, bias_flag=False)
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.LATENT_RESAMPLER,
            max_slots=3,
            method_config=LatentResamplerConfig(
                read_iterations=4,
                attention_config=reader,
                output_config=CrossAttentionDecoderConfig(
                    attention_config=writer,
                    query_option=DecoderQueryOptions.LEARNED,
                    max_positions=13,
                ),
            ),
        ),
    )
    assert estimate == actual


def test_expert_score_projection_includes_router_and_expert_stack_depth():
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER,
            max_slots=3,
            method_config=SoftClusterConfig(
                scorer_config=make_mixture_of_experts_model_config(32, 3, num_layers=1)
            ),
        )
    )
    assert estimate == actual


def test_nested_adaptive_banks_are_budgeted_in_scorer_and_attention():
    scorer = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=weight_mixture_config(
                input_dim=None, output_dim=None, num_experts=19
            )
        ),
    )
    attention = build_attention_config(embedding_dim=32)
    attention.projection_model_config.layer_config.layer_model_config = scorer
    estimate, actual = _counts(
        stack_compression_config=CompressionConfig(
            option=CompressionOptions.SOFT_CLUSTER,
            max_slots=3,
            method_config=SoftClusterConfig(scorer_config=scorer),
            decoder_config=CrossAttentionDecoderConfig(attention_config=attention),
        )
    )
    assert 19 * (32 * 3 + 4 * 32**2) < actual <= estimate


@pytest.mark.parametrize(
    ("compression", "field"),
    [
        (
            CompressionConfig(
                max_slots=3,
                decoder_config=CrossAttentionDecoderConfig(
                    query_option=DecoderQueryOptions.LEARNED, max_positions=1_000_001
                ),
            ),
            "max_positions",
        ),
        (
            CompressionConfig(
                option=CompressionOptions.LOCAL_POOL,
                max_slots=3,
                method_config=LocalPoolConfig(
                    pooling=LocalPoolOptions.LEARNED, group_size=1_000_001
                ),
            ),
            "group_size",
        ),
        (
            CompressionConfig(
                option=CompressionOptions.LATENT_RESAMPLER,
                max_slots=3,
                method_config=LatentResamplerConfig(read_iterations=10_000_000),
            ),
            "read_iterations",
        ),
        (
            CompressionConfig(
                option=CompressionOptions.LOCAL_PROJECTION,
                max_slots=3,
                method_config=LocalProjectionConfig(group_size=300_000),
            ),
            "estimated parameter count",
        ),
        (
            CompressionConfig(
                option=CompressionOptions.SOFT_CLUSTER,
                max_slots=20_000,
                decoder_config=TokenFuserDecoderConfig(mix_slots_flag=True),
            ),
            "estimated parameter count",
        ),
        (
            CompressionConfig(
                option=CompressionOptions.DYNAMIC_CHUNK,
                max_slots=3,
                method_config=DynamicChunkConfig(
                    boundary_model_config=make_projection_model_config(100_000, 32)
                ),
            ),
            "num_layers",
        ),
    ],
)
def test_large_nested_compression_settings_fail_before_model_allocation(
    compression, field
):
    package = model_package("vit/linear")
    assert package is not None
    request = InspectionRequest(
        preset="baseline",
        overrides={"stack_compression_config": serialize_config_value(compression)},
    )
    with patch.object(
        ModelPackage, "build_model", side_effect=AssertionError("model allocated")
    ) as build:
        with pytest.raises(InspectionError, match=field):
            inspect_model(package, request)
        build.assert_not_called()
