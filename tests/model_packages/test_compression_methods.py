"""Compression selectors, native restoration and optional decoders on actual packages."""

from __future__ import annotations

import json

import pytest
import torch

from emperor.attention import LinearAttentionConfig
from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdditiveDynamicBiasConfig,
)
from emperor.compression import (
    Compression,
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderOptions,
    DecoderQueryOptions,
    LatentResamplerConfig,
    LocalPoolCompressionConfig,
    LocalPoolConfig,
    LocalProjectionConfig,
    SoftClusterCompressionConfig,
    SoftClusterConfig,
    TokenFuserDecoderConfig,
)
from emperor.embedding.relative import DynamicPositionalBiasConfig
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import configuration_schema
from model_runtime.inspection.model_graph import inspect_model_graph
from model_runtime.packages import RuntimeDefaultsError
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import discover_model_packages, model_package
from support.attention import build_attention_config
from tests.model_packages.test_attention_residual_options import (
    small_overrides,
    synthetic_input,
    tensors,
)
from tests.model_packages.test_attention_source_memory import configuration, run_model
from tests.model_packages.test_soft_moe_cli import cli_values


@pytest.mark.parametrize("name", ["vit/linear_adaptive", "vit/expert_linear_adaptive"])
def test_compressed_vit_respects_bias_free_attention_and_adaptive_feed_forward(name):
    config = configuration(
        name,
        attention_option=LinearAttentionConfig,
        attn_source_memory_flag=False,
        attn_source_memory_chunk_size=None,
        attn_bias_flag=False,
        bias_option_flag=True,
        bias_option=AdditiveDynamicBiasConfig,
        ff_bias_flag=True,
        stack_compression_config=SoftClusterCompressionConfig(
            max_slots=3, temperature=0.7
        ),
    )
    model = model_package(name).build_model(config).eval()
    assert model.transformer.compressor.temperature == 0.7
    block = model.transformer.layers[0].model
    projector = block.self_attention_layer.model.projector
    projection = projector.query_model.layers[0].model.cfg
    assert projection.bias_flag is False
    assert projection.adaptive_augmentation_config.bias_config is None
    assert any(
        isinstance(getattr(child, "cfg", None), AdaptiveLinearLayerConfig)
        and isinstance(
            child.cfg.adaptive_augmentation_config.bias_config,
            AdditiveDynamicBiasConfig,
        )
        for child in block.feed_forward_layer.modules()
    )
    assert run_model(model, name)[0].isfinite().all()


@pytest.mark.parametrize("method", tuple(CompressionOptions))
def test_concrete_json_needs_only_a_type_and_budget(method):
    runtime = model_package("vit/linear").runtime_defaults_spec
    name = method.name.title().replace("_", "") + "CompressionConfig"
    payload = {"type": name, "max_slots": 5}
    key = "stack_compression_config"
    template = runtime.parse_overrides({key: payload})[key]
    assert template.selected_option is method
    assert json.loads(serialize_config_value(template)) == payload
    for duplicate in (
        {"option": "CompressionOptions.SOFT_SLOT"},
        {"method_config": {"type": "SoftClusterConfig"}},
    ):
        with pytest.raises(RuntimeDefaultsError, match="Unknown .* fields"):
            runtime.parse_overrides({key: payload | duplicate})


def test_legacy_flat_selector_is_preserved_when_nested_settings_also_select_the_method():
    package = model_package("vit/linear")
    template = CompressionConfig(
        max_slots=3, method_config=SoftClusterConfig(temperature=0.8)
    )
    config = package.build_configuration(
        config_overrides={
            "stack_compression_config": template,
            "stack_compression_option": CompressionOptions.SOFT_CLUSTER,
        }
    )
    bound = config.experiment_config.encoder_config.compression_config
    assert bound.option is CompressionOptions.SOFT_CLUSTER
    assert (
        json.loads(serialize_config_value(bound))["option"]
        == "CompressionOptions.SOFT_CLUSTER"
    )
    assert template.option is None


def test_recurrent_config_type_survives_cli_slot_binding_and_graph_inspection():
    package = model_package("vit/linear")
    template = SoftClusterCompressionConfig(
        max_slots=8,
        temperature=0.7,
        decoder_config=CrossAttentionDecoderConfig(num_heads=2),
    )
    saved = serialize_config_value(template)
    assert json.loads(saved) == {
        "type": "SoftClusterCompressionConfig",
        "max_slots": 8,
        "temperature": 0.7,
        "decoder_config": {"type": "CrossAttentionDecoderConfig", "num_heads": 2},
    }
    parsed = cli_values(package, ["--recurrent-compression-config", saved])
    assert parsed["recurrent_compression_config"] == template
    _, options = small_overrides(package)
    options.update(
        recurrent_flag=True,
        recurrent_initial_iterations=1,
        recurrent_max_steps=1,
        recurrent_compression_slots=3,
    )
    config = package.build_configuration(config_overrides=options | parsed)
    model = package.build_model(config).eval()
    compressor = model.transformer.step.compressor
    assert isinstance(compressor.cfg, SoftClusterCompressionConfig)
    assert compressor.max_slots == 3 and compressor.temperature == 0.7
    assert type(compressor.decoder) is template.decoder_config.registry_owner()
    assert serialize_config_value(parsed["recurrent_compression_config"]) == saved
    node = next(
        n for n in inspect_model_graph(model).nodes if n.path.endswith(".compressor")
    )
    assert node.configuration.type_name == "SoftClusterCompressionConfig"
    fields = {field.key: field.value for field in node.configuration.fields}
    assert fields["temperature"] == 0.7
    assert fields["max_slots"] == 3
    assert (
        not {"option", "method_config", "compression_model_config", "patch_layout"}
        & fields.keys()
    )


@pytest.mark.parametrize(
    "updates, error, message",
    [
        (
            {
                "recurrent_compression_config": SoftClusterCompressionConfig(
                    max_slots=3, input_dim=8.0
                )
            },
            ValueError,
            "input_dim",
        ),
        (
            {"recurrent_compression_option": CompressionOptions.SPECTRAL},
            ValueError,
            "conflicts",
        ),
        (
            {"recurrent_compression_scorer_config": LinearLayerConfig(input_dim=99999)},
            ValueError,
            "scorer input_dim",
        ),
        (
            {
                "recurrent_compression_config": CompressionConfig(
                    max_slots=3, option="unknown"
                ),
                "recurrent_compression_scorer_config": LinearLayerConfig(),
            },
            TypeError,
            "CompressionOptions",
        ),
    ],
)
def test_recurrent_conflicts_are_rejected_before_allocation(updates, error, message):
    package = model_package("vit/linear")
    _, options = small_overrides(package)
    options.update(
        recurrent_flag=True,
        recurrent_compression_config=SoftClusterCompressionConfig(max_slots=3),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(error, match=message):
        package.build_configuration(config_overrides=options | updates)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "package,placement",
    [
        pytest.param(package, placement, id=f"{package.catalog_key}-{placement}")
        for package in discover_model_packages()
        for placement in {
            "linears": ("layer", "stack"),
            "parametric": ("layer", "stack"),
            "experts": ("layer", "stack"),
            "bert": ("cluster_nucleus",),
            "transformer": ("cluster_nucleus",),
        }.get(package.identity.model_type, ())
    ],
)
def test_invalid_scorer_fails_at_package_configuration_before_rng(package, placement):
    _, options = small_overrides(package)
    if placement == "cluster_nucleus":
        options.update(cluster_flag=True, cluster_nucleus_compression_flag=True)
    options[f"{placement}_compression_config"] = CompressionConfig(
        option=CompressionOptions.SOFT_CLUSTER,
        max_slots=3,
        method_config=SoftClusterConfig(temperature=0),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="temperature"):
        package.build_configuration(config_overrides=options)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda p: p.catalog_key
)
def test_catalog_compression_schema_is_specific_and_selectors_are_inert(package):
    family = package.identity.model_type
    tensor = family in {"linears", "parametric", "experts"}
    image = family in {"vit", "mlp_mixer"}
    fields = {field.key: field for field in configuration_schema(package).fields}
    feature_methods = {
        "SOFT_SLOT",
        "TOKEN_MIXER",
        "SOFT_CLUSTER",
        "LOCAL_POOL",
        "LOCAL_PROJECTION",
        "TOKEN_MERGE",
        "SPECTRAL",
        "OPTIMAL_TRANSPORT",
    }
    expected = [
        option.name
        for option in CompressionOptions
        if (
            option.name in feature_methods
            if tensor
            else image
            or option
            not in (CompressionOptions.SUPER_TOKEN, CompressionOptions.TOKEN_MIXER)
        )
    ]
    placements = ["LAYER", "STACK"]
    if not tensor:
        placements.append("RECURRENT")
        if family != "gpt":
            placements.append("CLUSTER_NUCLEUS")
    values = {}
    for owner in placements:
        prefix = f"{owner}_COMPRESSION"
        selector = fields[f"{prefix}_OPTION"]
        assert list(selector.choices) == expected
        assert "SoftClusterCompressionConfig" in fields[f"{prefix}_CONFIG"].description
        assert "method_config" in fields[f"{prefix}_CONFIG"].description
        values[selector.key.lower()] = "SOFT_CLUSTER"
        if tensor:
            assert f"{prefix}_DECODER_OPTION" not in fields
            continue
        decoder = fields[f"{prefix}_DECODER_OPTION"]
        assert list(decoder.choices) == ["CROSS_ATTENTION", "TOKEN_FUSER"]
        assert decoder.nullable and "native" in decoder.description
        assert (f"{prefix}_RESTORATION_OPTION" in fields) is image
        values[decoder.key.lower()] = "CROSS_ATTENTION"
    _, options = small_overrides(package)
    parsed = package.runtime_defaults_spec.parse_overrides(values)
    config = package.build_configuration(config_overrides=options | parsed)
    model = package.build_model(config)
    assert not any(isinstance(child, Compression) for child in model.modules())


@pytest.mark.parametrize("method", CompressionOptions)
@pytest.mark.parametrize("decoder", [None, *DecoderOptions])
def test_vit_package_methods_run_real_compact_blocks(method, decoder):
    package = model_package("vit/linear")
    _, options = small_overrides(package)
    selectors = [
        "--stack-compression-option",
        method.name,
        "--stack-compression-slots",
        "3",
    ]
    if decoder:
        selectors += ["--stack-compression-decoder-option", decoder.name]
    overrides = cli_values(package, selectors)
    config = package.build_configuration(config_overrides=options | overrides)
    model = package.build_model(config).eval()
    (compressor,) = [
        child for child in model.modules() if isinstance(child, Compression)
    ]
    assert compressor.option is method
    assert compressor.cfg.decoder_option is decoder
    if method.uses_patch_layout:
        layout = compressor.cfg.patch_layout
        assert (
            layout
            and layout.prefix_tokens == 1
            and layout.length == config.sequence_length
        )
    nodes = {node.path: node for node in inspect_model_graph(model).nodes}
    details = nodes["transformer.compressor"].details
    assert details["compression_method"] == method.name
    assert details["restoration_option"] == "DECOMPRESS"
    assert details["decoder_option"] == (decoder.name if decoder else "NATIVE")
    if decoder:
        assert "transformer.compressor.decoder" in nodes
    (image,) = synthetic_input(package)
    image.requires_grad_()
    output = tensors(model(image))[0]
    assert output.shape == (2, config.output_dim) and output.isfinite().all()
    output.square().sum().backward()
    assert image.grad is not None and image.grad.isfinite().all()
    for name, parameter in compressor.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name


def test_nested_relative_bias_survives_cli_config_round_trip():
    package = model_package("vit/linear")
    reader = build_attention_config(
        embedding_dim=32,
        target_sequence_length=3,
        source_sequence_length=17,
        relative_positional_embedding_config_cls=DynamicPositionalBiasConfig,
    )
    config = CompressionConfig(
        option=CompressionOptions.LATENT_RESAMPLER,
        max_slots=3,
        method_config=LatentResamplerConfig(attention_config=reader),
    )
    parsed = cli_values(
        package, ["--stack-compression-config", serialize_config_value(config)]
    )
    assert parsed["stack_compression_config"] == config
    model = package.build_model(
        package.build_configuration(config_overrides=parsed | {"image_patch_size": 7})
    ).eval()
    output = tensors(model(torch.randn(2, 1, 28, 28)))[0]
    assert output.isfinite().all() and output.shape == (2, 10)


@pytest.mark.parametrize("placement", ["layer", "stack", "cluster_nucleus"])
def test_short_image_latent_reader_allows_unused_source_capacity(placement):
    package = model_package("vit/linear")
    attention = build_attention_config(
        embedding_dim=32,
        num_heads=2,
        target_sequence_length=5,
        source_sequence_length=16,
    )
    template = CompressionConfig(
        option=CompressionOptions.LATENT_RESAMPLER,
        max_slots=8,
        method_config=LatentResamplerConfig(attention_config=attention),
    )
    options = {"image_patch_size": 14, f"{placement}_compression_config": template}
    if placement == "cluster_nucleus":
        options.update(cluster_flag=True, cluster_nucleus_compression_flag=True)
    config = package.build_configuration(config_overrides=options)
    model = package.build_model(config).eval()
    result = tensors(model(torch.randn(2, 1, 28, 28)))[0]
    assert result.shape == (2, 10) and result.isfinite().all()
    assert attention.source_sequence_length == 16 and template.sequence_length is None


@pytest.mark.parametrize("native", [False, True])
def test_known_patch_length_checks_decoder_capacity_at_binding(native):
    package = model_package("vit/linear")
    decoder = CrossAttentionDecoderConfig(
        query_option=DecoderQueryOptions.LEARNED,
        max_positions=8,
    )
    template = (
        CompressionConfig(
            max_slots=3,
            option=CompressionOptions.LATENT_RESAMPLER,
            method_config=LatentResamplerConfig(output_config=decoder),
        )
        if native
        else CompressionConfig(
            max_slots=3,
            option=CompressionOptions.SOFT_CLUSTER,
            decoder_config=decoder,
        )
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="max_positions"):
        package.build_configuration(
            config_overrides={
                "image_patch_size": 7,
                "stack_compression_config": template,
            }
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["vit/linear", "mlp_mixer/linear"])
def test_spatial_grid_rejects_different_aspect_with_the_same_patch_count(name):
    package = model_package(name)
    config = package.build_configuration(
        config_overrides={
            "image_patch_size": 7,
            "stack_compression_slots": 5,
            "stack_compression_option": CompressionOptions.SUPER_TOKEN,
        }
    )
    model = package.build_model(config).eval()
    for rows, columns in [(14, 56), (56, 14)]:
        with pytest.raises(ValueError, match="patch grid"):
            model(torch.randn(1, 1, rows, columns))


def test_nested_dynamic_slots_reject_fixed_and_spatial_children():
    package = model_package("vit/linear")
    for outer, inner, message in (
        ("DYNAMIC_CHUNK", "TOKEN_MIXER", "fixed"),
        ("SOFT_CLUSTER", "SUPER_TOKEN", "patch"),
    ):
        overrides = package.runtime_defaults_spec.parse_overrides(
            {
                "stack_compression_slots": 5,
                "stack_compression_option": outer,
                "layer_compression_slots": 3,
                "layer_compression_option": inner,
            }
        )
        with pytest.raises(ValueError, match=message):
            package.build_configuration(config_overrides=overrides)


@pytest.mark.parametrize(
    "outer",
    [
        CompressionConfig(
            option=CompressionOptions.LOCAL_POOL,
            max_slots=8,
            method_config=LocalPoolConfig(group_size=4),
        ),
        CompressionConfig(
            max_slots=8, method_config=LocalProjectionConfig(group_size=4)
        ),
        LocalPoolCompressionConfig(max_slots=8, group_size=4),
    ],
)
def test_fixed_child_uses_actual_explicit_local_group_count(outer):
    package = model_package("vit/linear")
    _, options = small_overrides(package)
    config = package.build_configuration(
        config_overrides=options
        | {
            "image_patch_size": 7,
            "stack_compression_config": outer,
            "layer_compression_slots": 2,
            "layer_compression_option": CompressionOptions.TOKEN_MIXER,
        }
    )
    assert config.sequence_length == 17
    stage = config.experiment_config.encoder_config
    assert stage.layer_config.compression_config.sequence_length == 5
    output = tensors(package.build_model(config).eval()(*synthetic_input(package)))[0]
    assert output.shape == (2, config.output_dim)


def test_typed_method_decoder_json_reaches_custom_children_without_mutating_templates():
    package = model_package("vit/linear")
    parsed = package.runtime_defaults_spec.parse_overrides(
        {
            "stack_compression_config": {
                "type": "CompressionConfig",
                "option": "CompressionOptions.LOCAL_PROJECTION",
                "max_slots": 3,
                "method_config": {
                    "type": "LocalProjectionConfig",
                    "compression_model_config": {
                        "type": "LinearLayerConfig",
                        "bias_flag": False,
                    },
                },
                "decoder_config": {
                    "type": "TokenFuserDecoderConfig",
                    "mix_slots_flag": True,
                    "scorer_config": {"type": "LinearLayerConfig", "bias_flag": False},
                },
            },
        }
    )
    template = parsed["stack_compression_config"]
    assert isinstance(template, CompressionConfig)
    assert isinstance(template.method_config, LocalProjectionConfig)
    assert isinstance(template.decoder_config, TokenFuserDecoderConfig)
    expected = LinearLayerConfig(bias_flag=False)
    for _ in range(2):
        config = package.build_configuration(config_overrides=parsed)
        model = package.build_model(config)
        (compressor,) = [
            child for child in model.modules() if isinstance(child, Compression)
        ]
        assert compressor.decoder.mixing.shape == (3, 3)
        assert not compressor.decoder.scorer.cfg.bias_flag
        assert template.method_config.compression_model_config == expected
        assert template.decoder_config.scorer_config == expected
        assert template.input_dim is None and template.sequence_length is None
