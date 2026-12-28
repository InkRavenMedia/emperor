"""Exercise the compression boundaries of real catalog models on synthetic inputs."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack

import pytest
import torch

from emperor.compression import (
    Compression,
    CompressionConfig,
    CompressionOptions,
    CrossAttentionDecoderConfig,
    DecoderQueryOptions,
    DynamicChunkConfig,
    LatentResamplerConfig,
    LocalPoolConfig,
    LocalPoolOptions,
    LocalProjectionConfig,
    OptimalTransportConfig,
    PatchLayoutConfig,
    SoftClusterConfig,
    SpectralConfig,
    SuperTokenConfig,
    TokenFuserDecoderConfig,
    TokenMergeConfig,
)
from emperor.datasets.text.bert_pretraining import (
    BertMaskedWordBatch,
    WikiText103BertHierarchical,
)
from emperor.datasets.text.language_modeling import WikiText103Hierarchical
from emperor.layers import Layer, RecurrentCompressionConfig
from emperor.linears import LinearLayerConfig
from emperor.nn import ForwardSchedule
from emperor.transformer.hierarchical import HierarchicalLanguageModelBatch
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_attention_residual_options import (
    small_overrides,
    synthetic_input,
    tensors,
)
from tests.model_packages.test_recurrent_role_overrides import HRM_OPTIONS, pointwise

# Ordered from innermost to outermost. Distinct budgets make a misplaced option
# observable even when the final output still has the classifier's expected shape.
_PLACEMENTS = ("layer", "stack", "recurrent", "cluster_nucleus")
_METHODS = {
    "linears": ("SOFT_CLUSTER", "LOCAL_PROJECTION"),
    "experts": ("LOCAL_POOL", "OPTIMAL_TRANSPORT"),
    "parametric": ("TOKEN_MERGE", "SPECTRAL"),
    "bert": ("DYNAMIC_CHUNK", "LOCAL_PROJECTION", "SOFT_CLUSTER", "SPECTRAL"),
    "gpt": ("LOCAL_PROJECTION", "SPECTRAL", "LATENT_RESAMPLER"),
    "transformer": ("TOKEN_MERGE", "LOCAL_POOL", "SOFT_CLUSTER", "OPTIMAL_TRANSPORT"),
    "vit": ("LOCAL_PROJECTION", "SOFT_CLUSTER", "LATENT_RESAMPLER", "SUPER_TOKEN"),
    "mlp_mixer": ("LOCAL_POOL", "OPTIMAL_TRANSPORT", "TOKEN_MERGE", "SUPER_TOKEN"),
}
_SETTINGS = {
    "SOFT_CLUSTER": SoftClusterConfig(temperature=0.75),
    "LOCAL_POOL": LocalPoolConfig(pooling=LocalPoolOptions.LEARNED),
    "LOCAL_PROJECTION": LocalProjectionConfig(
        compression_model_config=LinearLayerConfig(bias_flag=False)
    ),
    "SUPER_TOKEN": SuperTokenConfig(neighbors=3, refinement_iterations=2),
    "LATENT_RESAMPLER": LatentResamplerConfig(num_heads=2, read_iterations=2),
    "TOKEN_MERGE": TokenMergeConfig(
        similarity_model_config=LinearLayerConfig(bias_flag=False)
    ),
    "SPECTRAL": SpectralConfig(),
    "OPTIMAL_TRANSPORT": OptimalTransportConfig(iterations=7),
    "DYNAMIC_CHUNK": DynamicChunkConfig(threshold=0.4),
}
_DECODERS = {
    "stack": TokenFuserDecoderConfig(mix_slots_flag=True),
    "recurrent": CrossAttentionDecoderConfig(
        num_heads=2, query_option=DecoderQueryOptions.POSITIONAL
    ),
    "cluster_nucleus": TokenFuserDecoderConfig(
        scorer_config=LinearLayerConfig(bias_flag=False)
    ),
}


def _small_model(package, settings, *, dataset=None):
    family = package.identity.model_type
    _, options = small_overrides(package)
    if "stack_num_layers" in options:
        options["stack_num_layers"] = 1
    if family in {"bert", "gpt"}:
        options["sequence_length"] = 6
    elif family == "transformer":
        options.update(source_sequence_length=6, target_sequence_length=6)
    elif family in {"vit", "mlp_mixer"} and dataset is None:
        options["image_patch_size"] = 7
    parsed = package.runtime_defaults_spec.parse_overrides(settings)
    config = package.build_configuration(
        dataset=dataset, config_overrides=options | parsed
    )
    return package.build_model(config).eval()


def _nested_settings(family, *, concrete=False):
    methods = _METHODS[family]
    settings = {}
    if len(methods) >= 3:
        settings.update(
            recurrent_flag=True, recurrent_initial_iterations=1, recurrent_max_steps=1
        )
    if len(methods) == 4:
        settings.update(cluster_flag=True, cluster_nucleus_compression_flag=True)
    for index, method in enumerate(methods):
        placement = _PLACEMENTS[index]
        prefix = placement + "_compression"
        decoder = _DECODERS.get(placement) if len(methods) >= 3 else None
        if concrete:
            payload = json.loads(serialize_config_value(_SETTINGS[method]))
            payload["type"] = method.title().replace("_", "") + "CompressionConfig"
            payload["max_slots"] = index + 2
            if decoder is not None:
                payload["decoder_config"] = json.loads(serialize_config_value(decoder))
            settings[prefix + "_config"] = payload
            continue
        config_type = (
            RecurrentCompressionConfig
            if placement == "recurrent"
            else CompressionConfig
        )
        template = config_type(method_config=_SETTINGS[method], decoder_config=decoder)
        settings[prefix + "_config"] = serialize_config_value(template)
        settings[prefix + "_slots"] = index + 2
        settings[prefix + "_option"] = method
        if decoder is not None:
            settings[prefix + "_decoder_option"] = decoder.OPTION.name
    return settings


def _tokens():
    return torch.tensor([[2, 7, 8, 10, 9, 3], [2, 11, 12, 13, 3, 0]])


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda p: p.catalog_key
)
@pytest.mark.parametrize("concrete", [False, True], ids=["nested", "concrete"])
def test_nested_catalog_compression_reaches_real_blocks_and_decoders(package, concrete):
    torch.manual_seed(19)
    family = package.identity.model_type
    methods = _METHODS[family]
    model = _small_model(package, _nested_settings(family, concrete=concrete))
    feature = family in {"linears", "experts", "parametric"}
    axis = -1 if feature else -2
    text = family in {"gpt", "bert", "transformer"}
    if text:
        tokens = _tokens()
        inputs = (
            (tokens, tokens)
            if family == "transformer"
            else (tokens, tokens.ne(0).long())
        )
    else:
        inputs = synthetic_input(package)
        inputs[0].requires_grad_()

    compressors = [m for m in model.modules() if isinstance(m, Compression)]
    expected = Counter(methods)
    if family == "transformer":
        # Only the encoder has a cluster. Both sides own the other stages.
        expected.update(methods[:3])
    assert Counter(c.option.name for c in compressors) == expected

    observed = defaultdict(set)

    def restored(module, args, output):
        assert output.hidden.shape == args[1].hidden.shape
        observed[module].add(output.hidden.size(axis))

    def decoded(module, args, output):
        original, processed = args[:2]
        assert output[0].shape == original.shape
        assert processed.size(1) == min(original.size(1), module.cfg.max_slots)
        observed[module].add(processed.size(1))

    def compact(module, args):
        observed[module].add(args[0].size(axis))

    inner = [
        m.model
        for m in model.modules()
        if isinstance(m, Layer) and m.compressor is not None
    ]
    assert len(inner) == (2 if family == "transformer" else 1)
    with ExitStack() as hooks, ForwardSchedule.freeze():
        for module in inner:
            hooks.enter_context(module.register_forward_pre_hook(compact))
        for compressor in compressors:
            assert compressor.axis.name == ("FEATURE" if feature else "SEQUENCE")
            index = methods.index(compressor.option.name)
            assert compressor.max_slots == index + 2
            method_config = _SETTINGS[methods[index]]
            assert compressor.METHOD_CONFIG is type(method_config)
            if concrete:
                assert (
                    type(compressor.cfg).__name__
                    == type(compressor).__name__ + "Config"
                )
                assert compressor.cfg.method_config is None
                saved = json.loads(serialize_config_value(compressor.cfg))
                assert "option" not in saved and "method_config" not in saved
                supplied = json.loads(serialize_config_value(method_config))
                supplied.pop("type")
                for key, value in supplied.items():
                    assert saved[key] == value
            else:
                assert compressor.cfg.method_config == method_config
                assert compressor.cfg.option is compressor.option
            expected_decoder = None if feature else _DECODERS.get(_PLACEMENTS[index])
            assert compressor.cfg.decoder_config == expected_decoder
            hooks.enter_context(compressor.register_forward_hook(restored))
            if expected_decoder is None:
                assert compressor.decoder is None
            else:
                decoder = compressor.decoder
                assert type(decoder) is expected_decoder.registry_owner()
                hooks.enter_context(decoder.register_forward_hook(decoded))
        outputs = tensors(model(*inputs))

    assert outputs[0].shape == ((2, 6, 32) if text else (2, 10))
    assert all(value.isfinite().all() for value in outputs)
    for module in inner:
        assert observed[module] and observed[module] <= {1, 2}
        if methods[0] != "DYNAMIC_CHUNK":
            assert 2 in observed[module]

    original_size = 8 if feature else 6
    if family in {"vit", "mlp_mixer"}:
        layout = PatchLayoutConfig(
            rows=4, columns=4, prefix_tokens=int(family == "vit")
        )
        (outer,) = [c for c in compressors if c.max_slots == 5]
        assert outer.cfg.patch_layout == layout
        original_size = layout.length
    # Prefix calls can be shorter. The longest call must use exactly the next
    # outer budget, except for the outermost boundary of each model stage.
    expected_sizes = [*range(3, len(methods) + 2), original_size]
    if family == "transformer":
        expected_sizes.extend((3, 4, 6))
    assert sorted(max(observed[c]) for c in compressors) == sorted(expected_sizes)
    for compressor in compressors:
        if compressor.decoder is not None:
            assert max(observed[compressor.decoder]) == compressor.max_slots
    outputs[0].square().mean().backward()
    if not text:
        assert inputs[0].grad is not None and inputs[0].grad.isfinite().all()
    for compressor in compressors:
        for name, parameter in compressor.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert parameter.grad.isfinite().all(), name


@pytest.mark.parametrize("name", ["gpt/linear", "transformer/linear"])
@pytest.mark.parametrize(
    "placement, decoder",
    [("recurrent", None), ("layer", "CROSS_ATTENTION"), ("stack", "TOKEN_FUSER")],
)
@pytest.mark.parametrize(
    "method",
    [
        "SOFT_SLOT",
        "SOFT_CLUSTER",
        "LOCAL_POOL",
        "LOCAL_PROJECTION",
        "LATENT_RESAMPLER",
        "TOKEN_MERGE",
        "SPECTRAL",
        "OPTIMAL_TRANSPORT",
        "DYNAMIC_CHUNK",
    ],
)
def test_compressed_causal_models_cannot_read_future_target_embeddings(
    name, placement, decoder, method
):
    torch.manual_seed(43)
    settings = {
        f"{placement}_compression_slots": 2,
        f"{placement}_compression_option": method,
    }
    if decoder:
        settings[f"{placement}_compression_decoder_option"] = decoder
    if placement == "recurrent":
        settings.update(
            recurrent_flag=True, recurrent_initial_iterations=2, recurrent_max_steps=2
        )
    model = _small_model(model_package(name), settings)
    translation = name.startswith("transformer/")
    compressors = [m for m in model.modules() if isinstance(m, Compression)]
    assert len(compressors) == (2 if translation else 1)
    for compressor in compressors:
        assert compressor.option.name == method and compressor.max_slots == 2
        if decoder is None:
            assert compressor.use_native_decoder
        else:
            assert compressor.decoder.cfg.OPTION.name == decoder
    _assert_no_future_embeddings(model, translation)


@pytest.mark.parametrize("name", ["gpt/linear", "transformer/linear"])
@pytest.mark.parametrize("role", ["high", "low", "both"])
def test_custom_pointwise_recurrent_roles_preserve_decoder_causality(name, role):
    torch.manual_seed(4)
    package = model_package(name)
    _, settings = small_overrides(package)
    translation = name.startswith("transformer/")
    if translation:
        settings.update(source_sequence_length=6, target_sequence_length=6)
    else:
        settings["sequence_length"] = 6
    settings.update(
        HRM_OPTIONS,
        recurrent_compression_slots=2,
        recurrent_compression_option=CompressionOptions.SOFT_CLUSTER,
    )
    for level in ("high", "low"):
        if role in (level, "both"):
            settings[f"recurrent_{level}_block_config"] = pointwise()
    model = package.build_model(
        package.build_configuration(config_overrides=settings)
    ).eval()
    _assert_no_future_embeddings(model, translation)


def _assert_no_future_embeddings(model, translation):
    target = _tokens()
    source = target.flip(0)
    embedding = model.target_embedding if translation else model.token_embedding
    embedded = []

    def capture_target(module, args, output):
        # Translation ties the embedding and readout weights. Observe the actual
        # target activations so source and vocabulary gradients cannot mask a leak.
        if args[0] is target:
            embedded.append(output)

    def logits(ids):
        inputs = (source, ids) if translation else (ids, ids.ne(0).long())
        return tensors(model(*inputs))[0]

    with ForwardSchedule.freeze():
        with embedding.register_forward_hook(capture_target):
            output = logits(target)
        assert output.shape == (2, 6, 32)
        prefix = output[:, :4]
        (activations,) = embedded
        (gradient,) = torch.autograd.grad(prefix.square().mean(), activations)
        assert gradient.isfinite().all() and gradient[:, :4].count_nonzero()
        assert not gradient[:, 4:].count_nonzero()
        with torch.no_grad():
            changed = target.clone()
            changed[:, 4:] = 17
            torch.testing.assert_close(logits(changed)[:, :4], prefix)
            torch.testing.assert_close(logits(target[:, :4]), prefix)


@pytest.mark.parametrize(
    "name", ["bert/expert_linear_adaptive", "mlp_mixer/expert_linear_adaptive"]
)
def test_masked_word_packages_restore_original_positions_before_byte_readout(name):
    torch.manual_seed(17)
    package = model_package(name)
    settings = _nested_settings("bert") | {"sequence_length": 8}
    model = _small_model(package, settings, dataset=WikiText103BertHierarchical)
    batch = BertMaskedWordBatch.collate(
        [(("Café", "runs"), ("a", "dog"), 0), (("one",), ("two",), 1)],
        sequence_length=8,
        max_token_bytes=64,
        mlm_probability=1.0,
    )
    assert batch.attention_mask.sum(1).unique().numel() == 2
    output, sentences, auxiliary = model(batch)
    assert output.logits.shape == (batch.byte_labels.numel(), 256)
    assert sentences.shape == (2, 2)
    loss = output.logits.square().mean() + sentences.square().mean() + auxiliary.sum()
    assert torch.isfinite(loss)
    loss.backward()
    compressors = [m for m in model.modules() if isinstance(m, Compression)]
    assert len(compressors) == 4 and all(
        c.cfg.patch_layout is None for c in compressors
    )
    for compressor in compressors:
        assert any(
            p.grad is not None and p.grad.isfinite().all()
            for p in compressor.parameters()
        )


@pytest.mark.parametrize(
    "package",
    [p for p in discover_model_packages() if p.identity.model_type == "gpt"],
    ids=lambda p: p.catalog_key,
)
def test_hierarchical_gpt_uses_the_compressed_recurrent_backbone(package):
    torch.manual_seed(23)
    settings = _nested_settings("gpt") | {
        "hierarchical_language_model_flag": True,
        "hierarchical_byte_embedding_dim": 8,
        "hierarchical_byte_num_heads": 2,
        "hierarchical_byte_feed_forward_dim": 16,
        "hierarchical_max_token_bytes": 8,
        "lm_head_weight_tying_flag": False,
    }
    model = _small_model(package, settings, dataset=WikiText103Hierarchical)
    batch = HierarchicalLanguageModelBatch.collate(
        [
            {
                "context_texts": ["", "a", "cat", "runs", "."],
                "target_texts": ["a", "cat", "runs", ".", None],
                "bos_mask": [True, False, False, False, False],
            },
            {"context_texts": [""], "target_texts": ["hi"], "bos_mask": [True]},
        ]
    )
    backbone = model.hierarchical_model.backbone
    compressors = [m for m in backbone.modules() if isinstance(m, Compression)]
    assert Counter(c.option.name for c in compressors) == Counter(_METHODS["gpt"])
    output = model(batch)
    assert output.logits.shape == (batch.labels.numel(), 256)
    output.logits.square().mean().backward()
    reader = backbone.step.compressor.reader.model
    assert reader.in_proj_weight.grad.isfinite().all()
    assert reader.in_proj_weight.grad.count_nonzero()


@pytest.mark.parametrize(
    "name, dataset",
    [
        ("bert/linear", None),
        ("transformer/linear", None),
        ("mlp_mixer/expert_linear_adaptive", WikiText103BertHierarchical),
    ],
)
def test_nonimage_nucleus_rejects_spatial_selection_before_construction(name, dataset):
    package = model_package(name)
    state = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="SUPER_TOKEN"):
        package.build_configuration(
            dataset=dataset,
            config_overrides={
                "cluster_flag": True,
                "cluster_nucleus_compression_flag": True,
                "cluster_nucleus_compression_config": CompressionConfig(
                    option=CompressionOptions.SUPER_TOKEN, max_slots=3
                ),
            },
        )
    assert torch.equal(torch.random.get_rng_state(), state)


def test_feature_axis_custom_projection_and_expansion_run_independently():
    torch.manual_seed(7)
    package = model_package("experts/linear_adaptive")
    template = CompressionConfig(
        option=CompressionOptions.LOCAL_PROJECTION,
        max_slots=3,
        method_config=LocalProjectionConfig(
            compression_model_config=LinearLayerConfig(bias_flag=False),
            decompression_model_config=LinearLayerConfig(bias_flag=True),
        ),
    )
    model = _small_model(
        package, {"stack_compression_config": serialize_config_value(template)}
    )
    (compressor,) = [m for m in model.modules() if isinstance(m, Compression)]
    reader = compressor.compression_model.model
    writer = compressor.decompression_model.model
    assert (reader.input_dim, reader.output_dim) == (3, 1)
    assert (writer.input_dim, writer.output_dim) == (1, 3)
    assert reader.bias_params is None and writer.bias_params is not None
    logits = tensors(model(*synthetic_input(package)))[0]
    logits.square().mean().backward()
    for parameter in (reader.weight_params, writer.weight_params, writer.bias_params):
        assert parameter.grad.isfinite().all() and parameter.grad.count_nonzero()
