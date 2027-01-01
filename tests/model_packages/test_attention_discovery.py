"""Configuration schema, CLI config object and graph discovery for the attention family."""

from typing import get_args

import pytest

import emperor.attention as A
from model_runtime.inspection._graph_component_semantics import component_description
from model_runtime.inspection.model_graph import module_details
from model_runtime.inspection.schema import configuration_schema
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_attention_switching import _gpt, _vit
from tests.model_packages.test_grouped_attention_memory import PACKAGES
from tests.model_packages.test_mlp_mixer_source_memory import PACKAGES as MIXERS


@pytest.mark.parametrize("name", [*PACKAGES, *MIXERS])
def test_inspection_offers_typed_options_only_for_supported_paths(name):
    fields = {
        field.key: field for field in configuration_schema(model_package(name)).fields
    }
    choices = A.AttentionVariants
    switches = {"ATTN_ENABLED_FLAG"}
    if name.startswith("transformer/"):
        switches = {"ENCODER_ATTN_ENABLED_FLAG", "DECODER_SELF_ATTN_ENABLED_FLAG"}
        paths = {
            "ENCODER_ATTN": get_args(choices.Bidirectional),
            "DECODER_SELF_ATTN": get_args(choices.Causal),
            "DECODER_CROSS_ATTN": get_args(choices.Cross),
        }
        paths["ATTN"] = set.intersection(*(set(types) for types in paths.values()))
        assert "DECODER_CROSS_ATTN_WINDOW_RADIUS" not in fields
    elif name in MIXERS:
        switches = set()
        paths = {"TOKEN_MIXER": get_args(choices.Bidirectional)}
    else:
        types = {
            "gpt": choices.Causal,
            "vit": choices.Bidirectional,
            "bert": choices.SelfProcessing,
        }
        paths = {"ATTN": get_args(types[name.split("/")[0]])}
    assert {
        key
        for key in fields
        if key.endswith(("ATTN_ENABLED_FLAG", "TOKEN_MIXER_ENABLED_FLAG"))
    } == switches
    for key in switches:
        assert fields[key].default is True
        assert "feedforward" in fields[key].description
    for path, options in paths.items():
        key = f"{path}_OPTION"
        if path == "ATTN" and not name.startswith("transformer/"):
            key = "ATTENTION_OPTION"
        allowed = {cls.__name__ for cls in options}
        if "expert" not in name or name in MIXERS:
            allowed.discard("SparseTopKAttentionConfig")
            allowed.discard("SoftMixtureAttentionConfig")
        if name.startswith("transformer/"):
            allowed.discard("SoftMixtureAttentionConfig")
        assert fields[key].value_type == "class"
        assert set(fields[key].choices) == allowed
        template = fields[f"{path}_VARIANT_CONFIG"]
        assert template.value_type == "json" and "type" in template.description
        query = fields[f"{path}_QUERY_MODEL_CONFIG"]
        assert (
            "query" in query.description.lower()
            and "shared" in query.description.lower()
        )
        dropout = fields[f"{path}_WEIGHT_DROPOUT_PROBABILITY"]
        assert "zero" in dropout.description.lower()
        assert tuple(fields[f"{path}_NORMALIZER"].choices) == (
            "SOFTMAX",
            "SPARSEMAX",
            "ENTMAX",
        )


@pytest.mark.parametrize(
    "template",
    [
        A.SelfAttentionConfig(
            window_radius=2,
            global_positions=(0, 2),
            normalizer=A.AttentionNormalizerOptions.ENTMAX,
            entmax_alpha=1.5,
        ),
        A.DepthwiseMixerConfig(
            grid_shape=(2, 2), special_tokens=1, special_token_pool_flag=True
        ),
        A.SynthesizerAttentionConfig(mode=A.SynthesizerModeOptions.FACTORIZED, rank=2),
    ],
)
def test_schema_json_round_trips_structured_and_enum_choices(template):
    spec = model_package("vit/linear").runtime_defaults_spec
    raw = serialize_config_value(template)
    assert spec.parse_value("ATTN_VARIANT_CONFIG", raw) == template


def test_graph_reports_the_effective_score_policy_and_actual_kv_head_count():
    model = _vit(
        attn_normalizer=A.AttentionNormalizerOptions.ENTMAX,
        attn_score_mode=A.AttentionScoreOptions.COSINE,
        attn_window_radius=2,
        attn_num_key_value_heads=1,
    )
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.SelfAttentionConfig().registry_owner()
    )
    details = module_details(layer)
    assert details["attentionNormalizer"] == "ENTMAX"
    assert details["scoreMode"] == "COSINE"
    assert details["windowRadius"] == 2
    assert details["numKeyValueHeads"] == 1
    assert "scoreMode" not in module_details(layer.projector)


@pytest.mark.parametrize(
    "family",
    [
        A.DifferentialAttentionConfig,
        A.LinearAttentionConfig,
        A.PerformerAttentionConfig,
        A.SynthesizerAttentionConfig,
        A.LinformerAttentionConfig,
        A.DepthwiseMixerConfig,
        A.FourierMixerConfig,
        A.GMLPMixerConfig,
        A.DynamicConvolutionConfig,
        A.HyenaMixerConfig,
        A.MambaMixerConfig,
        A.RetentionConfig,
        A.GatedDeltaNetConfig,
    ],
)
def test_graph_can_explain_each_real_mechanism(family):
    build = _vit if family in get_args(A.AttentionVariants.Bidirectional) else _gpt
    model = build(attention_option=family)
    (layer,) = (m for m in model.modules() if type(m) is family().registry_owner())
    assert component_description(layer)
    assert module_details(layer)["causalAttention"] is (build is _gpt)
