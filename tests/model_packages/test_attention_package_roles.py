"""CLI and real catalog selection across dense, adaptive and expert builders."""

import pytest
import torch

import emperor.attention as A
from emperor.augmentations.adaptive_parameters import AdditiveDynamicBiasConfig
from emperor.linears import LinearLayerConfig
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_attention_source_memory import (
    PACKAGES,
    configuration,
    run_model,
)
from tests.model_packages.test_grouped_attention_memory import parse_overrides


@pytest.mark.parametrize("name", PACKAGES)
def test_catalog_preserves_feed_forward_and_routes_cli_selection(name):
    torch.manual_seed(234)
    package = model_package(name)
    settings = dict(attn_source_memory_flag=False, attn_source_memory_chunk_size=None)
    if "adaptive" in name:
        settings.update(bias_option_flag=True, bias_option=AdditiveDynamicBiasConfig)
    base = package.build_model(configuration(name, **settings))
    template = A.LinearAttentionConfig(epsilon=0.005, chunk_size=3)
    output = LinearLayerConfig(bias_flag=False)
    options = parse_overrides(
        name,
        "--attention-option",
        "LinearAttentionConfig",
        "--attn-variant-config",
        serialize_config_value(template),
        "--attn-output-model-config",
        serialize_config_value(output),
        "--attn-weight-dropout-probability",
        "0",
    )
    assert options["attention_option"] is A.LinearAttentionConfig
    assert options["attn_variant_config"] == template
    assert options["attn_output_model_config"] == output
    model = package.build_model(configuration(name, **settings, **options)).eval()
    baseline = (
        A.SparseTopKAttentionConfig if "expert" in name else A.SelfAttentionConfig
    )
    assert any(type(m) is baseline().registry_owner() for m in base.modules())
    assert not any(type(m) is baseline().registry_owner() for m in model.modules())
    (layer,) = (m for m in model.modules() if type(m) is template.registry_owner())
    assert (
        layer.cfg.epsilon == 0.005
        and layer.cfg.chunk_size == 3
        and layer.cfg.output_model_config == output
    )

    def ff(model):
        return {
            key: tuple(p.shape)
            for key, p in model.named_parameters()
            if "feed_forward" in key
        }

    assert ff(base) and ff(model) == ff(base)
    if "expert" in name:
        assert any("expert" in key for key in ff(model))
    events = []

    def record(module, args, result):
        events.append(module)

    with layer.register_forward_hook(record):
        outputs = run_model(model, name)
    assert events == [layer]
    loss = sum(
        item.square().mean() for item in outputs if isinstance(item, torch.Tensor)
    )
    loss.backward()
    assert loss.isfinite()
    assert layer.projector.output_model.weight_params.grad.isfinite().all()
    assert layer.projector.output_model.weight_params.grad.any()


@pytest.mark.parametrize("name", [name for name in PACKAGES if "expert" in name])
def test_expert_attention_specific_controls_cannot_be_ignored(name):
    with pytest.raises(ValueError, match="expert key/value"):
        configuration(
            name,
            attention_option=A.LinearAttentionConfig,
            attn_source_memory_flag=False,
            expert_attention_use_kv_expert_models_flag=True,
        )


def test_real_bert_projection_losses_are_preserved_exactly_once():
    from tests.unit.test_attention_projection_roles import _penalized_expert

    template, _ = _penalized_expert()
    package = model_package("bert/linear")
    overrides = {
        f"attn_{role}_model_config": template
        for role in ("query", "key", "value", "output")
    }
    model = package.build_model(
        configuration(
            "bert/linear",
            attention_option=A.LinearAttentionConfig,
            attn_source_memory_flag=False,
            **overrides,
        )
    ).eval()
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    )
    terms = []

    def record(module, args, state):
        terms.append(state.loss)

    handles = [
        getattr(layer.projector, name + "_model").register_forward_hook(record)
        for name in ("query", "key", "value", "output")
    ]
    ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    padding = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    try:
        _, _, loss = model(ids, padding, torch.zeros_like(ids))
    finally:
        for handle in handles:
            handle.remove()
    assert len(terms) == 4 and all(
        term.requires_grad and term.item() > 0 for term in terms
    )
    torch.testing.assert_close(loss, sum(terms))
    derivatives = torch.autograd.grad(loss, terms)
    assert all(t.item() == 1 for t in derivatives)


@pytest.mark.parametrize("name", ["bert/linear", "vit/linear", "gpt/linear"])
@pytest.mark.parametrize(
    "choices,reason",
    [
        ({"attn_variant_config": A.LinearAttentionConfig(epsilon=-1.0)}, "epsilon"),
        (
            {
                "attention_option": A.LinearAttentionConfig,
                "attn_weight_dropout_probability": 0.2,
            },
            "dropout",
        ),
        ({"attn_num_key_value_heads": -1}, "num_key_value_heads"),
        ({"attn_output_model_config": LinearLayerConfig()}, "bias_flag"),
        (
            {
                "attn_projection_strategy": A.SelfAttentionProjectionStrategy.FUSED,
                "attn_value_model_config": LinearLayerConfig(bias_flag=False),
            },
            "value_model_config",
        ),
        (
            {
                "attention_option": A.SynthesizerAttentionConfig,
                "attn_query_model_config": LinearLayerConfig(bias_flag=False),
            },
            "query_model_config",
        ),
        ({"attn_variant_config": A.GMLPMixerConfig(hidden_dim=-1)}, "hidden_dim"),
        (
            {"attn_variant_config": A.DepthwiseMixerConfig(kernel_size=-1)},
            "kernel_size",
        ),
        (
            {
                "attn_variant_config": A.LinearAttentionConfig(),
                "attn_source_memory_flag": True,
                "attn_source_memory_chunk_size": 2,
            },
            "memory",
        ),
    ],
)
def test_invalid_selection_rejected_before_embedding_initialization(
    name, choices, reason
):
    settings = dict(attn_source_memory_flag=False, attn_source_memory_chunk_size=None)
    settings.update(choices)
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        configuration(name, **settings)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "name,choices,reason",
    [
        (
            "gpt/linear",
            {"attn_variant_config": A.MambaMixerConfig(state_dim=-1)},
            "state_dim",
        ),
        (
            "bert/expert_linear",
            {"attn_query_model_config": LinearLayerConfig(bias_flag=False)},
            "query_model_config",
        ),
        (
            "vit/linear",
            {
                "attn_variant_config": A.MixerAttentionConfig(
                    mixing_model_config=LinearLayerConfig(bias_flag=True)
                )
            },
            "mixing_model_config",
        ),
    ],
)
def test_preflight_dispatches_to_the_effective_owner(name, choices, reason):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        configuration(
            name,
            attn_source_memory_flag=False,
            attn_source_memory_chunk_size=None,
            **choices,
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["gpt/linear", "bert/linear", "vit/linear"])
def test_query_offset_cannot_shift_a_transformers_aligned_self_positions(name):
    template = A.SynthesizerAttentionConfig(query_offset=1)
    args = parse_overrides(
        name, "--attn-variant-config", serialize_config_value(template)
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="query_offset"):
        configuration(name, attn_source_memory_flag=False, **args)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("family", [A.SelfAttentionConfig, A.LinearAttentionConfig])
def test_nested_switch_cannot_silently_discard_requested_source_memory(family):
    with pytest.raises(ValueError, match="source_memory_flag"):
        configuration(
            "vit/linear",
            attn_source_memory_flag=True,
            attn_source_memory_chunk_size=2,
            attn_variant_config=family(source_memory_flag=False),
        )


@pytest.mark.parametrize(
    "family", [A.PerformerAttentionConfig, A.DifferentialAttentionConfig]
)
def test_serialized_shared_expert_reaches_each_projection(family):
    from tests.unit.test_attention_projection_roles import _penalized_expert

    template, _ = _penalized_expert()
    name = "bert/linear"
    args = parse_overrides(
        name,
        "--attention-option",
        family.__name__,
        "--attn-projection-model-config",
        serialize_config_value(template),
    )
    model = (
        model_package(name)
        .build_model(configuration(name, attn_source_memory_flag=False, **args))
        .eval()
    )
    (layer,) = (m for m in model.modules() if type(m) is family().registry_owner())
    owners = [
        getattr(layer.projector, role + "_model")
        for role in layer.cfg.projection_shapes()
    ]
    assert len(owners) == len(set(owners))
    assert all(type(child) is template.registry_owner() for child in owners)
    outputs = run_model(model, name)
    loss = sum(
        value.square().mean() for value in outputs if isinstance(value, torch.Tensor)
    )
    loss.backward()
    for owner in owners:
        assert any(
            p.grad is not None and p.grad.count_nonzero() for p in owner.parameters()
        )


@pytest.mark.parametrize("name", ["bert/linear", "vit/expert_linear", "gpt/linear"])
def test_nested_bias_cannot_discard_requested_bias(name):
    with pytest.raises(ValueError, match="add_key_value_bias_flag"):
        configuration(
            name,
            attention_option=A.LinearAttentionConfig,
            attn_source_memory_flag=False,
            attn_source_memory_chunk_size=None,
            attn_add_key_value_bias_flag=True,
            attn_variant_config=A.LinearAttentionConfig(add_key_value_bias_flag=False),
        )


@pytest.mark.parametrize("name", ["vit/linear", "gpt/linear", "bert/linear"])
def test_explicit_self_selector_still_validates_head_width_before_allocation(name):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="divis"):
        configuration(
            name,
            attention_option=A.SelfAttentionConfig,
            attn_num_heads=3,
            attn_source_memory_flag=False,
            attn_source_memory_chunk_size=None,
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "name,prefix,option,replacement",
    [
        ("vit/linear", "attn", "attention_option", A.FourierMixerConfig),
        ("gpt/linear", "attn", "attention_option", A.DepthwiseMixerConfig),
        ("bert/linear", "attn", "attention_option", A.FourierMixerConfig),
        ("mlp_mixer/linear", "token_mixer", "token_mixer_option", A.FourierMixerConfig),
        (
            "transformer/linear",
            "encoder_attn",
            "encoder_attn_option",
            A.DepthwiseMixerConfig,
        ),
    ],
)
@pytest.mark.parametrize(
    "control",
    ["stack_gate_flag", "stack_halting_flag", "memory_flag", "recurrent_flag"],
)
def test_active_stack_controller_cannot_be_discarded_by_a_replacement(
    name, prefix, option, replacement, control
):
    from tests.model_packages.test_sequence_expansion import (
        configuration as package_config,
    )

    arguments = parse_overrides(
        name,
        "--" + option.replace("_", "-"),
        replacement.__name__,
        "--" + (prefix + "_" + control).replace("_", "-"),
        "true",
    )
    arguments.update(
        {
            prefix + "_num_layers": 2,
            prefix + "_stack_hidden_dim": 4 if prefix == "token_mixer" else 8,
        }
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=control):
        package_config(name, arguments)
    assert torch.equal(before, torch.random.get_rng_state())


def test_explicit_projector_override_can_replace_some_but_not_all_active_controllers():
    settings = dict(
        attn_source_memory_flag=False,
        attn_memory_flag=True,
        attention_option=A.LinearAttentionConfig,
        attn_num_layers=2,
        attn_stack_hidden_dim=8,
    )
    linear = LinearLayerConfig(bias_flag=False)
    package = model_package("vit/linear")
    model = package.build_model(
        configuration("vit/linear", **settings, attn_query_model_config=linear)
    )
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    )
    assert layer.cfg.query_model_config == linear
    assert any(
        "memory" in name for name, _ in layer.projector.value_model.named_parameters()
    )
    for updates in (
        dict(attn_projection_model_config=linear),
        {
            f"attn_{role}_model_config": linear
            for role in ("query", "key", "value", "output")
        },
    ):
        with pytest.raises(ValueError, match="memory_flag"):
            configuration("vit/linear", **settings, **updates)


@pytest.mark.parametrize("name", [name for name in PACKAGES if name.startswith("vit/")])
@pytest.mark.parametrize(
    "field,value",
    [("attn_stack_hidden_dim", 11), ("attn_stack_dropout_probability", 0.125)],
)
def test_vit_projection_depth_bias_and_width_survive_other_stack_overrides(
    name, field, value
):
    settings = dict(
        attention_option=A.LinearAttentionConfig,
        attn_source_memory_flag=False,
        attn_source_memory_chunk_size=None,
        attn_num_layers=2,
        attn_bias_flag=False,
        attn_stack_gate_flag=True,
        attn_output_model_config=LinearLayerConfig(bias_flag=False),
    )
    model = (
        model_package(name)
        .build_model(configuration(name, **settings, **{field: value}))
        .eval()
    )
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    )
    projection = layer.projector.query_model
    assert len(projection) == 2
    assert projection.cfg.hidden_dim == (11 if field == "attn_stack_hidden_dim" else 8)
    assert not projection.cfg.layer_config.layer_model_config.bias_flag
    assert projection.cfg.layer_config.gate_config is not None
    assert run_model(model, name)[0].isfinite().all()


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear", "gpt/linear"])
def test_switched_attn_halting_respects_inherited_and_independent_stacks(name):
    settings = dict(
        attention_option=A.LinearAttentionConfig,
        attn_source_memory_flag=False,
        attn_source_memory_chunk_size=None,
        attn_num_layers=2,
        attn_stack_halting_flag=True,
        attn_output_model_config=LinearLayerConfig(bias_flag=False),
    )
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="halting_gate_config.last_layer_bias_option"):
        configuration(name, **settings)
    assert torch.equal(before, torch.random.get_rng_state())
    cfg = configuration(name, **settings, attn_halting_stack_independent_flag=True)
    model = model_package(name).build_model(cfg).eval()
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    )
    terms = []

    def observe(module, args, result):
        terms.append(result[-1])

    with layer.register_forward_hook(observe):
        result = run_model(model, name)
    assert len(terms) == 1 and terms[0].requires_grad and terms[0] > 0
    torch.testing.assert_close(result[-1], terms[0])
    gradients = torch.autograd.grad(
        terms[0], tuple(layer.parameters()), allow_unused=True
    )
    assert any(g is not None and g.isfinite().all() and g.any() for g in gradients)


@pytest.mark.parametrize("site", ["image", "translation"])
@pytest.mark.parametrize("shared", [False, True])
def test_adaptive_generator_penalty_must_have_a_loss_path_in_real_models(site, shared):
    from models._projection_model import default_adaptive_projection
    from tests.model_packages.test_grouped_attention_memory import build_config
    from tests.model_packages.test_mlp_mixer_source_memory import (
        configuration as mixer_config,
    )
    from tests.unit.test_halting import stick_config

    key = default_adaptive_projection(hidden_dim=8, num_layers=3)
    generator = key.adaptive_augmentation_config.bias_config.model_config
    controller = stick_config(input_dim=8, ponder_cost_weight=0.2)
    if shared:
        generator.shared_halting_config = controller
    else:
        generator.layer_config.halting_config = controller
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="bias_config.*auxiliary loss"):
        if site == "image":
            mixer_config(
                "mlp_mixer/linear",
                token_mixer_option=A.LinearAttentionConfig,
                token_mixer_num_heads=2,
                token_mixer_key_model_config=key,
            )
        else:
            build_config(
                "transformer/linear",
                dict(
                    attn_source_memory_flag=False,
                    decoder_cross_attn_option=A.LinearAttentionConfig,
                    decoder_cross_attn_key_model_config=key,
                ),
            )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", PACKAGES)
def test_self_processing_opt_out_keeps_only_the_feed_forward_path(name):
    from emperor.transformer import TransformerDecoderLayer, TransformerEncoderLayer

    package = model_package(name)
    options = parse_overrides(name, "--attn-enabled-flag", "false")
    assert options["attn_enabled_flag"] is False
    assert (
        package.runtime_defaults_spec.serialize_overrides(options)["ATTN_ENABLED_FLAG"]
        is False
    )
    config = configuration(
        name, attn_source_memory_flag=False, attn_num_heads=3, **options
    )
    model = package.build_model(config).eval()
    (layer,) = (
        m
        for m in model.modules()
        if isinstance(m, (TransformerEncoderLayer, TransformerDecoderLayer))
    )
    assert layer.self_attention_layer is layer.self_attention_model is None
    assert not any("self_attention" in key for key in model.state_dict())
    outputs = run_model(model, name)
    loss = sum(
        item.square().mean() for item in outputs if isinstance(item, torch.Tensor)
    )
    assert loss.isfinite()
    loss.backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all()
        for p in layer.feed_forward_model.parameters()
    )
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize(
    "settings, reason",
    [
        ({"attn_source_memory_flag": True}, "source_memory_flag"),
        ({"attn_variant_config": A.SelfAttentionConfig()}, "variant_config"),
        (
            {"attn_query_model_config": LinearLayerConfig(bias_flag=False)},
            "query_model_config",
        ),
        ({"expert_attention_use_kv_expert_models_flag": True}, "expert"),
        (
            {
                "attention_option": A.SoftMixtureAttentionConfig,
                "attention_soft_moe_slots_per_expert": 2,
            },
            "attention_soft_moe",
        ),
    ],
)
def test_disabled_self_processing_rejects_attention_only_components(settings, reason):
    with pytest.raises(ValueError, match=reason):
        configuration(
            "vit/expert_linear",
            attn_enabled_flag=False,
            **({"attn_source_memory_flag": False} | settings),
        )


@pytest.mark.parametrize(
    "name", ["vit/linear", "gpt/linear_adaptive", "bert/expert_linear_adaptive"]
)
@pytest.mark.parametrize(
    "control",
    ["stack_gate_flag", "stack_halting_flag", "memory_flag", "recurrent_flag"],
)
def test_disabled_self_processing_rejects_projection_controllers(name, control):
    with pytest.raises(ValueError, match=control):
        configuration(
            name,
            attn_source_memory_flag=False,
            attn_enabled_flag=False,
            **{"attn_" + control: True},
        )


def test_typed_vit_options_preserve_the_flag_without_creating_a_router():
    from dataclasses import replace

    from emperor.transformer import DisabledSelfAttentionConfig
    from models.vit.linear.config_builder import VitLinearConfigBuilder
    from models.vit.linear.runtime_defaults import runtime_from_flat

    runtime = runtime_from_flat(
        {"attn_enabled_flag": False, "attention_option": A.FourierMixerConfig}
    )
    assert runtime.attention_options.enabled_flag is False
    cfg = VitLinearConfigBuilder(runtime=runtime).build()
    layer = cfg.experiment_config.encoder_config.layer_config.layer_model_config
    assert layer.attention_config == DisabledSelfAttentionConfig(
        batch_first_flag=True, causal_attention_mask_flag=False
    )
    invalid = replace(
        runtime, attention_options=replace(runtime.attention_options, enabled_flag=0)
    )
    with pytest.raises(TypeError, match="enabled_flag"):
        VitLinearConfigBuilder(runtime=invalid).build()


@pytest.mark.parametrize("name", [name for name in PACKAGES if "expert" in name])
def test_inactive_mixture_attention_selector_does_not_bind_a_router(name):
    from emperor.experts import SoftMixtureOfExpertsConfig, SoftMoERouterConfig

    package = model_package(name)
    cfg = configuration(
        name,
        attn_enabled_flag=False,
        attn_source_memory_flag=False,
        attention_option=A.SoftMixtureAttentionConfig,
        expert_option=SoftMixtureOfExpertsConfig,
        soft_moe_num_experts=3,
        soft_moe_slots_per_expert=2,
        ff_num_layers=1,
    )
    model = package.build_model(cfg)
    routers = [
        path
        for path, module in model.named_modules()
        if isinstance(getattr(module, "cfg", None), SoftMoERouterConfig)
    ]
    assert len(routers) == 2 and all("feed_forward" in path for path in routers)
