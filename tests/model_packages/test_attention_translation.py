"""Translation path selection at the public package boundary."""

import pytest
import torch

import emperor.attention as A
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerDecoderLayer, TransformerEncoderLayer
from model_runtime.inspection.schema import configuration_schema
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import model_package
from tests.model_packages.test_grouped_attention_memory import (
    PACKAGES,
    build_config,
    execute,
    parse_overrides,
)

TRANSLATORS = [name for name in PACKAGES if name.startswith("transformer/")]


@pytest.fixture(autouse=True)
def isolated_seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9035)
        yield


def _model(name, **options):
    settings = dict(
        source_sequence_length=4,
        target_sequence_length=3,
        attn_source_memory_flag=False,
    )
    settings.update(options)
    return model_package(name).build_model(build_config(name, settings)).eval()


@pytest.mark.parametrize("name", TRANSLATORS)
@pytest.mark.parametrize(
    "encoder,decoder", [(False, True), (True, False), (False, False)]
)
def test_scoped_self_attention_switches_keep_cross_and_feed_forward(
    name, encoder, decoder
):
    overrides = parse_overrides(
        name,
        "--encoder-attn-enabled-flag",
        str(encoder).lower(),
        "--decoder-self-attn-enabled-flag",
        str(decoder).lower(),
    )
    model = _model(
        name,
        **overrides,
        encoder_attn_num_heads=2 if encoder else 3,
        decoder_self_attn_num_heads=2 if decoder else 3,
    )
    (source,) = (m for m in model.modules() if isinstance(m, TransformerEncoderLayer))
    (target,) = (m for m in model.modules() if isinstance(m, TransformerDecoderLayer))
    for layer, enabled in ((source, encoder), (target, decoder)):
        assert (layer.self_attention_layer is not None) is enabled
        assert (layer.self_attention_model is not None) is enabled
        assert (
            any("self_attention_layer" in key for key in layer.state_dict()) is enabled
        )
    assert target.cross_attention_model is not None
    logits, aux = execute(model, name)
    assert logits.shape == (2, 3, 32) and logits.isfinite().all()
    assert aux.ndim == 0 and aux.isfinite()
    changed, _ = model(
        torch.tensor([[2, 7, 3, 0], [2, 9, 10, 3]]),
        torch.tensor([[2, 11, 3], [2, 12, 3]]),
    )
    assert not torch.equal(changed[0], logits[0])
    torch.testing.assert_close(changed[1], logits[1])
    (logits.square().mean() + aux).backward()
    for branch in (
        source.feed_forward_model,
        target.feed_forward_model,
        target.cross_attention_model,
    ):
        assert any(
            p.grad is not None and p.grad.count_nonzero() for p in branch.parameters()
        )


@pytest.mark.parametrize("name", TRANSLATORS)
def test_translation_self_switches_have_no_shared_or_cross_control(name):
    package = model_package(name)
    fields = {field.key: field for field in configuration_schema(package).fields}
    for key in ("ENCODER_ATTN_ENABLED_FLAG", "DECODER_SELF_ATTN_ENABLED_FLAG"):
        assert package.runtime_defaults_spec.current_value(key) is True
        assert fields[key].value_type == "bool" and fields[key].choices == (True, False)
    for key in ("ATTN_ENABLED_FLAG", "DECODER_CROSS_ATTN_ENABLED_FLAG"):
        assert key not in fields
        with pytest.raises(SystemExit):
            parse_overrides(name, "--" + key.lower().replace("_", "-"), "false")
    with pytest.raises(ValueError, match="decoder_cross_attn_num_heads"):
        _model(
            name, decoder_self_attn_enabled_flag=False, decoder_cross_attn_num_heads=3
        )


def test_translation_nested_switch_rejects_cross_and_non_boolean_values():
    from dataclasses import replace

    from models.transformer.linear.config_builder import TransformerLinearConfigBuilder
    from models.transformer.linear.runtime_defaults import DEFAULT_RUNTIME
    from models.transformer.linear.runtime_options import TransformerAttentionOptions

    disabled = TransformerAttentionOptions(enabled_flag=False)
    with pytest.raises(ValueError, match="cross"):
        TransformerLinearConfigBuilder(
            runtime=replace(DEFAULT_RUNTIME, decoder_cross_attention_options=disabled)
        )
    with pytest.raises(TypeError, match="enabled_flag"):
        TransformerLinearConfigBuilder(
            runtime=replace(
                DEFAULT_RUNTIME,
                encoder_attention_options=replace(disabled, enabled_flag=0),
            )
        )


def test_shared_attention_options_only_apply_to_remaining_live_paths():
    name = "transformer/linear"
    model = _model(
        name,
        encoder_attn_enabled_flag=False,
        attn_add_key_value_bias_flag=True,
        attn_zero_attention_flag=True,
        attn_source_memory_flag=True,
        attn_source_memory_chunk_size=2,
        attn_output_model_config=LinearLayerConfig(bias_flag=False),
    )
    (target,) = (m for m in model.modules() if isinstance(m, TransformerDecoderLayer))
    assert target.self_attention_model.projector.source_memory is not None
    assert target.cross_attention_model.cfg.add_key_value_bias_flag
    assert target.cross_attention_model.cfg.zero_attention_flag
    assert target.cross_attention_model.cfg.output_model_config.bias_flag is False
    assert execute(model, name)[0].isfinite().all()
    for active in (
        {"encoder_attn_source_memory_flag": True},
        {"encoder_attn_output_model_config": LinearLayerConfig(bias_flag=False)},
        {"decoder_self_attn_enabled_flag": False, "attn_source_memory_flag": True},
    ):
        with pytest.raises(ValueError, match="requires enabled attention"):
            _model(name, encoder_attn_enabled_flag=False, **active)


@pytest.mark.parametrize(
    "flag", ["stack_gate_flag", "stack_halting_flag", "memory_flag", "recurrent_flag"]
)
def test_projection_controls_require_a_live_attention_path(flag):
    package = model_package("transformer/linear")
    values = {"decoder_self_attn_enabled_flag": False, f"attn_{flag}": True}
    runtime = package.bind_runtime_defaults(values)
    if flag == "memory_flag":
        role = "dynamic_memory_options"
    elif flag == "recurrent_flag":
        role = "recurrent_controller_options"
    else:
        role = "layer_controller_options"
    assert getattr(getattr(runtime.decoder_cross_attention_options, role), flag)
    assert not getattr(getattr(runtime.decoder_self_attention_options, role), flag)
    with pytest.raises(ValueError, match=f"decoder_self_attn_{flag}"):
        package.bind_runtime_defaults(values | {f"decoder_self_attn_{flag}": True})


def test_expert_kv_settings_require_a_live_self_path():
    name = "transformer/expert_linear"
    options = dict(
        encoder_attn_enabled_flag=False, expert_attention_use_kv_expert_models_flag=True
    )
    model = _model(name, **options)
    (target,) = (m for m in model.modules() if isinstance(m, TransformerDecoderLayer))
    assert target.self_attention_model.cfg.use_kv_expert_models_flag
    with pytest.raises(ValueError, match="expert key/value"):
        _model(name, **options, decoder_self_attn_enabled_flag=False)


@pytest.mark.parametrize("name", [name for name in TRANSLATORS if "expert" in name])
def test_decoder_soft_moe_uses_past_targets_with_only_cross_attention(name):
    model = _model(
        name,
        encoder_attn_enabled_flag=False,
        decoder_self_attn_enabled_flag=False,
        expert_option=SoftMixtureOfExpertsConfig,
        slots_per_expert=2,
        target_sequence_length=5,
    )
    source = torch.tensor([[2, 8, 3, 0], [2, 9, 10, 3]])
    target = torch.tensor([[2, 4, 5, 6, 3], [2, 11, 15, 12, 3]])
    full, _ = model(source, target)
    for stop in range(1, target.size(1)):
        prefix, _ = model(source, target[:, :stop])
        torch.testing.assert_close(prefix, full[:, :stop], atol=2e-6, rtol=2e-5)
    target[:, 1] = 17
    changed, _ = model(source, target)
    assert not torch.allclose(changed[:, 3:], full[:, 3:])


def test_encoder_only_expansion_sizes_cross_with_decoder_self_off():
    name = "transformer/linear"
    model = _model(
        name,
        decoder_self_attn_enabled_flag=False,
        encoder_sequence_expansion_flag=True,
        encoder_sequence_expansion_max_new_tokens=2,
        encoder_sequence_expansion_model_config=LinearLayerConfig(bias_flag=True),
    )
    (target,) = (m for m in model.modules() if isinstance(m, TransformerDecoderLayer))
    cross = target.cross_attention_model.cfg
    assert (cross.target_sequence_length, cross.source_sequence_length) == (3, 6)
    assert not hasattr(target.cfg.self_attention_config, "target_sequence_length")
    assert execute(model, name)[0].isfinite().all()


@pytest.mark.parametrize("name", TRANSLATORS)
def test_independent_paths_choose_three_implementations_from_the_cli(name):
    template = A.LinearAttentionConfig(epsilon=0.012, chunk_size=2)
    output = LinearLayerConfig(bias_flag=False)
    opts = parse_overrides(
        name,
        "--encoder-attn-option",
        "DepthwiseMixerConfig",
        "--decoder-self-attn-option",
        "RetentionConfig",
        "--decoder-cross-attn-option",
        "LinearAttentionConfig",
        "--decoder-cross-attn-variant-config",
        serialize_config_value(template),
        "--decoder-cross-attn-output-model-config",
        serialize_config_value(output),
    )
    default = _model(name)
    model = _model(name, **opts)
    baseline = (
        A.SparseTopKAttentionConfig if "expert" in name else A.SelfAttentionConfig
    )
    assert any(type(m) is baseline().registry_owner() for m in default.modules())
    assert not any(type(m) is baseline().registry_owner() for m in model.modules())
    events = []

    def record(module, args, kwargs, result):
        q, k = args[:2] if args else (kwargs["q"], kwargs["k"])
        events.append((type(module), q.shape[1], k.shape[1]))

    types = [
        config().registry_owner()
        for config in (
            A.DepthwiseMixerConfig,
            A.RetentionConfig,
            A.LinearAttentionConfig,
        )
    ]
    layers = [m for m in model.modules() if type(m) in types]
    assert len(layers) == 3
    (cross,) = [m for m in layers if type(m) is types[-1]]
    assert cross.cfg.epsilon == 0.012
    assert cross.cfg.output_model_config == output
    handles = [m.register_forward_hook(record, with_kwargs=True) for m in layers]
    try:
        logits, aux = execute(model, name)
    finally:
        for handle in handles:
            handle.remove()
    assert events == [(types[0], 4, 4), (types[1], 3, 3), (types[2], 3, 4)]
    loss = (logits * torch.randn_like(logits)).sum() + aux
    loss.backward()
    for module in layers:
        grads = [p.grad for p in module.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.isfinite().all() for g in grads)
        assert any(g.count_nonzero() for g in grads)


@pytest.mark.parametrize(
    "family",
    [
        A.SelfAttentionConfig,
        A.LinearAttentionConfig,
        A.PerformerAttentionConfig,
        A.DifferentialAttentionConfig,
        A.LinformerAttentionConfig,
        A.SynthesizerAttentionConfig,
    ],
)
def test_translation_cross_uses_unequal_lengths_and_observes_source(family):
    name = "transformer/linear"
    model = _model(name, decoder_cross_attn_option=family)
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is family().registry_owner()
        and m.cfg.source_sequence_length == 4
        and m.cfg.target_sequence_length == 3
    )
    calls = []

    def observe(module, args, result):
        calls.append(result[0])

    with layer.register_forward_hook(observe):
        logits, aux = execute(model, name)
        alternates = model(
            torch.tensor([[2, 7, 3, 0], [2, 9, 10, 3]]),
            torch.tensor([[2, 11, 3], [2, 12, 3]]),
        )[0]
    assert logits.shape == (2, 3, 32)
    assert len(calls) == 2 and calls[0].shape == (2, 3, 8)
    assert not torch.equal(logits[0], alternates[0])
    torch.testing.assert_close(logits[1], alternates[1])
    (grad,) = torch.autograd.grad(logits.square().sum() + aux, calls[0])
    assert grad.isfinite().all() and grad.count_nonzero()


def test_shared_choice_and_local_overrides_remain_distinct():
    model = _model(
        "transformer/linear",
        attn_option=A.LinearAttentionConfig,
        encoder_attn_option=A.GMLPMixerConfig,
        decoder_self_attn_query_model_config=LinearLayerConfig(bias_flag=False),
    )
    layers = [
        m
        for m in model.modules()
        if type(m) is A.LinearAttentionConfig().registry_owner()
    ]
    assert len(layers) == 2
    for layer in layers:
        if layer.causal_attention_mask_flag:
            assert layer.cfg.query_model_config.bias_flag is False
        else:
            assert layer.cfg.query_model_config is None
    assert execute(model, "transformer/linear")[0].isfinite().all()


def test_translation_rejects_expert_kv_settings_on_a_replaced_self_path():
    with pytest.raises(ValueError, match="expert key/value"):
        _model(
            "transformer/expert_linear",
            expert_attention_use_kv_expert_models_flag=True,
            encoder_attn_option=A.LinearAttentionConfig,
        )


@pytest.mark.parametrize(
    "setting,family",
    [
        ("encoder_attn_option", A.RetentionConfig),
        ("decoder_self_attn_option", A.FourierMixerConfig),
        ("decoder_cross_attn_option", A.GMLPMixerConfig),
    ],
)
def test_incompatible_roles_never_fall_back_to_default(setting, family):
    with pytest.raises((ValueError, TypeError), match="attention|attn|[Aa]ttention"):
        _model("transformer/linear", **{setting: family})


@pytest.mark.parametrize(
    "choices,reason",
    [
        (
            {
                "decoder_cross_attn_variant_config": A.PerformerAttentionConfig(
                    feature_count=0
                )
            },
            "feature_count",
        ),
        (
            {
                "decoder_cross_attn_variant_config": A.SelfAttentionConfig(
                    window_radius=3
                )
            },
            "cross-attention",
        ),
        (
            {"encoder_attn_variant_config": A.DepthwiseMixerConfig(kernel_size=0)},
            "kernel_size",
        ),
        (
            {"decoder_self_attn_variant_config": A.MambaMixerConfig(state_dim=-1)},
            "state_dim",
        ),
    ],
)
def test_translation_preflights_all_paths_before_model_allocation(choices, reason):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=reason):
        build_config(
            "transformer/linear", {"attn_source_memory_flag": False, **choices}
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", TRANSLATORS)
def test_translation_cross_template_cannot_reduce_the_declared_decoder_capacity(name):
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="query_offset"):
        build_config(
            name,
            {
                "attn_source_memory_flag": False,
                "source_sequence_length": 7,
                "target_sequence_length": 5,
                "decoder_cross_attn_variant_config": A.SynthesizerAttentionConfig(
                    query_offset=1
                ),
            },
        )
    assert torch.equal(before, torch.random.get_rng_state())


def test_global_local_window_stays_on_both_self_paths():
    model = _model("transformer/linear", attn_window_radius=2)
    self_layers = [
        m
        for m in model.modules()
        if type(m) is A.SelfAttentionConfig().registry_owner()
    ]
    assert len(self_layers) == 2 and all(
        layer.cfg.window_radius == 2 for layer in self_layers
    )
    assert execute(model, "transformer/linear")[0].isfinite().all()


@pytest.mark.parametrize("role", ["query", "key", "value", "output"])
@pytest.mark.parametrize(
    "family",
    [A.SelfAttentionConfig, A.LinearAttentionConfig, A.PerformerAttentionConfig],
)
def test_cross_path_rejects_context_sharing_before_model_allocation(role, family):
    from tests.unit.test_attention_adaptive_grouping import (
        grouped_projection_model_config,
    )

    config = grouped_projection_model_config(2)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=f"cross.*{role}_model_config"):
        build_config(
            "transformer/linear",
            dict(
                attn_source_memory_flag=False,
                source_sequence_length=6,
                target_sequence_length=4,
                decoder_cross_attn_option=family,
                **{f"decoder_cross_attn_{role}_model_config": config},
            ),
        )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize(
    "family",
    [A.LinearAttentionConfig, A.DifferentialAttentionConfig, A.SelfAttentionConfig],
)
def test_cross_projection_penalties_ignore_added_target_padding(family):
    from contextlib import ExitStack

    from tests.unit.test_attention_projection_roles import _penalized_expert

    template, _ = _penalized_expert()
    model = _model(
        "transformer/linear",
        source_sequence_length=7,
        target_sequence_length=5,
        decoder_cross_attn_option=family,
        decoder_cross_attn_projection_model_config=template,
    )
    (layer,) = (
        m
        for m in model.modules()
        if type(m) is family().registry_owner()
        and m.cfg.source_sequence_length == 7
        and m.cfg.target_sequence_length == 5
    )
    source = torch.tensor([[2, 5, 7, 9, 13, 16, 3], [2, 11, 0, 17, 5, 3, 0]])
    target = torch.tensor([[2, 7, 9], [2, 8, 3]])
    padded = torch.nn.functional.pad(target, (0, 2))
    observations = {}

    def record(module, args, state):
        observations[module] = (args[0].hidden.size(0), state.loss)

    short, short_loss = model(source, target)
    with ExitStack() as context:
        for role in ("query", "key", "value", "output"):
            child = getattr(layer.projector, role + "_model")
            context.enter_context(child.register_forward_hook(record))
        long, long_loss = model(source, padded)
    assert [
        observations[getattr(layer.projector, role + "_model")][0]
        for role in ("query", "key", "value", "output")
    ] == [6, 12, 12, 6]
    torch.testing.assert_close(long[:, :3], short, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(long_loss, short_loss, rtol=1e-6, atol=1e-7)
    terms = [v[1] for v in observations.values()]
    torch.testing.assert_close(sum(terms), long_loss)
    derivatives = torch.autograd.grad(long_loss, terms, retain_graph=True)
    assert all(t.item() == 1 for t in derivatives)
    parameters = tuple(layer.parameters())
    initial, revised = (
        torch.autograd.grad(loss, parameters, allow_unused=True)
        for loss in (short_loss, long_loss)
    )
    assert any(g is not None and g.count_nonzero() for g in initial)
    torch.testing.assert_close(initial, revised, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    "name", ["transformer/expert_linear", "transformer/expert_linear_adaptive"]
)
@pytest.mark.parametrize("coupling", ["capacity", "branch"])
@pytest.mark.parametrize("self_enabled", [True, False])
def test_causal_decoder_cannot_share_sparse_cross_query_routes(
    name, coupling, self_enabled
):
    from copy import deepcopy

    from tests.unit.test_attention_sparse_isolation import configure_coupling

    baseline = _model(name, source_sequence_length=7, target_sequence_length=5)
    (layer,) = (
        m
        for m in baseline.modules()
        if type(m) is A.SparseTopKAttentionConfig().registry_owner()
        and m.cfg.source_sequence_length == 7
        and m.cfg.target_sequence_length == 5
    )
    template = A.SparseTopKAttentionConfig(
        experts_config=deepcopy(layer.cfg.experts_config)
    )
    template.experts_config.weighted_parameters_flag = True
    configure_coupling(template, coupling)
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match=r"independent token routing.*experts_config"):
        build_config(
            name,
            dict(
                source_sequence_length=7,
                target_sequence_length=5,
                attn_source_memory_flag=False,
                decoder_self_attn_enabled_flag=self_enabled,
                decoder_cross_attn_variant_config=template,
            ),
        )
    assert torch.equal(before, torch.random.get_rng_state())
