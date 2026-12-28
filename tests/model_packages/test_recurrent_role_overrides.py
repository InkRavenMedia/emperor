"""Public recurrent role selection and the package boundaries that consume it."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.layers import (
    ActivationOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.transformer import TransformerEncoderLayerState
from model_runtime.inspection import configuration_schema
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_recurrent_variants import (
    SEQUENCES,
    cli_values,
    experiment_configuration,
    inputs_for,
    run_model,
    walk,
)

HRM = HierarchicalReasoningModelRecurrentConfig
TRM = TinyRecursiveModelRecurrentConfig
HRM_OPTIONS = dict(recurrent_flag=True, recurrent_composition_option=HRM)


def pointwise():
    return LayerConfig(
        activation=ActivationOptions.TANH,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=LinearLayerConfig(bias_flag=True),
    )


def stack():
    return LayerStackConfig(
        num_layers=2,
        hidden_dim=7,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=LastLayerBiasOptions.ENABLED,
        layer_config=pointwise(),
    )


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_catalog_cli_selects_high_and_retains_native_low(name):
    torch.manual_seed(41)
    package = model_package(name)
    family = name.split("/")[0]
    schema = {field.key: field for field in configuration_schema(package).fields}
    for role in ("HIGH", "LOW"):
        field = schema[f"RECURRENT_{role}_BLOCK_CONFIG"]
        assert field.nullable and field.default is None
        conditions = {rule.key: rule.values for rule in field.applicable_when}
        assert conditions == {
            "RECURRENT_FLAG": (True,),
            "RECURRENT_COMPOSITION_OPTION": (HRM.__name__,),
        }
    for key in (
        "INITIAL_ITERATIONS",
        "ITERATION_INCREMENT",
        "FORWARD_CALLS_BEFORE_ITERATION_INCREMENT",
        "SMOOTH_ITERATION_GROWTH_FLAG",
        "NO_GRADIENT_TRANSITION_COUNT",
        "GRADIENT_TRANSITION_COUNT",
    ):
        assert f"RECURRENT_{key}" in schema
    for key, variant in (
        ("HIGH_CYCLES", HRM),
        ("LOW_CYCLES", HRM),
        ("LATENT_UPDATES_PER_ANSWER_UPDATE", TRM),
        ("ANSWER_UPDATE_COUNT", TRM),
        ("MAX_STEPS", RecurrentLayerConfig),
    ):
        conditions = {
            rule.key: rule.values for rule in schema["RECURRENT_" + key].applicable_when
        }
        expected = (variant.__name__,)
        if key == "MAX_STEPS":
            expected += ("MultiRateRecurrentConfig",)
            if family not in {"transformer", "gpt"}:
                expected += (
                    "FixedPointRecurrentConfig",
                    "GlobalWorkspaceRecurrentConfig",
                    "EnergyDescentRecurrentConfig",
                    "GuidedParticlesRecurrentConfig",
                    "SynchronyRecurrentConfig",
                    "CallStackRecurrentConfig",
                    "LatentTreeRecurrentConfig",
                    "PredictiveCorrectionRecurrentConfig",
                )
        if key == "MAX_STEPS" and family == "linears":
            expected += ("LatentProgramRecurrentConfig",)
        if key == "MAX_STEPS" and family == "bert":
            expected += ("FlowReasoningRecurrentConfig",)
        if key == "MAX_STEPS" and family in {"bert", "vit", "mlp_mixer", "gpt"}:
            expected += ("SegmentMemoryRecurrentConfig",)
            if family != "gpt":
                expected += ("EvolvingGraphRecurrentConfig",)
            else:
                expected += ("AppendOnlyThoughtRecurrentConfig",)
        if key == "MAX_STEPS" and family in {
            "linears",
            "experts",
            "parametric",
            "bert",
            "vit",
        }:
            expected += ("DenoisedBlocksRecurrentConfig",)
        assert conditions["RECURRENT_COMPOSITION_OPTION"] == expected

    template = pointwise()
    options = cli_values(
        package,
        [
            "--recurrent-flag",
            "true",
            "--recurrent-composition-option",
            HRM.__name__,
            "--recurrent-high-block-config",
            serialize_config_value(template),
            "--recurrent-no-gradient-transition-count",
            "0",
        ],
        preset=package.preset_name(package.default_preset),
    )
    assert options["recurrent_high_block_config"] == template
    config = experiment_configuration(package, family, options)
    owners = [x for x in walk(config.experiment_config) if isinstance(x, HRM)]
    assert len(owners) == (2 if family == "transformer" else 1)
    for owner in owners:
        assert owner.high_block_config == template
        assert owner.low_block_config != template
        native = serialize_config_value(owner.low_block_config)
        assert (
            package.runtime_defaults_spec.parse_value(
                "RECURRENT_LOW_BLOCK_CONFIG", native
            )
            == owner.low_block_config
        )
    model = package.build_model(config).eval()
    if family == "transformer":
        ids = inputs_for(name)
        output = model(ids, ids)
        logits = output[0] if isinstance(output, tuple) else output
    else:
        inputs = (
            inputs_for(name)
            if family in SEQUENCES
            else torch.randn(2, config.input_dim)
        )
        logits = run_model(model, name, inputs)[0]
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    for recurrent in model.modules():
        if isinstance(recurrent, HRM().registry_owner()):
            for block in (recurrent.step.high_model, recurrent.step.low_model):
                gradients = [p.grad for p in block.parameters() if p.grad is not None]
                assert gradients and all(
                    torch.isfinite(grad).all() for grad in gradients
                )


@pytest.mark.parametrize(
    "high,low",
    [
        (None, None),
        (pointwise(), None),
        (None, pointwise()),
        (stack(), pointwise()),
        (pointwise(), stack()),
        (stack(), stack()),
    ],
)
def test_role_precedence_fresh_ownership_and_restore(high, low):
    torch.manual_seed(73)
    package = model_package("linears/linear")
    options = dict(**HRM_OPTIONS, hidden_dim=4, stack_num_layers=1)
    native = package.build_configuration(
        config_overrides=options
    ).experiment_config.model_config
    if high == low and high is not None:
        low = high
    supplied = dict(
        options, recurrent_high_block_config=high, recurrent_low_block_config=low
    )
    saved = deepcopy(supplied)
    config = package.build_configuration(config_overrides=supplied)
    owner = config.experiment_config.model_config
    assert owner.high_block_config == (high or native.high_block_config)
    assert owner.low_block_config == (low or native.low_block_config)
    model = package.build_model(config).eval()
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    inputs = torch.randn(2, config.input_dim)
    reference = run_model(model, "linears/linear", inputs)[0]
    actual = run_model(restored, "linears/linear", inputs)[0]
    assert torch.equal(actual, reference)
    reference.square().sum().backward()
    actual.square().sum().backward()
    pointers = set()
    for instance in (model, restored):
        for role in (
            instance.main_model.step.high_model,
            instance.main_model.step.low_model,
        ):
            role_pointers = {
                x.untyped_storage().data_ptr()
                for x in (*role.parameters(), *role.buffers())
            }
            assert role_pointers and role_pointers.isdisjoint(pointers)
            pointers.update(role_pointers)
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in role.parameters()
            )
    for p, q in zip(model.parameters(), restored.parameters(), strict=True):
        if p.grad is not None:
            assert torch.equal(p.grad, q.grad)
    assert supplied == saved


@pytest.mark.parametrize(
    "name",
    [
        "linears/linear",
        "vit/expert_linear_adaptive",
        "transformer/linear",
        "parametric/parametric_vector",
    ],
)
@pytest.mark.parametrize(
    "enabled,variant", [(False, HRM), (True, RecurrentLayerConfig), (True, TRM)]
)
def test_inactive_role_fails_explicitly(name, enabled, variant):
    with pytest.raises(ValueError, match="recurrent_low_block_config requires"):
        model_package(name).build_configuration(
            config_overrides=dict(
                recurrent_flag=enabled,
                recurrent_composition_option=variant,
                recurrent_low_block_config=pointwise(),
            )
        )


@pytest.mark.parametrize("name", ["experts/linear", "experts/linear_adaptive"])
@pytest.mark.parametrize("variant", [RecurrentLayerConfig, TRM, HRM])
@pytest.mark.parametrize("clustered", [False, True])
def test_soft_classifier_keeps_one_token_axis(name, variant, clustered):
    package = model_package(name)
    config = package.build_configuration(
        config_overrides=dict(
            recurrent_flag=True,
            recurrent_composition_option=variant,
            **(
                dict(cluster_flag=True, cluster_x_axis_total_neurons=2)
                if clustered
                else {}
            ),
            expert_option=SoftMixtureOfExpertsConfig,
            batch_size=2,
            hidden_dim=8,
        )
    )
    model = package.build_model(config).eval()
    logits = run_model(model, name, torch.randn(2, config.input_dim))[0]
    assert logits.shape == (2, config.output_dim)
    logits.square().mean().backward()
    if not clustered:
        assert model.single_token_sequence
    elif variant is HRM:
        roles = [
            role
            for owner in model.modules()
            if isinstance(owner, HRM().registry_owner())
            for role in (owner.step.high_model, owner.step.low_model)
        ]
        assert len(roles) == 4
        storage = set()
        for role in roles:
            pointers = {
                t.untyped_storage().data_ptr()
                for t in (*role.parameters(), *role.buffers())
                if t.numel()
            }
            assert pointers and pointers.isdisjoint(storage)
            storage.update(pointers)


@pytest.mark.parametrize("variant", [TRM, HRM])
def test_masked_word_mixer_keeps_requested_variant(variant):
    from models.mlp_mixer.expert_linear_adaptive.config_builder import (
        MlpMixerExpertLinearAdaptiveConfigBuilder,
    )
    from models.mlp_mixer.expert_linear_adaptive.runtime_defaults import (
        runtime_from_flat,
    )

    runtime = runtime_from_flat(
        dict(
            hierarchical_masked_word_flag=True,
            sequence_length=6,
            token_mixer_expert_option=SoftMixtureOfExpertsConfig,
            recurrent_flag=True,
            recurrent_composition_option=variant,
            batch_size=2,
            hidden_dim=8,
            **({"recurrent_high_block_config": pointwise()} if variant is HRM else {}),
        )
    )
    config = MlpMixerExpertLinearAdaptiveConfigBuilder(runtime=runtime).build()
    assert isinstance(config.experiment_config.encoder_config, variant)
    model = model_package("mlp_mixer/expert_linear_adaptive").build_model(config).eval()
    mask = torch.tensor([[False] * 4 + [True] * 2, [False] * 5 + [True]])
    hidden = torch.randn(2, 6, 8, requires_grad=True)
    result = model.transformer(
        TransformerEncoderLayerState(hidden=hidden, key_padding_mask=mask)
    )
    assert result.hidden.shape == hidden.shape and torch.equal(
        result.key_padding_mask, mask
    )
    result.hidden.square().mean().backward()
    assert torch.isfinite(hidden.grad).all()


def test_bert_final_normalization_uses_package_position_with_pointwise_readout():
    package = model_package("bert/linear")
    for position in (LayerNormPositionOptions.BEFORE, LayerNormPositionOptions.AFTER):
        cfg = experiment_configuration(
            package, "bert", dict(**HRM_OPTIONS, layer_norm_position=position)
        )
        original = cfg.experiment_config.encoder_config
        changed = replace(
            cfg,
            experiment_config=replace(
                cfg.experiment_config,
                encoder_config=replace(original, high_block_config=pointwise()),
            ),
        )
        assert (
            package.build_model(changed).encoder_layer_norm.position
            == package.build_model(cfg).encoder_layer_norm.position
        )


@pytest.mark.parametrize("prefix", ["main_model.", "main_model.step."])
def test_linears_checkpoint_recovers_only_unambiguous_role_depth(prefix):
    package = model_package("linears/linear")
    shapes = {
        f"{prefix}{role}_model.layers.{i}.model.weight_params": (8, 8)
        for role in ("low", "high")
        for i in range(3)
    }
    assert package.checkpoint_config_overrides(shapes) == {
        "hidden_dim": 8,
        "stack_num_layers": 3,
    }
    del shapes[prefix + "low_model.layers.2.model.weight_params"]
    assert "stack_num_layers" not in package.checkpoint_config_overrides(shapes)


def test_linears_checkpoint_uses_role_boundary_widths_with_distinct_interiors():
    package = model_package("linears/linear")
    cfg = package.build_configuration(
        config_overrides=dict(
            **HRM_OPTIONS,
            hidden_dim=4,
            recurrent_high_block_config=stack(),
            recurrent_low_block_config=replace(stack(), hidden_dim=5),
        )
    )
    shapes = {
        name: tuple(tensor.shape)
        for name, tensor in package.build_model(cfg).state_dict().items()
    }
    recovered = package.checkpoint_config_overrides(shapes)
    assert recovered["hidden_dim"] == 4 and recovered["stack_num_layers"] == 2


@pytest.mark.parametrize("swap", [True, False])
def test_gpt_role_swap_respects_prefix_and_inherited_causal_attention(swap):
    package = model_package("gpt/linear")
    template = experiment_configuration(
        package, "gpt", dict(**HRM_OPTIONS)
    ).experiment_config.decoder_config.high_block_config
    encoded = serialize_config_value(template)
    native = package.runtime_defaults_spec.parse_value(
        "RECURRENT_HIGH_BLOCK_CONFIG", encoded
    )
    cfg = experiment_configuration(
        package,
        "gpt",
        dict(
            **HRM_OPTIONS,
            recurrent_high_block_config=native if swap else pointwise(),
            recurrent_low_block_config=pointwise() if swap else native,
        ),
    )
    model = package.build_model(cfg).eval()
    inputs = inputs_for("gpt/linear")
    alternate = inputs.clone()
    alternate[:, -1] = 6
    a, b = (run_model(model, "gpt/linear", x)[0] for x in (inputs, alternate))
    torch.testing.assert_close(a[:, :-1], b[:, :-1])


@pytest.mark.parametrize(
    "variant", ["linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive"]
)
def test_transformer_scoped_overrides_take_precedence(variant):
    package = model_package(f"transformer/{variant}")
    cfg = experiment_configuration(
        package,
        "transformer",
        dict(
            **HRM_OPTIONS,
            recurrent_high_block_config=pointwise(),
            encoder_recurrent_high_block_config=stack(),
            decoder_recurrent_low_block_config=stack(),
        ),
    )
    assert cfg.experiment_config.encoder_config.high_block_config == stack()
    assert cfg.experiment_config.encoder_config.low_block_config != stack()
    assert cfg.experiment_config.decoder_config.high_block_config == pointwise()
    assert cfg.experiment_config.decoder_config.low_block_config == stack()


def test_transformer_submodule_roles_reach_attention_and_feed_forward():
    package = model_package("transformer/linear")
    cfg = experiment_configuration(
        package,
        "transformer",
        dict(
            ff_recurrent_flag=True,
            ff_recurrent_composition_option=HRM,
            ff_recurrent_high_block_config=stack(),
            encoder_attn_recurrent_flag=True,
            encoder_attn_recurrent_composition_option=HRM,
            encoder_attn_recurrent_low_block_config=stack(),
        ),
    )
    encoder = cfg.experiment_config.encoder_config.layer_config.layer_model_config
    assert encoder.feed_forward_config.stack_config.high_block_config == stack()
    assert encoder.attention_config.projection_model_config.low_block_config == stack()
    model = package.build_model(cfg).eval()
    tokens = inputs_for("transformer/linear")
    logits, loss = model(tokens, tokens)
    (logits.square().mean() + loss).backward()
    assert torch.isfinite(logits).all()


def test_sequence_package_rejects_mismatched_caller_roles():
    bert = model_package("bert/linear")
    gpt = model_package("gpt/linear")
    encoder = experiment_configuration(
        bert, "bert", dict(**HRM_OPTIONS)
    ).experiment_config.encoder_config.high_block_config
    decoder = experiment_configuration(
        gpt, "gpt", dict(**HRM_OPTIONS)
    ).experiment_config.decoder_config.high_block_config
    with pytest.raises(ValueError, match="recurrent_high_block_config.*decoder"):
        experiment_configuration(
            gpt, "gpt", dict(**HRM_OPTIONS, recurrent_high_block_config=encoder)
        )
    decoder.layer_config.layer_model_config.self_attention_config.causal_attention_mask_flag = False
    with pytest.raises(ValueError, match="recurrent_low_block_config.*causal"):
        experiment_configuration(
            gpt, "gpt", dict(**HRM_OPTIONS, recurrent_low_block_config=decoder)
        )
    encoder.layer_config.layer_model_config.attention_config.batch_first_flag = False
    with pytest.raises(ValueError, match="recurrent_low_block_config.*batch_first"):
        experiment_configuration(
            bert, "bert", dict(**HRM_OPTIONS, recurrent_low_block_config=encoder)
        )


@pytest.mark.parametrize("swap", [True, False])
def test_compatible_mixer_and_attention_stacks_compose_across_packages(swap):
    from models._cluster_config import adaptive_router_template

    bert = model_package("bert/linear")
    mixer = model_package("mlp_mixer/linear")
    attention = experiment_configuration(
        bert, "bert", dict(**HRM_OPTIONS)
    ).experiment_config.encoder_config.high_block_config
    mixing = experiment_configuration(
        mixer, "mlp_mixer", dict(**HRM_OPTIONS)
    ).experiment_config.encoder_config.high_block_config
    original = deepcopy((attention, mixing))
    high, low = (attention, mixing) if swap else (mixing, attention)
    options = bert.runtime_defaults_spec.parse_overrides(
        {
            "recurrent_high_block_config": serialize_config_value(high),
            "recurrent_low_block_config": serialize_config_value(low),
        }
    )
    config = experiment_configuration(bert, "bert", dict(**HRM_OPTIONS, **options))
    assert (
        adaptive_router_template(config.experiment_config.encoder_config)
        == attention.layer_config.layer_model_config.attention_config.projection_model_config
    )
    model = bert.build_model(config).eval()
    tokens = inputs_for("bert/linear")
    other = tokens.clone()
    other[1] = 5
    output = run_model(model, "bert/linear", tokens)[0]
    changed = run_model(model, "bert/linear", other)[0]
    torch.testing.assert_close(output[0], changed[0])
    assert not torch.equal(output[1], changed[1])
    output.square().mean().backward()
    assert (attention, mixing) == original
