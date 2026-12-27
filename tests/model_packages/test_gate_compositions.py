from __future__ import annotations

import pickle
from dataclasses import fields, is_dataclass

import pytest
import torch

from emperor.attention import SelfAttentionConfig
from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.layers import (
    ActivationOptions,
    GateConfig,
    GEGLUGateConfig,
    LayerConfig,
    RecurrentLayerConfig,
    SwiGLUGateConfig,
)
from models.catalog import discover_model_packages, model_package
from models.transformer.linear.runtime_defaults import runtime_from_flat


def _destinations(config, path=()):
    if isinstance(config, type) or not is_dataclass(config):
        return
    if isinstance(config, (LayerConfig, RecurrentLayerConfig)) and isinstance(
        config.gate_config, SwiGLUGateConfig
    ):
        yield path, isinstance(config, RecurrentLayerConfig), config.gate_config
    for field in fields(config):
        yield from _destinations(getattr(config, field.name), (*path, field.name))


def _assert_target(package, scope, destinations):
    recurrent = scope.endswith("recurrent_")
    role = scope.removesuffix("recurrent_")
    assert destinations, (package, scope)
    for path, is_recurrent, gate in destinations:
        assert gate.model_config.apply_output_postprocessing_flag is False
        assert recurrent == is_recurrent, (package, scope, path)
        if role.startswith(("encoder_", "decoder_")):
            assert role.split("_")[0] + "_config" in path
        if role.endswith("attn_"):
            assert "projection_model_config" in path
            if role.startswith("decoder_"):
                assert role.split("_")[1] + "_attention_config" in path
        elif role.endswith("ff_") or role == "channel_mixer_":
            assert "feed_forward_config" in path
        elif role == "token_mixer_":
            assert "mixing_model_config" in path
        elif role == "expert_":
            assert "expert_model_config" in path
        elif role == "router_":
            assert "router_config" in path
        else:
            assert role == ""
            assert "layer_model_config" not in path or (
                not recurrent
                and package
                in (
                    "bert/expert_linear_adaptive",
                    "gpt/expert_linear_adaptive",
                    "vit/expert_linear_adaptive",
                )
                and "feed_forward_config" in path
            )
    if package.startswith("transformer/") and role in ("attn_", "ff_", ""):
        assert len(destinations) == (3 if role == "attn_" else 2)


def test_all_gate_switches_bind_to_the_expected_components():
    checked = 0
    configurable = 0
    for package in discover_model_packages():
        defaults = dict(package.runtime_defaults_spec.default_items())
        scopes = {
            k.removesuffix("STACK_GATE_FLAG")
            for k in defaults
            if k.endswith("STACK_GATE_FLAG")
        }
        assert {k for k in defaults if k.endswith("GATE_COMPOSITION_OPTION")} == {
            prefix + "GATE_COMPOSITION_OPTION" for prefix in scopes
        }
        for prefix in sorted(scopes):
            assert defaults[prefix + "GATE_COMPOSITION_OPTION"] is None
            scope = prefix.lower()
            overrides = {
                scope + "stack_gate_flag": True,
                scope + "gate_composition_option": SwiGLUGateConfig,
            }
            if scope.endswith("recurrent_"):
                overrides[scope + "flag"] = True
            if (
                package.catalog_key.startswith("transformer/expert_")
                and "attn_" in scope
            ):
                overrides["expert_attention_use_kv_expert_models_flag"] = False
            config = package.build_configuration(config_overrides=overrides)
            _assert_target(package.catalog_key, scope, list(_destinations(config)))
            checked += 1
            if prefix + "GATE_STACK_INDEPENDENT_FLAG" in defaults:
                config = package.build_configuration(
                    config_overrides=overrides
                    | {
                        scope + "gate_stack_independent_flag": True,
                        scope + "gate_stack_activation": ActivationOptions.TANH,
                        scope + "gate_stack_apply_output_postprocessing_flag": True,
                    }
                )
                configured = list(_destinations(config))
                assert configured
                for _, _, gate in configured:
                    stack = gate.model_config
                    assert stack.apply_output_postprocessing_flag is True, (
                        package.catalog_key,
                        scope,
                    )
                    assert stack.layer_config.activation is ActivationOptions.TANH, (
                        package.catalog_key,
                        scope,
                    )
                configurable += 1
    assert checked == 204
    assert configurable == 196


@pytest.mark.parametrize("terminal", [False, True, None, "omitted"])
def test_gate_stack_activation_and_fixed_composition_are_independent(terminal):
    values = dict(
        stack_gate_flag=True,
        gate_composition_option=SwiGLUGateConfig,
        gate_stack_independent_flag=True,
        gate_stack_activation=ActivationOptions.TANH,
        gate_stack_num_layers=2,
    )
    if terminal != "omitted":
        values["gate_stack_apply_output_postprocessing_flag"] = terminal
    cfg = model_package("linears/linear").build_configuration(config_overrides=values)
    _, _, gate_config = next(_destinations(cfg))
    gate = gate_config.build_for(4, 4).eval()
    first, last = gate.model
    assert first.pipeline.postprocessing.activation_function is ActivationOptions.TANH
    expected = (
        ActivationOptions.TANH if terminal is True else ActivationOptions.DISABLED
    )
    assert last.pipeline.postprocessing.activation_function is expected
    assert gate.activation is ActivationOptions.SILU
    source = torch.arange(8, dtype=torch.float).view(2, 4)
    current = source + 1
    projected = gate.model.forward_hidden(source)
    torch.testing.assert_close(
        gate(current, source=source), current * torch.nn.functional.silu(projected)
    )


def test_translation_rebinding_preserves_requested_controller_output():
    base = runtime_from_flat(
        dict(ff_stack_gate_flag=True, ff_gate_stack_independent_flag=True)
    )
    chosen = runtime_from_flat(
        dict(ff_gate_composition_option=SwiGLUGateConfig), base=base
    )
    assert (
        chosen.encoder_feed_forward_options.layer_controller_options.gate_stack_options.apply_output_postprocessing_flag
        is False
    )
    enabled = runtime_from_flat(
        dict(ff_gate_stack_apply_output_postprocessing_flag=True), base=chosen
    )
    assert (
        enabled.encoder_feed_forward_options.layer_controller_options.gate_stack_options.apply_output_postprocessing_flag
        is True
    )
    with pytest.raises(ValueError, match="independent"):
        runtime_from_flat(
            dict(encoder_ff_gate_stack_independent_flag=False), base=enabled
        )


def test_every_gate_package_constructs_the_requested_module():
    implementation = SwiGLUGateConfig().registry_owner()
    for package in discover_model_packages():
        if "STACK_GATE_FLAG" not in package.runtime_defaults_spec.supported_keys:
            continue
        config = package.build_configuration(
            config_overrides={
                "stack_gate_flag": True,
                "gate_composition_option": SwiGLUGateConfig,
            }
        )
        with torch.device("meta"):
            model = package.build_model(config)
        assert any(isinstance(m, implementation) for m in model.modules()), (
            package.catalog_key
        )


def test_selector_omission_preserves_legacy_gate_and_recurrent_independence():
    package = model_package("linears/linear")
    overrides = dict(
        stack_gate_flag=True,
        recurrent_flag=True,
        recurrent_stack_gate_flag=True,
        recurrent_gate_composition_option=SwiGLUGateConfig,
    )
    config = package.build_configuration(config_overrides=overrides)
    recurrent = config.experiment_config.model_config
    assert type(recurrent.gate_config) is SwiGLUGateConfig
    assert type(recurrent.block_config.layer_config.gate_config) is GateConfig


def test_translation_broadcast_respects_disabled_paths_and_existing_choices():
    base = runtime_from_flat(
        {"ff_stack_gate_flag": True, "encoder_ff_stack_gate_flag": False}
    )
    chosen = runtime_from_flat(
        {"ff_gate_composition_option": SwiGLUGateConfig}, base=base
    )
    assert (
        not chosen.encoder_feed_forward_options.layer_controller_options.stack_gate_flag
    )
    assert (
        chosen.decoder_feed_forward_options.layer_controller_options.gate_composition_option
        is SwiGLUGateConfig
    )
    for conflict in (
        {"decoder_ff_gate_composition_option": GEGLUGateConfig},
        {"decoder_ff_stack_activation": ActivationOptions.DISABLED},
        {"ff_gate_activation": None},
    ):
        with pytest.raises(ValueError, match="conflicts"):
            runtime_from_flat(conflict, base=chosen)


@pytest.mark.parametrize("value", [None, ActivationOptions.SIGMOID])
def test_translation_inherits_explicit_gate_defaults_before_selecting_composition(
    value,
):
    base = runtime_from_flat({"ff_stack_gate_flag": True, "ff_gate_activation": value})
    with pytest.raises(ValueError, match="ff_gate_activation"):
        runtime_from_flat(
            {"encoder_ff_gate_composition_option": SwiGLUGateConfig}, base=base
        )


@pytest.mark.parametrize("name", ["bert", "gpt", "vit"])
def test_explicit_mixture_gate_cannot_be_replaced_by_feed_forward(name):
    with pytest.raises(ValueError, match="stack_gate_flag"):
        model_package(f"{name}/expert_linear_adaptive").build_configuration(
            config_overrides=dict(
                stack_gate_flag=True,
                gate_composition_option=SwiGLUGateConfig,
                ff_stack_gate_flag=True,
                ff_gate_composition_option=GEGLUGateConfig,
            )
        )


@pytest.mark.parametrize("recurrent", [False, True])
def test_unavailable_expert_controllers_reject_explicit_choices(recurrent):
    for package, prefix, options, message in (
        (
            "vit/expert_linear_adaptive",
            "attn_",
            dict(expert_attention_use_kv_expert_models_flag=True),
            "expert_attention_use_kv",
        ),
        (
            "transformer/expert_linear",
            "decoder_self_attn_",
            {},
            "expert_attention_use_kv",
        ),
        (
            "experts/linear_adaptive",
            "router_",
            dict(expert_option=SoftMixtureOfExpertsConfig),
            "sampler",
        ),
        (
            "vit/expert_linear_adaptive",
            "router_",
            dict(
                expert_option=SoftMixtureOfExpertsConfig,
                attention_option=SelfAttentionConfig,
            ),
            "sampler",
        ),
    ):
        if recurrent:
            prefix += "recurrent_"
            options[prefix + "flag"] = True
        options[prefix + "stack_gate_flag"] = True
        options[prefix + "gate_composition_option"] = SwiGLUGateConfig
        with pytest.raises(ValueError, match=message):
            model_package(package).bind_runtime_defaults(options)


def test_adaptive_vit_two_soft_routes_keep_expansion_gate_and_gradients():
    package = model_package("vit/expert_linear_adaptive")
    config = package.build_configuration(
        config_overrides=dict(
            batch_size=2,
            hidden_dim=32,
            attention_option=SelfAttentionConfig,
            expert_option=SoftMixtureOfExpertsConfig,
            num_experts=4,
            soft_moe_slots_per_expert=4,
            expert_stack_num_layers=1,
            ff_num_layers=1,
            ff_stack_hidden_dim=32,
            ff_stack_apply_output_postprocessing_flag=False,
            ff_stack_gate_flag=True,
            ff_gate_composition_option=SwiGLUGateConfig,
            weight_option_flag=True,
            weight_option=MatrixWeightsMixtureConfig,
            weight_mixture_num_experts=3,
        )
    )
    layer = config.experiment_config.encoder_config.layer_config
    feed_forward = layer.layer_model_config.feed_forward_config
    mixture = feed_forward.stack_config.stack_config.layer_config.layer_model_config
    assert isinstance(mixture, SoftMixtureOfExpertsConfig)
    assert (mixture.num_experts, mixture.slots_per_expert) == (4, 4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        module = feed_forward.registry_owner()(feed_forward).eval()
        restored = pickle.loads(pickle.dumps(feed_forward))
        replica = restored.registry_owner()(restored).eval()
        replica.load_state_dict(module.state_dict(), strict=True)
        expand, contract = module.model.expert_stack.layers
        assert type(expand.model) is type(contract.model) is mixture.registry_owner()
        gate = expand.pipeline.postprocessing.gate
        assert type(gate) is SwiGLUGateConfig().registry_owner()
        assert contract.pipeline.postprocessing.gate is None
        inputs = torch.randn(2, 5, 32, requires_grad=True)
        output, _ = module(inputs)
        assert output.shape == inputs.shape
        torch.testing.assert_close(output, replica(inputs)[0])
        output.square().mean().backward()
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
        assert any(
            p.grad is not None
            and torch.isfinite(p.grad).all()
            and p.grad.abs().sum() > 0
            for p in gate.parameters()
        )
