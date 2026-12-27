import copy
import inspect
from dataclasses import dataclass, fields, replace
from typing import get_type_hints

import pytest
import torch
import torch.nn.functional as F

from emperor import layers
from emperor.config import ConfigBase
from emperor.layers._composition.gate import GateCompositionAbstract
from emperor.linears import LinearLayerConfig

A = layers.ActivationOptions
Operation = layers.LayerGateOptions


def stack():
    return layers.LayerStackConfig(
        hidden_dim=5,
        num_layers=1,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=layers.LastLayerBiasOptions.DEFAULT,
        layer_config=layers.LayerConfig(
            activation=A.GELU,
            dropout_probability=0.0,
            layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
            layer_model_config=LinearLayerConfig(bias_flag=False),
        ),
    )


def test_legacy_fields_parameters_and_identity():
    config = layers.GateConfig(
        model_config=stack(),
        gate_dim=4,
        activation=A.SIGMOID,
        option=Operation.MULTIPLIER,
    )
    assert [f.name for f in fields(config)] == [
        "gate_dim",
        "option",
        "activation",
        "model_config",
    ]
    assert type(config).__module__ == "emperor.layers._config"
    gate = config.build()
    assert type(gate).__module__ == "emperor.layers._composition.gate.core"
    assert not hasattr(type(gate), "CONFIG")
    assert get_type_hints(type(gate).__init__)["cfg"] is layers.GateConfig
    assert list(gate.state_dict()) == ["model.layers.0.model.weight_params"]


PARALLEL_GATE_CONFIGS = (
    layers.ParallelGateConfig,
    layers.GLUGateConfig,
    layers.SwiGLUGateConfig,
    layers.GEGLUGateConfig,
    layers.ReGLUGateConfig,
    layers.BilinearGateConfig,
    layers.SinGLUGateConfig,
    layers.TanhGLUGateConfig,
    layers.MishGLUGateConfig,
    layers.ResidualMultiplicativeGateConfig,
    layers.PartialGateConfig,
    layers.AdaptiveActivationGateConfig,
)


@pytest.mark.parametrize("config_type", (layers.GateConfig, *PARALLEL_GATE_CONFIGS))
def test_each_gate_directly_implements_the_abstract_runtime(config_type):
    owner = config_type().registry_owner()
    assert owner.__bases__ == (GateCompositionAbstract,)
    for name in ("__init__", "forward"):
        assert name in vars(owner)
        assert vars(owner)[name].__qualname__ == f"{owner.__qualname__}.{name}"


@pytest.mark.parametrize("config_type", (layers.GateConfig, *PARALLEL_GATE_CONFIGS))
def test_gate_config_has_no_concrete_gate_ancestor(config_type):
    assert issubclass(config_type, layers.GateCompositionConfig)
    for base in config_type.__mro__[1:]:
        if issubclass(base, layers.GateCompositionConfig):
            assert inspect.isabstract(base), base


@pytest.mark.parametrize("config_type", PARALLEL_GATE_CONFIGS)
def test_each_gate_has_a_typed_constructor_and_uses_its_instance_config(config_type):
    template = config_type(model_config=LinearLayerConfig(bias_flag=False))
    owner = template.registry_owner()
    assert not hasattr(owner, "CONFIG")
    annotations = get_type_hints(vars(owner)["__init__"])
    assert annotations["cfg"] is config_type
    assert annotations["overrides"] == config_type | None
    assert annotations["return"] is type(None)
    first = owner(template, config_type(input_dim=3, output_dim=5))
    second = owner(template, config_type(input_dim=4, output_dim=6))
    assert type(first.cfg) is config_type
    assert first.activation is template.fixed_activation()
    assert (first.input_dim, first.output_dim) == (3, 5)
    assert (second.input_dim, second.output_dim) == (4, 6)
    assert template.input_dim is None and template.output_dim is None
    assert first(torch.randn(2, 5), source=torch.randn(2, 3)).shape == (2, 5)
    other = (
        layers.GLUGateConfig
        if config_type is layers.SwiGLUGateConfig
        else layers.SwiGLUGateConfig
    )
    with pytest.raises(TypeError, match=owner.__name__):
        owner(other(model_config=template.model_config, input_dim=3, output_dim=5))
    with pytest.raises(TypeError, match=config_type.__name__):
        owner(template, other(input_dim=3, output_dim=5))


@pytest.mark.parametrize(
    "name,activation",
    [
        ("GLU", torch.sigmoid),
        ("SwiGLU", F.silu),
        ("GEGLU", F.gelu),
        ("ReGLU", F.relu),
        ("Bilinear", torch.nn.Identity()),
        ("SinGLU", torch.sin),
        ("TanhGLU", torch.tanh),
        ("MishGLU", F.mish),
    ],
)
def test_named_reference_gradients(name, activation):
    config = getattr(layers, name + "GateConfig")(
        input_dim=3, output_dim=5, model_config=stack()
    )
    gate = config.build().double()
    (weight,) = gate.parameters()
    x = torch.randn(4, 2, 3, dtype=torch.double).transpose(0, 1).requires_grad_()
    up = torch.randn(3, 5, dtype=x.dtype, requires_grad=True)
    down = torch.randn(5, 2, dtype=x.dtype, requires_grad=True)
    actual = gate(x @ up, source=x) @ down
    expected = ((x @ up) * activation(x @ weight)) @ down
    torch.testing.assert_close(actual, expected)
    for result, reference in zip(
        *(
            torch.autograd.grad(y.sum(), (x, weight, up, down))
            for y in [actual, expected]
        ),
        strict=True,
    ):
        torch.testing.assert_close(result, reference)


@pytest.mark.parametrize(
    "key,values",
    [
        ("option", [Operation.ADDITION, Operation.MULTIPLIER, None]),
        ("activation", [A.DISABLED, A.SILU, A.GELU, None]),
    ],
)
def test_owned_constructor_and_mutation(key, values):
    for value in values:
        with pytest.raises((ValueError, TypeError), match=key):
            layers.SwiGLUGateConfig(**{key: value})
        with pytest.raises((ValueError, TypeError), match=key):
            setattr(layers.SwiGLUGateConfig(), key, value)


def test_fixed_layer_omission_copy_and_override():
    gate = layers.SwiGLUGateConfig(model_config=stack())
    cfg = layers.LayerConfig(
        gate_config=gate,
        input_dim=3,
        output_dim=5,
        layer_model_config=LinearLayerConfig(bias_flag=False),
        layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
    )
    for valid in (cfg, copy.deepcopy(cfg), replace(cfg, input_dim=2)):
        valid.build()
    for activation in (None, A.DISABLED, A.SILU, A.GELU):
        for invalid in (replace(cfg, activation=activation), copy.deepcopy(cfg)):
            if invalid is not cfg:
                invalid.activation = activation
            with pytest.raises(ValueError, match="activation"):
                invalid.build()
        with pytest.raises(ValueError, match="activation"):
            cfg.build(layers.LayerConfig(activation=activation))
        with pytest.raises(ValueError, match="activation"):
            cfg.update(layers.LayerConfig(activation=activation))
        with pytest.raises(ValueError, match="activation"):
            layers.LayerConfig(activation=activation).update(cfg)


def test_recursive_controller_is_rejected_without_descending():
    gate = layers.SwiGLUGateConfig(model_config=stack())
    gate.model_config.layer_config.gate_config = gate
    with pytest.raises(ValueError, match="nested gates"):
        gate.build_for(3, 5)


def test_gate_updates_cannot_switch_families_or_smuggle_a_null_override():
    legacy = layers.GateConfig(
        gate_dim=4, model_config=stack(), option=Operation.MULTIPLIER
    )
    named = layers.SwiGLUGateConfig(model_config=stack())
    with pytest.raises(TypeError, match="GateConfig"):
        legacy.build(named)
    with pytest.raises(TypeError, match="SwiGLUGateConfig"):
        named.update(layers.ParallelGateConfig(activation=None))
    with pytest.raises(TypeError, match="SwiGLUGateConfig"):
        named.build(layers.GEGLUGateConfig(input_dim=4, output_dim=4))


@pytest.mark.parametrize(
    "config",
    [
        layers.ParallelGateConfig(activation=A.SILU, option=Operation.ADDITION),
        layers.ParallelGateConfig(activation=A.TANH, option=Operation.MULTIPLIER),
        layers.ResidualMultiplicativeGateConfig(),
        layers.PartialGateConfig(),
        layers.PartialGateConfig(channels=4),
        layers.PartialGateConfig(fraction=0.25, activation=A.SILU),
        layers.AdaptiveActivationGateConfig(),
        layers.AdaptiveActivationGateConfig(
            per_feature_flag=True, first_activation=A.DISABLED, second_activation=A.TANH
        ),
    ],
)
def test_generalized_projections_match_reference_and_gradients(config):
    model = stack()
    model.layer_config.layer_model_config.bias_flag = True
    gate = replace(config, model_config=model).build_for(3, 5).double()
    weight, bias = gate.parameters()
    x = torch.tensor(
        [[-2.0, 0, 1.0], [0, 0, 0], [0.01, -0.05, 9.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    up = torch.randn(3, 5, dtype=x.dtype, requires_grad=True)
    h = x @ up
    actual = gate(h, source=x)
    logits = x @ weight + bias
    if isinstance(config, layers.AdaptiveActivationGateConfig):
        p = torch.sigmoid(logits)
        assert weight.shape[1] == (5 if config.per_feature_flag else 1)
        if config.per_feature_flag:
            expected = (1 - p) * h + p * torch.tanh(h)
        else:
            expected = (1 - p) * F.gelu(h) + p * F.relu(h).square()
    elif isinstance(
        config, (layers.ResidualMultiplicativeGateConfig, layers.PartialGateConfig)
    ):
        k = 5
        if isinstance(config, layers.PartialGateConfig):
            k = config.channels or (1 if config.fraction else 2)
        assert weight.shape[1] == k
        g = F.silu(logits) if config.activation else logits
        expected = torch.cat((h[..., :k] * (1 + g), h[..., k:]), -1)
    elif config.option == Operation.ADDITION:
        expected = h + F.silu(logits)
    else:
        expected = h * torch.tanh(logits)
    torch.testing.assert_close(actual, expected)
    params = (x, up, weight, bias)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params, retain_graph=True),
        torch.autograd.grad(expected.sum(), params),
    )


@pytest.mark.parametrize(
    "config_type", [layers.ResidualMultiplicativeGateConfig, layers.PartialGateConfig]
)
def test_identity_initialization_does_not_zero_hidden_projections(config_type):
    projection = stack()
    projection.num_layers = 2
    gate = config_type(model_config=projection, zero_init_flag=True).build_for(3, 5)
    x = torch.randn(4, 3)
    y = torch.randn(4, 5)
    output = gate(y, source=x)
    torch.testing.assert_close(output, y)
    assert gate.model[0].model.weight_params.count_nonzero()
    output.sum().backward()
    assert gate.model[1].model.weight_params.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "config",
    [
        layers.PartialGateConfig(channels=0),
        layers.PartialGateConfig(channels=True),
        layers.PartialGateConfig(channels=6),
        layers.PartialGateConfig(fraction=float("nan")),
        layers.PartialGateConfig(fraction=0.2, channels=3),
        layers.ResidualMultiplicativeGateConfig(
            zero_init_flag=True, activation=A.SIGMOID
        ),
        layers.AdaptiveActivationGateConfig(first_activation=A.SQUARED_RELU),
        layers.AdaptiveActivationGateConfig(per_feature_flag=1),
        layers.SwiGLUGateConfig(input_dim=5),
    ],
)
def test_invalid_projection_consumes_no_rng(config):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError)):
        replace(config, model_config=stack()).build_for(3, 5)
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_validate_projection_broadcasting():
    gate = layers.SwiGLUGateConfig(model_config=stack()).build_for(3, 5)
    with pytest.raises(ValueError, match="matching rows"):
        gate(torch.randn(2, 5), source=torch.randn(1, 3))
    with pytest.raises(ValueError, match="matching rows"):
        gate(torch.randn(2, 1), source=torch.randn(2, 3))


@dataclass
class CustomProjectionConfig(ConfigBase):
    width: int
    slope: float = 0.1
    input_dim: int | None = None
    output_dim: int | None = None

    def build(self):
        return torch.nn.Sequential(
            torch.nn.Linear(self.input_dim, self.width),
            torch.nn.LeakyReLU(self.slope),
            torch.nn.Linear(self.width, self.output_dim),
            torch.nn.Tanh(),
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_custom_gate_model_retains_required_fields_activations_and_rank(legacy):
    template = CustomProjectionConfig(width=7, slope=0.3)
    if legacy:
        cfg = layers.GateConfig(
            option=Operation.MULTIPLIER, activation=A.SILU, model_config=template
        )
    else:
        cfg = layers.SwiGLUGateConfig(model_config=template)
    gate = cfg.build_for(3, 5)
    assert template.input_dim is None and template.output_dim is None
    assert gate.model[0].in_features == (5 if legacy else 3)
    assert gate.model[0].out_features == 7
    assert gate.model[1].negative_slope == 0.3
    value = torch.randn(4, 2, 5, requires_grad=True)
    source = value if legacy else torch.randn(4, 2, 3, requires_grad=True)
    seen = []
    hook = gate.model.register_forward_hook(
        lambda module, inputs, output: seen.append(inputs[0].shape)
    )
    result = gate(value) if legacy else gate(value, source=source)
    hook.remove()
    assert seen == [source.shape]
    torch.testing.assert_close(result, value * F.silu(gate.model(source)))
    result.sum().backward()
    assert source.grad is not None
    assert all(p.grad is not None for p in gate.parameters())
    cfg.build_for(3, 5).load_state_dict(gate.state_dict(), strict=True)


def test_multilayer_gate_preserves_both_hidden_and_terminal_activations():
    model = replace(
        stack(), num_layers=2, hidden_dim=7, apply_output_postprocessing_flag=True
    )
    model.layer_config.activation = A.TANH
    gate = layers.SwiGLUGateConfig(model_config=model).build_for(3, 5)
    a, b = gate.parameters()
    x = torch.randn(2, 4, 3)
    value = torch.randn(2, 4, 5)
    expected = torch.tanh(torch.tanh(x @ a) @ b)
    torch.testing.assert_close(gate(value, source=x), value * F.silu(expected))
    assert model.apply_output_postprocessing_flag is True
    assert model.input_dim is None
    assert model.layer_config.activation == A.TANH


@pytest.mark.parametrize(
    "model", [LinearLayerConfig(bias_flag=False), stack().layer_config]
)
def test_direct_tensor_or_layer_gate(model):
    gate = layers.SwiGLUGateConfig(model_config=model).build_for(3, 5)
    x = torch.randn(3, 4, 3)
    value = torch.randn(3, 4, 5)
    (weight,) = gate.parameters()
    projection = x @ weight
    if isinstance(model, layers.LayerConfig):
        projection = F.gelu(projection)
    torch.testing.assert_close(gate(value, source=x), value * F.silu(projection))


@dataclass
class IdentityConfig(ConfigBase):
    def build(self):
        return torch.nn.Identity()


def test_dimensionless_tensor_model_is_checked_at_runtime():
    cfg = layers.SwiGLUGateConfig(model_config=IdentityConfig())
    x = torch.randn(2, 3)
    torch.testing.assert_close(cfg.build_for(3, 3)(x, source=x), x * F.silu(x))
    with pytest.raises(ValueError, match="exactly 5 features"):
        cfg.build_for(3, 5)(torch.ones(2, 5), source=x)


def test_direct_model_loss_and_conflicting_dimensions_are_rejected():
    cfg = layers.SwiGLUGateConfig(
        model_config=LinearLayerConfig(bias_flag=False, input_dim=7)
    )
    with pytest.raises(ValueError, match="model_config.input_dim"):
        cfg.build_for(3, 5)
    gate = layers.SwiGLUGateConfig(model_config=IdentityConfig()).build_for(3, 3)
    gate.model.get_auxiliary_loss = lambda: torch.ones(())
    with pytest.raises(ValueError, match="loss-free"):
        gate(torch.ones(2, 3), source=torch.randn(2, 3))


@pytest.mark.parametrize(
    "config_type", [layers.ResidualMultiplicativeGateConfig, layers.PartialGateConfig]
)
def test_zero_initialization_supports_direct_linear_and_refuses_unknown_terminals(
    config_type,
):
    cfg = config_type(
        model_config=LinearLayerConfig(bias_flag=True), zero_init_flag=True
    )
    value = torch.randn(2, 5)
    torch.testing.assert_close(
        cfg.build_for(3, 5)(value, source=torch.randn(2, 3)), value
    )
    for model in (
        CustomProjectionConfig(7),
        replace(stack(), apply_output_postprocessing_flag=True),
    ):
        with pytest.raises(ValueError, match="zero_init_flag"):
            replace(cfg, model_config=model).build_for(3, 5)


def test_reference_swiglu_ffn_weights_gradients_and_mixed_precision():
    from emperor.transformer import FeedForwardConfig, SwiGLUFeedForwardConfig

    control = SwiGLUFeedForwardConfig(input_dim=3, hidden_dim=5, output_dim=3).build()
    value = layers.LayerConfig(
        gate_config=layers.SwiGLUGateConfig(model_config=stack()),
        layer_model_config=LinearLayerConfig(bias_flag=False),
        layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
    )
    generic = FeedForwardConfig(
        input_dim=3, output_dim=3, stack_config=replace(stack(), layer_config=value)
    ).build()
    expand, contract = generic.model
    operands = (
        expand.pipeline.postprocessing.gate.model[0].model,
        expand.model,
        contract.model,
    )
    reference = (control.gate, control.up, control.down)
    for target, original in zip(operands, reference, strict=True):
        target.load_state_dict(original.state_dict(), strict=True)
    x = torch.randn(2, 4, 3, requires_grad=True)

    def gradients(ffn, projections):
        out, loss = ffn(x)
        assert loss.item() == 0
        return out, torch.autograd.grad(
            out.sum(), (x, *(layer.weight_params for layer in projections))
        )

    torch.testing.assert_close(
        gradients(generic, operands), gradients(control, reference)
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual, layer_loss = generic(x)
        expected, reference_loss = control(x)
        torch.testing.assert_close(actual, expected)
        assert layer_loss.dtype == x.dtype and reference_loss.dtype == expected.dtype
        assert layer_loss.item() == reference_loss.item() == 0


@pytest.mark.parametrize("direct", [True, False])
def test_pointwise_adaptive_projection_supports_sequences(direct):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
        OuterProductDynamicWeightConfig,
    )

    projection = stack()
    projection.layer_config.layer_model_config = AdaptiveLinearLayerConfig(
        bias_flag=False,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=OuterProductDynamicWeightConfig(
                share_generator_flag=False, generator_depth=2, model_config=stack()
            )
        ),
    )
    template = projection.layer_config.layer_model_config if direct else projection
    gate = layers.SwiGLUGateConfig(model_config=template).build_for(3, 5)
    x = torch.randn(2, 4, 3, requires_grad=True)
    result = gate(torch.ones(2, 4, 5), source=x)
    torch.testing.assert_close(
        result, F.silu(gate.model.forward_hidden(x.reshape(-1, 3))).view(2, 4, 5)
    )
    result.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in gate.parameters())


@pytest.mark.parametrize(
    "config,metric",
    [
        (layers.SwiGLUGateConfig(), "negative_fraction"),
        (layers.PartialGateConfig(), "modulated_fraction"),
        (layers.PartialGateConfig(), "multiplier_sign_reversal"),
        (layers.ResidualMultiplicativeGateConfig(), "multiplier_sign_reversal"),
        (layers.AdaptiveActivationGateConfig(), "second_activation_probability"),
        (layers.TanhGLUGateConfig(), "effective_saturation_fraction"),
    ],
)
def test_parallel_gate_monitor_and_graph(config, metric):
    from model_runtime.inspection._graph_semantics import ModuleSemanticAdapter
    from model_runtime.inspection.capture_limits import InspectionCaptureLimits
    from support.monitor import CaptureLightningModule, TrainerStub

    kwargs = {} if config.owns_value_activation() else {"activation": A.GELU}
    layer = layers.LayerConfig(
        gate_config=replace(config, model_config=stack()),
        layer_model_config=LinearLayerConfig(bias_flag=False),
        input_dim=3,
        output_dim=5,
        layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
        **kwargs,
    ).build()
    module = CaptureLightningModule(layer=layer)
    cb = layers.LayerControllerMonitorCallback(log_every_n_steps=1)
    trainer = TrainerStub()
    cb.on_fit_start(trainer, module)
    observed = []
    layer.pipeline.postprocessing.gate.model.register_forward_hook(
        lambda *_: observed.append(1)
    )
    layer(layers.LayerState(torch.randn(2, 3)))
    assert len(observed) == 1
    assert "layer/gate/" + metric in module.logged_tags
    assert "layer/gate/output_to_value_norm" in module.logged_tags
    if isinstance(config, layers.SwiGLUGateConfig):
        assert "layer/gate/effective_saturation_fraction" not in module.logged_tags
    cb.on_fit_end(trainer, module)
    details = ModuleSemanticAdapter(layer, limits=InspectionCaptureLimits()).details()
    assert details["gateComposition"] == type(config).__name__.removesuffix("Config")
    assert details["gateSource"] == "model input"


def test_recurrent_graph_shows_adaptive_candidates_and_actual_operation():
    from model_runtime.inspection.model_graph import inspect_model_graph
    from support.monitor import CaptureLightningModule, TrainerStub

    recurrent = layers.RecurrentLayerConfig(
        input_dim=4,
        output_dim=4,
        recurrent_layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
        recurrent_normalization=layers.NormalizationOptions.LAYER_NORM,
        block_config=replace(stack(), input_dim=4, output_dim=4),
        gate_config=layers.AdaptiveActivationGateConfig(model_config=stack()),
        max_steps=2,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
    ).build()
    details = inspect_model_graph(recurrent).nodes[0].details
    assert details["gate_option"] == "ACTIVATION_BLEND"
    assert details["recurrent"]["gate_option"] == "ACTIVATION_BLEND"
    assert details["gate_candidates"] == ("GELU", "SQUARED_RELU")
    assert details["gate_projection"] == "4 → 1"
    module = CaptureLightningModule(recurrent=recurrent)
    trainer = TrainerStub()
    monitor = layers.RecurrentLayerMonitorCallback(log_every_n_steps=1)
    monitor.on_fit_start(trainer, module)
    observed = []
    recurrent.pipeline.postprocessing.gate.register_forward_hook(
        lambda *_: observed.append(1)
    )
    recurrent(layers.LayerState(hidden=torch.randn(2, 4)))
    assert len(observed) == 2
    prefix = "recurrent/recurrent/gate/"
    assert prefix + "second_activation_probability" in module.logged_tags
    assert prefix + "open_fraction" not in module.logged_tags
    monitor.on_fit_end(trainer, module)


@pytest.mark.parametrize("shared", [False, True])
def test_template_replacement_preserves_omission_including_shared_gate(shared):
    gate = layers.SwiGLUGateConfig(model_config=stack())
    for fallback in (None, A.GELU):
        template = layers.LayerConfig(
            gate_config=None if shared else gate,
            layer_model_config=LinearLayerConfig(bias_flag=False),
            layer_norm_position=layers.LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
        )
        if fallback:
            template.activation = fallback
            template.use_gate_defaults()
        config = replace(
            stack(),
            input_dim=3,
            output_dim=5,
            layer_config=template,
            shared_gate_config=gate if shared else None,
        )
        updated = replace(config.layer_config, dropout_probability=0.1)
        replace(config, layer_config=updated).build()
        with pytest.raises(ValueError, match="activation"):
            replace(config, layer_config=replace(updated, activation=None)).build()
