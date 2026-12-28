"""Compression around a layer model and around a complete ordered stack."""

from copy import deepcopy

import pytest
import torch

from emperor.compression import (
    Compression,
    CompressionAxisOptions,
    CompressionConfig,
    CompressionOptions,
    LocalProjectionConfig,
)
from emperor.experts import RoutingInitializationMode
from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    Layer,
    LayerConfig,
    LayerNormPositionOptions,
    LayerState,
)
from emperor.parametric import ParametricLayerHandlerConfig, ParametricLayerState
from emperor.transformer import TransformerEncoderLayerState
from support.layers import base_layer_config, linear_stack_config, recurrent_config
from tests.unit.test_compression_token_mixer import adaptive_projection
from tests.unit.test_expert_behavioral_contracts import _routing_model_config
from tests.unit.test_expert_soft_moe import adaptive_scoring_config
from tests.unit.test_expert_soft_moe import model_config as soft_model_config
from tests.unit.test_mirrored_layer_stack import (
    make_halting_config,
    make_mirrored_config,
)
from tests.unit.test_parametric import ParametricPresetMixin
from tests.unit.test_transformer import encoder_stack


@pytest.mark.parametrize("spatial_override", [False, True])
def test_custom_layer_validation_keeps_independent_compression_and_layout_hooks(
    spatial_override,
):
    calls = []

    class CustomChecks:
        validate = Layer.VALIDATOR.validate
        validate_layer_model = Layer.VALIDATOR.validate_layer_model

        @staticmethod
        def validate_compression(layer, compression):
            calls.append(compression.max_slots)

    class SpatialChecks(CustomChecks):
        @staticmethod
        def is_spatial_model(model):
            return True

    class CustomLayer(Layer):
        VALIDATOR = SpatialChecks if spatial_override else CustomChecks

    class CustomLayerConfig(LayerConfig):
        def _registry_owner(self):
            return CustomLayer

    config = linear_stack_config(4)
    config.layer_config = CustomLayerConfig(
        input_dim=4,
        output_dim=4,
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        layer_model_config=config.layer_config.layer_model_config,
    )
    config.compression_config = CompressionConfig(max_slots=2)
    if spatial_override:
        before = torch.random.get_rng_state()
        with pytest.raises(ValueError, match="feature-last"):
            config.build()
        torch.testing.assert_close(before, torch.random.get_rng_state())
        assert not calls
    else:
        stack = config.build()
        assert calls == [2]
        assert stack(LayerState(torch.randn(2, 7, 4))).hidden.shape == (2, 7, 4)


def test_feature_layer_restores_width_before_the_residual():
    config = base_layer_config(7)
    config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=3
    )
    config.residual_config = AdditiveResidualConfig()
    layer = config.build()
    assert layer.model.weight_params.shape == (3, 3)
    assert layer.input_dim == layer.output_dim == 7
    assert config.layer_model_config.input_dim == 7

    with torch.no_grad():
        layer.model.weight_params.zero_()
    inputs = torch.randn(4, 7, requires_grad=True)
    state = LayerState(inputs, loss=torch.tensor(2.5))
    result = layer(state)
    assert result is state
    torch.testing.assert_close(result.hidden, inputs)
    assert result.loss.item() == 2.5
    result.hidden.sum().backward()
    torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))


@pytest.mark.parametrize(
    "method", [method for method in CompressionOptions if method.supports_features]
)
@pytest.mark.parametrize(
    "stack_enabled,layer_enabled", [(True, False), (False, True), (True, True)]
)
def test_feature_compression_uses_one_round_trip_per_owner(
    method, stack_enabled, layer_enabled
):
    config = linear_stack_config(11)
    config.num_layers = 3
    if stack_enabled:
        config.compression_config = CompressionConfig(
            axis=CompressionAxisOptions.FEATURE, option=method, max_slots=7
        )
    if layer_enabled:
        config.layer_config.compression_config = CompressionConfig(
            axis=CompressionAxisOptions.FEATURE, option=method, max_slots=3
        )

    stack = config.build().double()
    assert config.input_dim == config.hidden_dim == config.output_dim == 11
    model_width = 3 if layer_enabled else 7
    calls = []

    def observe(compressor, args, restored):
        assert restored.hidden.shape == args[1].hidden.shape
        calls.append(compressor)

    owners = [layer.compressor for layer in stack] if layer_enabled else []
    if stack_enabled:
        owners.append(stack.compressor)
    assert len(
        {id(parameter) for owner in owners for parameter in owner.parameters()}
    ) == sum(len(list(owner.parameters())) for owner in owners)
    for owner in owners:
        owner.register_forward_hook(observe)
    for layer in stack:
        assert layer.model.weight_params.shape == (model_width, model_width)
    inputs = torch.randn(4, 22, dtype=torch.float64)[:, ::2].requires_grad_()
    output = stack.forward_hidden(inputs)
    assert output.shape == inputs.shape
    assert calls == owners
    output.square().sum().backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in stack.parameters())


@pytest.mark.parametrize("outer", [None, *CompressionAxisOptions])
@pytest.mark.parametrize("inner", CompressionAxisOptions)
@pytest.mark.parametrize(
    "method", [method for method in CompressionOptions if method.supports_features]
)
def test_nested_sequence_and_feature_placements_preserve_image_boundaries(
    outer, inner, method
):
    config = linear_stack_config(11)
    config.num_layers = 2
    tokens, features = 13, 11
    if outer is not None:
        config.compression_config = CompressionConfig(
            axis=outer,
            max_slots=7,
            option=method,
            sequence_length=13
            if method is CompressionOptions.TOKEN_MIXER
            and outer is CompressionAxisOptions.SEQUENCE
            else None,
        )
        if outer is CompressionAxisOptions.SEQUENCE:
            tokens = 7
        else:
            features = 7
    config.layer_config.compression_config = CompressionConfig(
        axis=inner,
        max_slots=3,
        option=method,
        sequence_length=tokens
        if method is CompressionOptions.TOKEN_MIXER
        and inner is CompressionAxisOptions.SEQUENCE
        else None,
    )
    stack = config.build().double().eval()
    seen = []

    def observe(module, args):
        seen.append(args[0].shape)

    hook = stack[0].model.register_forward_pre_hook(observe)
    values = (
        torch.randn(3, 11, 13, dtype=torch.float64).transpose(1, 2).requires_grad_()
    )
    together = stack.forward_hidden(values)
    hook.remove()
    assert together.shape == values.shape
    expected_shape = (
        (3, 3, features) if inner is CompressionAxisOptions.SEQUENCE else (3, tokens, 3)
    )
    assert seen == [expected_shape]
    packed = stack.forward_sequence(values)
    torch.testing.assert_close(packed.hidden, together)
    individual = torch.cat([stack.forward_hidden(image[None]) for image in values])
    torch.testing.assert_close(together, individual)
    changed = values.detach().clone()
    changed[1] += 10.0
    torch.testing.assert_close(stack.forward_hidden(changed)[0], together[0])
    together[0].sum().backward()
    assert torch.count_nonzero(values.grad[1:]) == 0


@pytest.mark.parametrize("placement", ["layer", "stack"])
def test_sequence_compression_never_treats_the_batch_as_a_sequence(placement):
    config = linear_stack_config(7)
    owner = config.layer_config if placement == "layer" else config
    owner.compression_config = CompressionConfig(max_slots=2)
    with pytest.raises(ValueError, match="separate batch and token axes"):
        config.build().forward_hidden(torch.randn(5, 7))


@pytest.mark.parametrize("placement", ["layer", "stack", "in_stack", "in_recurrent"])
@pytest.mark.parametrize(
    "method", [CompressionOptions.TOKEN_MIXER, CompressionOptions.LOCAL_PROJECTION]
)
def test_feature_compression_preserves_image_schedule_in_forward_sequence(
    placement, method
):
    stack = linear_stack_config(5)
    owner = stack if placement == "stack" else stack.layer_config
    owner.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE,
        option=method,
        max_slots=3,
        compression_model_config=adaptive_projection()
        if method is CompressionOptions.TOKEN_MIXER
        else None,
        method_config=LocalProjectionConfig(
            compression_model_config=adaptive_projection()
        )
        if method is CompressionOptions.LOCAL_PROJECTION
        else None,
    )
    config = owner if placement == "layer" else stack
    if placement == "in_recurrent":
        config = recurrent_config()
        config.input_dim = config.output_dim = 5
        config.block_config = stack
    model = config.build().double()
    reference = deepcopy(model)
    inputs = torch.randn(2, 5, 7, dtype=torch.double).transpose(1, 2)
    seen = []

    def observe(module, args):
        seen.append(args[1].hidden.shape)

    compressor = next(m for m in model.modules() if isinstance(m, Compression))
    with compressor.register_forward_pre_hook(observe):
        actual = model.forward_sequence(inputs)
    assert seen == [inputs.shape]
    expected = reference.forward_hidden(inputs)
    counters = [
        buffer.item()
        for key, buffer in model.named_buffers()
        if key.endswith("decay_step")
    ]
    # One image consumes warmup. The recurrent owner commits once per run.
    assert counters == ([0, 0] if placement == "in_recurrent" else [1, 1])
    torch.testing.assert_close(actual.hidden, expected)
    torch.testing.assert_close(model.state_dict(), reference.state_dict())


@pytest.mark.parametrize(
    "method", [method for method in CompressionOptions if method.supports_features]
)
def test_nested_feature_compression_routes_soft_experts_at_the_actual_width(method):
    config = soft_model_config(dimension=7)
    config.stack_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=5, option=method
    )
    config.stack_config.layer_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=3, option=method
    )
    model = config.build().eval()
    hidden = torch.randn(4, 6, 7, requires_grad=True)
    result = model.forward_sequence(hidden)
    assert result.hidden.shape == hidden.shape
    result.hidden.sum().backward()
    assert torch.isfinite(hidden.grad).all()


@pytest.mark.parametrize("placement", ["layer", "stack"])
@pytest.mark.parametrize(
    "routing",
    [
        RoutingInitializationMode.DISABLED,
        RoutingInitializationMode.SHARED,
    ],
)
def test_compressed_expert_stack_rejects_external_routes_before_allocation(
    placement, routing
):
    config = _routing_model_config(routing)
    owner = (
        config.stack_config
        if placement == "stack"
        else config.stack_config.layer_config
    )
    owner.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=1
    )
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="routing.*LAYER"):
        config.build()
    assert torch.equal(torch.get_rng_state(), rng)


def test_parametric_feature_compression_passes_updated_skip_mask_to_the_next_layer():
    config = linear_stack_config(7)
    config.num_layers = 2
    config.layer_config = ParametricLayerHandlerConfig(
        activation=ActivationOptions.DISABLED,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        layer_model_config=ParametricPresetMixin().parametric_config(
            input_dim=7, output_dim=7, sampler_threshold=0.99
        ),
        compression_config=CompressionConfig(
            axis=CompressionAxisOptions.FEATURE, max_slots=3
        ),
    )
    config.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        axis=CompressionAxisOptions.FEATURE,
        max_slots=5,
    )
    model = config.build()
    received = []

    def observe(module, args):
        received.append(args[0].skip_mask)

    state = ParametricLayerState(hidden=torch.zeros(4, 7), skip_mask=torch.ones(4, 1))
    with model[1].register_forward_pre_hook(observe):
        result = model(state)
    assert result is state
    assert result.hidden.shape == (4, 7)
    torch.testing.assert_close(received[0], torch.zeros(4, 1))
    torch.testing.assert_close(result.skip_mask, torch.zeros(4, 1))


@pytest.mark.parametrize("axis", CompressionAxisOptions)
def test_adaptive_layer_runs_on_a_feature_last_sequence_without_compressing_its_generator(
    axis,
):
    config = adaptive_scoring_config()
    config.input_dim = config.output_dim = config.hidden_dim = 9
    config.layer_config.compression_config = CompressionConfig(axis=axis, max_slots=3)
    model = config.build()
    inputs = torch.randn(4, 7, 9, requires_grad=True)
    output = model.forward_hidden(inputs)
    assert output.shape == inputs.shape
    output.sum().backward()
    assert torch.isfinite(inputs.grad).all()
    assert [
        module for module in model.modules() if isinstance(module, Compression)
    ] == [model[0].compressor]


def test_encoder_attention_sees_only_inner_slots_and_masked_inputs_are_rejected():
    config = encoder_stack(embedding_dim=8, num_layers=2)
    config.compression_config = CompressionConfig(max_slots=5)
    config.layer_config.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER, max_slots=3, sequence_length=5
    )
    model = config.build()
    inputs = torch.randn(3, 7, 8)
    seen = []

    def observe(module, args, kwargs):
        seen.append(kwargs["q"].shape)

    with model[0].model.self_attention_model.register_forward_pre_hook(
        observe, with_kwargs=True
    ):
        state = model(TransformerEncoderLayerState(hidden=inputs))
        with pytest.raises(ValueError, match="key_padding_mask"):
            model(
                TransformerEncoderLayerState(
                    hidden=inputs, key_padding_mask=torch.zeros(3, 7, dtype=torch.bool)
                )
            )
    assert seen == [(3, 3, 8)]
    assert state.hidden.shape == inputs.shape


def test_mirrored_processing_retains_a_distinct_hidden_width():
    config = make_mirrored_config(7, 11, 7, 2)
    config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=4
    )
    model = config.build()
    assert [layer.model.weight_params.shape for layer in model] == [
        (4, 11),
        (11, 11),
        (11, 11),
        (11, 4),
    ]
    assert model.forward_hidden(torch.randn(5, 7)).shape == (5, 7)


def test_shared_halting_runs_between_stack_and_layer_compression_boundaries():
    config = linear_stack_config(9)
    config.num_layers = 3
    config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=6
    )
    config.layer_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=2
    )
    config.shared_halting_config = make_halting_config(9)
    model = config.build()
    controller = model[0].pipeline.halting.model
    assert all(layer.pipeline.halting.model is controller for layer in model)
    assert controller.input_dim == 6
    output = model(LayerState(torch.randn(3, 9)))
    assert output.hidden.shape == (3, 9)
    assert output.halting_state is None
    assert torch.isfinite(output.loss)


@pytest.mark.parametrize("placement", ["layer", "stack"])
def test_compression_rejects_rectangular_boundaries(placement):
    config = linear_stack_config(7, output_dim=9)
    owner = config.layer_config if placement == "layer" else config
    owner.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=4
    )
    with pytest.raises(ValueError, match="equal input_dim and output_dim"):
        config.build()


def test_nested_width_is_validated_before_allocating_the_outer_compressor():
    config = linear_stack_config(9)
    config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=5
    )
    config.layer_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE, max_slots=6
    )
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="max_slots cannot exceed input_dim"):
        config.build()
    assert torch.equal(torch.get_rng_state(), rng)


def test_incompatible_nested_token_mixer_lengths_fail_before_allocation():
    config = linear_stack_config(9)
    config.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        max_slots=5,
        sequence_length=10,
    )
    config.layer_config.compression_config = CompressionConfig(
        option=CompressionOptions.TOKEN_MIXER,
        max_slots=3,
        sequence_length=4,
    )
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="sequence_length"):
        config.build()
    assert torch.equal(torch.get_rng_state(), rng)


def test_flat_expert_stack_counts_images_for_feature_compression():
    config = _routing_model_config(RoutingInitializationMode.LAYER)
    config.stack_config.compression_config = CompressionConfig(
        axis=CompressionAxisOptions.FEATURE,
        option=CompressionOptions.TOKEN_MIXER,
        max_slots=1,
        compression_model_config=adaptive_projection(),
    )
    model = config.build().double()
    values = torch.randn(2, 7, 2, dtype=torch.double, requires_grad=True)
    state = model.forward_sequence(values)
    assert state.hidden.shape == values.shape
    counters = [
        buffer.item()
        for key, buffer in model.named_buffers()
        if key.endswith("decay_step")
    ]
    assert counters == [1, 1]
    (gradient,) = torch.autograd.grad(state.hidden[0].sum(), values)
    assert gradient[1].count_nonzero() == 0
