"""Rectangular processing shared by compression and Mixer attention."""

from copy import deepcopy
from dataclasses import fields

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    ExponentialDecayConfig,
    GeneratorDynamicBiasConfig,
    MeanGroupingConfig,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions as Scope,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterInputOrderOptions as Order,
)
from emperor.compression import CompressionConfig, CompressionOptions
from emperor.config import ConfigBase
from emperor.experts import DenseMixtureOfExpertsConfig, RoutingInitializationMode
from emperor.layers import ActivationOptions, AdditiveResidualConfig, LayerState
from emperor.nn import ForwardSchedule, TokenAxisModel
from support.adaptive_generation import weight_mixture_config
from support.attention import make_mixture_of_experts_model_config
from support.layers import linear_stack_config, recurrent_config
from tests.unit.test_expert_soft_moe import model_config as soft_moe_model_config


def test_rectangular_axis_model_preserves_stack_settings_and_caller_config():
    stack = linear_stack_config(11)
    stack.num_layers = 2
    stack.layer_config.activation = ActivationOptions.GELU
    prepared = TokenAxisModel(input_dim=7, output_dim=3).prepare(stack)
    model = prepared.build()
    assert model[0].input_dim == 7
    assert model[0].output_dim == 11
    assert model[0].cfg.activation == ActivationOptions.GELU
    assert model[1].output_dim == 3
    assert stack.input_dim == stack.output_dim == 11
    outputs = model.forward_sequence(torch.randn(2, 5, 7))
    assert outputs.hidden.shape == (2, 5, 3)


def mixer_config(**settings):
    return CompressionConfig(
        **dict(
            option=CompressionOptions.TOKEN_MIXER,
            input_dim=5,
            sequence_length=7,
            max_slots=3,
        )
        | settings
    )


def test_different_directions_match_manual_channel_projection_and_backpropagate():
    stack = linear_stack_config(11)
    stack.num_layers = 2
    stack.layer_config.activation = ActivationOptions.GELU
    compressor = mixer_config(compression_model_config=stack).build().double()
    values = torch.randn(2, 5, 7, dtype=torch.double, requires_grad=True)
    inputs = values.transpose(1, 2)
    assert not inputs.is_contiguous()
    block = linear_stack_config(5).build().double()
    actual = compressor(block, LayerState(inputs))

    first, second = compressor.compression_model
    expand = compressor.decompression_model
    hidden = torch.nn.functional.gelu(values @ first.model.weight_params)
    slots = (hidden @ second.model.weight_params).transpose(1, 2)
    processed = slots @ block[0].model.weight_params
    expected = processed.transpose(1, 2) @ expand.weight_params + expand.bias_params
    torch.testing.assert_close(actual.hidden, expected.transpose(1, 2))
    actual.hidden.square().sum().backward()
    for parameter in (values, *compressor.parameters(), *block.parameters()):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def adaptive_projection():
    config = linear_stack_config(11, bias_flag=True)
    config.num_layers = 2
    config.layer_config.activation = ActivationOptions.GELU
    config.layer_config.layer_model_config = AdaptiveLinearLayerConfig(
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=weight_mixture_config(
                input_dim=None,
                output_dim=None,
                decay_config=ExponentialDecayConfig(
                    decay_rate=0.1, decay_warmup_batches=1
                ),
            ),
            bias_config=GeneratorDynamicBiasConfig(model_config=linear_stack_config(9)),
        ),
    )
    return config


@pytest.mark.parametrize("share", [False, True])
def test_adaptive_forward_uses_one_schedule_advance_per_image_at_warmup_boundary(share):
    torch.manual_seed(29)
    stack = adaptive_projection()
    compressor = (
        mixer_config(
            compression_model_config=stack,
            decompression_model_config=stack,
            share_parameters_flag=share,
        )
        .build()
        .double()
    )
    serial = deepcopy(compressor)
    values = torch.randn(4, 7, 5, dtype=torch.double, requires_grad=True)
    block = torch.nn.Identity()
    weights, biases = [], []
    adaptive = compressor.compression_model[0].model.adaptive_behaviour
    with (
        adaptive.weight_model.register_forward_pre_hook(
            lambda module, args: weights.append(args[1])
        ),
        adaptive.bias_model.register_forward_pre_hook(
            lambda module, args: biases.append(args[1])
        ),
    ):
        output = compressor(block, LayerState(values))
    expected_contexts = (
        values.mean(-1) if share else values.transpose(1, 2).reshape(-1, 7)
    )
    assert len(weights) == len(biases) == 1
    torch.testing.assert_close(weights[0], expected_contexts)
    torch.testing.assert_close(biases[0], expected_contexts)
    assert (
        stack.layer_config.layer_model_config.adaptive_augmentation_config.grouping_config
        is None
    )
    expected = torch.cat(
        [serial(block, LayerState(image)).hidden for image in values.split(1)]
    )
    torch.testing.assert_close(output.hidden, expected)
    torch.testing.assert_close(compressor.state_dict(), serial.state_dict())
    direction = torch.randn_like(values)
    actual_gradients = torch.autograd.grad(
        output.hidden, (values, *compressor.parameters()), direction, allow_unused=True
    )
    expected_gradients = torch.autograd.grad(
        expected, (values, *serial.parameters()), direction, allow_unused=True
    )
    torch.testing.assert_close(actual_gradients, expected_gradients)
    counters = [
        b.item()
        for name, b in compressor.named_buffers()
        if name.endswith("decay_step")
    ]
    assert counters == [3] * 4


def _expert_model(kind):
    if kind == "soft":
        return soft_moe_model_config(dimension=7, layers=1)
    cfg = make_mixture_of_experts_model_config(
        7, 3, top_k=2, num_experts=3, num_layers=1
    )
    layer = cfg.stack_config.layer_config
    leaf = layer.layer_model_config
    leaf.weighted_parameters_flag = True
    leaf.sampler_config.switch_loss_weight = 0.0 if kind == "dense" else 0.1
    if kind == "dense":
        leaf.sampler_config.top_k = leaf.num_experts
        layer.layer_model_config = DenseMixtureOfExpertsConfig(
            **{
                f.name: getattr(leaf, f.name)
                for f in fields(DenseMixtureOfExpertsConfig)
            }
        )
    if kind == "adaptive":
        leaf.expert_model_config = adaptive_projection()
    return cfg


@pytest.mark.parametrize("kind", ["soft", "dense", "sparse", "adaptive"])
def test_expert_maps_keep_images_separate_and_accumulate_losses(kind):
    torch.manual_seed(29)

    expert = _expert_model(kind)
    compressor = (
        mixer_config(compression_model_config=expert, decompression_model_config=expert)
        .build()
        .eval()
    )
    values = torch.randn(3, 7, 5, requires_grad=True)
    block = torch.nn.Identity()
    with ForwardSchedule.freeze():
        packed = compressor(block, LayerState(values, loss=values.new_tensor(1.25)))
        single = [compressor(block, LayerState(image)) for image in values.split(1)]
        altered = values.detach().clone()
        altered[1:] += 10
        reordered = compressor(block, LayerState(altered.flip(0)))
    torch.testing.assert_close(packed.hidden, torch.cat([s.hidden for s in single]))
    torch.testing.assert_close(packed.loss, 1.25 + sum(s.loss for s in single))
    torch.testing.assert_close(packed.hidden[0], reordered.hidden[-1])
    (grad,) = torch.autograd.grad(packed.hidden[0].sum(), values)
    assert grad[0].count_nonzero() > 0
    assert grad[1:].count_nonzero() == 0


def test_recurrent_projection_requires_a_stable_axis_and_owns_its_parameters():
    config = recurrent_config()
    config.block_config = linear_stack_config(7)
    with pytest.raises(ValueError, match="input_dim and output_dim"):
        mixer_config(compression_model_config=config).build()

    model = mixer_config(
        max_slots=7, compression_model_config=config, decompression_model_config=config
    ).build()
    assert model.compression_model is not model.decompression_model
    model(torch.nn.Identity(), LayerState(torch.ones(2, 7, 5))).hidden.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    "issue", ["external", "capacity", "unreduced", "residual", "recursive"]
)
def test_incompatible_axis_templates_fail_at_construction(issue):
    expert = _expert_model("sparse")
    layer = expert.stack_config.layer_config
    mixture = layer.layer_model_config
    if issue == "external":
        mixture.routing_initialization_mode = RoutingInitializationMode.DISABLED
    elif issue == "capacity":
        mixture.capacity_factor = 1.0
    elif issue == "unreduced":
        mixture.compute_expert_mixture_flag = False
    elif issue == "residual":
        layer.residual_config = AdditiveResidualConfig()
    else:
        layer.compression_config = mixer_config()
    with pytest.raises(ValueError, match="TOKEN_MIXER|capacity_factor"):
        mixer_config(compression_model_config=expert).build()


@pytest.mark.parametrize("share", [False, True])
def test_raw_adaptive_maps_isolate_images_and_commit_once_per_recurrent_run(share):
    torch.manual_seed(29)
    linear = adaptive_projection().layer_config.layer_model_config
    model = (
        mixer_config(
            compression_model_config=linear,
            decompression_model_config=linear,
            share_parameters_flag=share,
        )
        .build()
        .double()
    )
    values = torch.randn(4, 7, 5, dtype=torch.double, requires_grad=True)
    block = torch.nn.Identity()
    with ForwardSchedule.freeze():
        outputs = model(block, LayerState(values)).hidden
        individual = torch.cat(
            [model(block, LayerState(image)).hidden for image in values.split(1)]
        )
        torch.testing.assert_close(outputs, individual)
        order = torch.tensor([2, 1, 3, 0])
        permuted = model(block, LayerState(values[order])).hidden
        torch.testing.assert_close(permuted, outputs[order])
        other = values.detach().clone()
        other[1:] *= -5
        torch.testing.assert_close(
            outputs[0], model(block, LayerState(other)).hidden[0]
        )
        (gradient,) = torch.autograd.grad(outputs[0].sum(), values)
        assert gradient[0].count_nonzero() and not gradient[1:].count_nonzero()
    warmup = [b for name, b in model.named_buffers() if name.endswith("warmup_step")]
    assert len(warmup) == 2 and not any(warmup)
    with ForwardSchedule.once_per_recurrent_run():
        for _ in range(6):
            model(block, LayerState(values))
    assert all(value == 1 for value in warmup)
    decay = [b for name, b in model.named_buffers() if name.endswith("decay_step")]
    assert not any(decay)
    with pytest.raises(RuntimeError, match="abort"):
        with ForwardSchedule.once_per_recurrent_run():
            model(block, LayerState(values))
            raise RuntimeError("abort")
    assert not any(decay)


@pytest.mark.parametrize(
    "invalid", ["none", "wrong_length", "row_groups", "conflict", "expert"]
)
def test_sharing_does_not_ignore_group_or_model_conflicts(invalid):
    model = adaptive_projection()
    augmentation = model.layer_config.layer_model_config.adaptive_augmentation_config
    if invalid == "none":
        model = None
    elif invalid == "expert":
        model = _expert_model("soft")
    elif invalid == "row_groups":
        augmentation.grouping_config = MeanGroupingConfig(
            scope=Scope.ROWS, group_count=1
        )
    else:
        augmentation.grouping_config = MeanGroupingConfig(
            scope=Scope.SEQUENCE,
            input_order=Order.BATCH_FIRST,
            sequence_length=7 if invalid == "wrong_length" else 5,
            group_count=1,
        )
    with pytest.raises(
        ValueError, match="share_parameters|sequence_length|ROWS|sharing"
    ):
        mixer_config(
            compression_model_config=model,
            share_parameters_flag=invalid not in {"wrong_length", "row_groups"},
        ).build()


def test_mixer_rejects_non_sequence_and_expert_layer_templates():
    with pytest.raises(TypeError, match="TOKEN_MIXER"):
        mixer_config(compression_model_config=ConfigBase()).build()
    layers = _expert_model("soft").stack_config
    for template in (layers.layer_config, layers):
        with pytest.raises(ValueError, match="MixtureOfExpertsModelConfig"):
            mixer_config(decompression_model_config=template).build()


def test_nested_slot_binding_does_not_change_the_channel_count():
    stack = adaptive_projection()
    augmentation = stack.layer_config.layer_model_config.adaptive_augmentation_config
    augmentation.grouping_config = MeanGroupingConfig(
        scope=Scope.SEQUENCE,
        input_order=Order.BATCH_FIRST,
        group_count=1,
        sequence_length=5,
    ).for_recurrent_slots()
    mixer = mixer_config(compression_model_config=stack).build()
    values = torch.randn(2, 7, 5)
    with ForwardSchedule.freeze():
        actual = mixer(torch.nn.Identity(), LayerState(values))
        expected = torch.cat(
            [mixer(torch.nn.Identity(), LayerState(v)).hidden for v in values.split(1)]
        )
    torch.testing.assert_close(actual.hidden, expected)
