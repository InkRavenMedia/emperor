from __future__ import annotations

import json
import subprocess
import sys
import unittest
from operator import attrgetter

import pytest
import torch

from emperor.config import ConfigBase, ModelConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStack,
    LayerStackConfig,
    LayerState,
)
from emperor.linears import LinearLayerConfig
from emperor.patch import (
    Conv2dLayerConfig,
    ConvPatchEmbeddingConfig,
    LinearPatchEmbeddingConfig,
    PatchBase,
    PatchConfig,
    PatchEmbeddingConv,
    PatchEmbeddingLinear,
)
from models.vit.linear.experiment_config import ExperimentConfig


def linear_stack_config(
    *,
    input_dim: int = 101,
    hidden_dim: int = 7,
    output_dim: int = 103,
    bias_flag: bool = True,
) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=LayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(bias_flag=bias_flag),
        ),
    )


def conv_stack_config(
    *,
    input_dim: int = 107,
    hidden_dim: int = 11,
    output_dim: int = 109,
    num_layers: int = 1,
    kernel_size: int = 2,
    stride: int = 1,
    padding: int = 0,
    bias_flag: bool = True,
) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        num_layers=num_layers,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=LayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=Conv2dLayerConfig(
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias_flag=bias_flag,
            ),
        ),
    )


def linear_config(**overrides: object) -> LinearPatchEmbeddingConfig:
    values: dict[str, object] = {
        "embedding_dim": 2,
        "num_input_channels": 1,
        "patch_size": 2,
        "dropout_probability": 0.0,
        "stride": 2,
        "padding": 0,
        "embedding_stack_config": linear_stack_config(),
    }
    values.update(overrides)
    return LinearPatchEmbeddingConfig(**values)


def conv_config(**overrides: object) -> ConvPatchEmbeddingConfig:
    values: dict[str, object] = {
        "embedding_dim": 2,
        "num_input_channels": 1,
        "patch_size": 2,
        "dropout_probability": 0.0,
        "conv_stack_config": conv_stack_config(),
    }
    values.update(overrides)
    return ConvPatchEmbeddingConfig(**values)


@pytest.mark.parametrize("make_config", [linear_config, conv_config])
def test_patch_hooks_receive_and_transform_tensors_during_loss_collection(make_config):
    patch = make_config().build().eval()
    images = torch.ones(2, 1, 4, 4)
    expected = patch(images) + 1
    with patch.register_forward_hook(lambda _module, _args, tensor: tensor + 1):
        state = LayerState.run_tensor_module(patch, images)
    torch.testing.assert_close(state.hidden, expected)


@pytest.mark.parametrize("value", [0.0, 2.5])
def test_convolutional_projection_loss_is_captured_once_and_cleared(
    value: float,
) -> None:
    patch = conv_config().build().eval()
    assert isinstance(patch, PatchEmbeddingConv)
    images = torch.ones(2, 1, 4, 4)
    penalty = torch.tensor(value, requires_grad=True)

    def attach_penalty(
        _module: object, _inputs: object, state: LayerState
    ) -> LayerState:
        state.loss = penalty
        return state

    def reject_output(_module: object, _inputs: object, _tokens: object) -> None:
        raise RuntimeError("Rejected patch output")

    with patch.patch_model.register_forward_hook(attach_penalty):
        captured = LayerState.run_tensor_module(patch, images)
        assert captured.loss is not None
        torch.testing.assert_close(captured.loss, penalty)
        assert torch.autograd.grad(captured.loss, penalty) == (1.0,)
        with patch.register_forward_hook(reject_output):
            with pytest.raises(RuntimeError, match="Rejected patch output"):
                LayerState.run_tensor_module(patch, images)

    clean = LayerState.run_tensor_module(patch, images)
    torch.testing.assert_close(clean.hidden, captured.hidden)
    assert clean.loss is None


def test_patch_override_delegating_to_super_retains_inner_and_own_gradients():
    class WrappedPatch(PatchEmbeddingLinear):
        def forward(self, images):
            return super().forward(images) + 1

        def get_auxiliary_loss(self):
            return self.penalty

    patch = WrappedPatch(linear_config()).eval()
    patch.penalty = torch.nn.Parameter(torch.tensor(0.0))
    inner_penalty = torch.tensor(0.0, requires_grad=True)

    def attach_inner_loss(
        _module: object, _inputs: object, state: LayerState
    ) -> LayerState:
        state.loss = inner_penalty
        return state

    images = torch.ones(2, 1, 4, 4)
    with patch.embedding_model.register_forward_hook(attach_inner_loss):
        state = LayerState.run_tensor_module(patch, images)
    torch.testing.assert_close(state.hidden, patch(images))
    assert state.loss is not None
    assert torch.autograd.grad(state.loss, (inner_penalty, patch.penalty)) == (1.0, 1.0)


class PatchConfigurationBehaviorTests(unittest.TestCase):
    def test_base_config_defaults_metadata_and_build_error_are_exact(self) -> None:
        config = PatchConfig()

        self.assertEqual(
            (
                config.embedding_dim,
                config.num_input_channels,
                config.patch_size,
                config.dropout_probability,
                config.class_token_flag,
            ),
            (None, None, None, None, None),
        )
        self.assertEqual(config.get_custom_parameters(), {})
        with self.assertRaises(NotImplementedError) as error:
            config.build()
        self.assertEqual(
            str(error.exception),
            "PatchConfig must implement `_registry_owner` or override `build`",
        )

    def test_concrete_configs_preserve_explicit_zero_and_dispatch_real_owners(
        self,
    ) -> None:
        linear = linear_config(padding=0, dropout_probability=0.0)
        convolutional = conv_config(dropout_probability=0.0)

        self.assertEqual(
            (
                linear.embedding_dim,
                linear.num_input_channels,
                linear.patch_size,
                linear.dropout_probability,
                linear.stride,
                linear.padding,
            ),
            (2, 1, 2, 0.0, 2, 0),
        )
        self.assertEqual(
            (
                convolutional.embedding_dim,
                convolutional.num_input_channels,
                convolutional.patch_size,
                convolutional.dropout_probability,
            ),
            (2, 1, 2, 0.0),
        )
        self.assertEqual(linear.get_custom_parameters(), {})
        self.assertEqual(convolutional.get_custom_parameters(), {})
        self.assertIs(linear.registry_owner(), PatchEmbeddingLinear)
        self.assertIs(convolutional.registry_owner(), PatchEmbeddingConv)
        self.assertIsInstance(linear.build(), PatchEmbeddingLinear)
        self.assertIsInstance(convolutional.build(), PatchEmbeddingConv)

    def test_concrete_config_and_partial_override_precedence(self) -> None:
        base = linear_config(
            embedding_dim=3,
            stride=2,
            padding=0,
            dropout_probability=0.0,
            embedding_stack_config=linear_stack_config(output_dim=97),
        )
        override = LinearPatchEmbeddingConfig(
            embedding_dim=4,
            stride=1,
            padding=1,
            dropout_probability=0.25,
        )

        model = base.build(override)
        assert isinstance(model, PatchEmbeddingLinear)
        assert isinstance(model.embedding_model, LayerStack)

        self.assertEqual(
            (
                model.embedding_dim,
                model.num_input_channels,
                model.patch_size,
                model.stride,
                model.padding,
                model.dropout_probability,
                model.patch_dim,
                model.embedding_model[0].model.input_dim,
                model.embedding_model[0].model.output_dim,
            ),
            (4, 1, 2, 1, 1, 0.25, 4, 4, 4),
        )
        self.assertEqual(
            (
                base.embedding_dim,
                base.stride,
                base.padding,
                base.dropout_probability,
                base.embedding_stack_config.output_dim,
            ),
            (3, 2, 0, 0.0, 97),
        )
        self.assertEqual(
            (
                override.embedding_dim,
                override.num_input_channels,
                override.patch_size,
                override.stride,
                override.padding,
                override.dropout_probability,
            ),
            (4, None, None, 1, 1, 0.25),
        )

    def test_variant_and_override_types_are_checked_before_merging_or_drawing(self):
        linear = linear_config()
        convolution = conv_config()
        for owner, config, other in (
            (PatchEmbeddingLinear, linear, convolution),
            (PatchEmbeddingConv, convolution, linear),
        ):
            expected = type(config).__name__
            for invalid in (
                ExperimentConfig(patch_config=config),
                other,
                PatchConfig(),
            ):
                with self.subTest(owner=owner, cfg=invalid):
                    before = torch.random.get_rng_state()
                    self.assertRaisesRegex(
                        TypeError,
                        f"^cfg for {owner.__name__} must be a {expected}, "
                        f"got {type(invalid).__name__}.$",
                        owner,
                        invalid,
                    )
                    self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            for override in (other, LayerStackConfig(), {"class_token_flag": False}):
                with self.subTest(owner=owner, overrides=override):
                    before = torch.random.get_rng_state()
                    self.assertRaisesRegex(
                        TypeError,
                        f"^overrides for {owner.__name__} must be a {expected}, "
                        f"got {type(override).__name__}.$",
                        config.build,
                        override,
                    )
                    self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


@pytest.mark.parametrize("projection", [linear_config(), conv_config(), ModelConfig()])
def test_non_row_projection_rejected_before_parameter_initialization(
    projection: ConfigBase,
) -> None:
    stack = linear_stack_config()
    assert stack.layer_config is not None
    stack.layer_config.layer_model_config = projection
    before = torch.random.get_rng_state()
    with pytest.raises(
        TypeError,
        match=(
            r"embedding_stack_config\.layer_config\.layer_model_config "
            rf"must accept 2D patch rows, got {type(projection).__name__}$"
        ),
    ):
        linear_config(embedding_stack_config=stack).build()
    assert torch.equal(before, torch.random.get_rng_state())


class PatchBaseBehaviorTests(unittest.TestCase):
    def test_base_rejects_mixed_projection_overrides(self):
        linear, conv = linear_config(), conv_config()
        for config, overrides in ((linear, conv), (conv, linear)):
            with self.subTest(config=type(config).__name__):
                before = torch.random.get_rng_state()
                with self.assertRaisesRegex(
                    TypeError, f"overrides.*{type(config).__name__}"
                ):
                    PatchBase(config, overrides)
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_unimplemented_projection_raises_on_public_forward(self):
        base = PatchBase(
            PatchConfig(
                embedding_dim=3,
                num_input_channels=1,
                patch_size=2,
                dropout_probability=0.0,
            )
        )
        with self.assertRaises(NotImplementedError):
            base(X=torch.ones(2, 1, 4, 4))

    def test_default_class_token_initialization_matches_torch_rng_exactly(
        self,
    ) -> None:
        config = PatchConfig(
            embedding_dim=3,
            num_input_channels=1,
            patch_size=2,
            dropout_probability=0.0,
        )
        with torch.random.fork_rng():
            torch.manual_seed(314159)
            model = PatchBase(config)
            torch.manual_seed(314159)
            expected = torch.randn(1, 1, 3)

        torch.testing.assert_close(model.class_token, expected, rtol=0, atol=0)
        self.assertTrue(model.class_token.requires_grad)
        self.assertTrue(model.class_token.is_leaf)
        self.assertEqual(model.dropout.p, 0.0)

    def test_custom_class_tokens_preserve_shape_values_and_batch_gradients(
        self,
    ) -> None:
        model = PatchBase(
            PatchConfig(
                embedding_dim=3,
                num_input_channels=1,
                patch_size=2,
                dropout_probability=0.0,
            )
        )
        with torch.random.fork_rng():
            torch.manual_seed(2718)
            custom = model._create_class_token((1, 2, 3))
            torch.manual_seed(2718)
            expected_custom = torch.randn(1, 2, 3)
        model.class_token = custom
        patches = torch.tensor(
            [
                [[10.0, 11.0, 12.0]],
                [[20.0, 21.0, 22.0]],
            ]
        )

        output = model._concatenate_class_token(patches)

        expected = torch.cat(
            [expected_custom.expand(2, -1, -1), patches],
            dim=1,
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(output.shape, (2, 3, 3))
        output.sum().backward()
        torch.testing.assert_close(
            custom.grad,
            torch.full_like(custom, 2.0),
            rtol=0,
            atol=0,
        )


class LinearPatchEmbeddingBehaviorTests(unittest.TestCase):
    def test_padded_overlapping_rectangular_patches_are_exact_and_isolated(
        self,
    ) -> None:
        stack_config = linear_stack_config(
            input_dim=91,
            output_dim=93,
        )
        model = PatchEmbeddingLinear(
            linear_config(
                embedding_dim=1,
                patch_size=2,
                stride=1,
                padding=1,
                embedding_stack_config=stack_config,
            )
        )
        model.eval()
        with torch.no_grad():
            model.class_token.fill_(-2.0)
            model.embedding_model[0].model.weight_params.fill_(1.0)
            model.embedding_model[0].model.bias_params.fill_(0.5)
        sample = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
        inputs = torch.stack([sample, sample * 10.0])

        output = model(inputs)

        patch_sums = [1.0, 3.0, 5.0, 3.0, 5.0, 12.0, 16.0, 9.0, 4.0, 9.0, 11.0, 6.0]
        expected = torch.tensor(
            [
                [-2.0, *(value + 0.5 for value in patch_sums)],
                [-2.0, *(value * 10.0 + 0.5 for value in patch_sums)],
            ]
        ).unsqueeze(-1)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(output.shape, (2, 13, 1))
        self.assertEqual(model.patch_model.kernel_size, 2)
        self.assertEqual(model.patch_model.stride, 1)
        self.assertEqual(model.patch_model.padding, 1)
        self.assertEqual(model.embedding_model[0].model.input_dim, 4)
        self.assertEqual(model.embedding_model[0].model.output_dim, 1)
        self.assertEqual(
            (stack_config.input_dim, stack_config.output_dim),
            (91, 93),
        )

    def test_multichannel_unfold_order_and_projection_are_hand_calculated(
        self,
    ) -> None:
        model = PatchEmbeddingLinear(
            linear_config(
                embedding_dim=2,
                num_input_channels=2,
                patch_size=2,
                stride=2,
                padding=0,
            )
        )
        model.eval()
        with torch.no_grad():
            model.class_token.copy_(torch.tensor([[[9.0, -9.0]]]))
            model.embedding_model[0].model.weight_params.copy_(
                torch.tensor(
                    [
                        [1.0, 1.0],
                        [2.0, -1.0],
                        [3.0, 1.0],
                        [4.0, -1.0],
                        [10.0, 2.0],
                        [20.0, -2.0],
                        [30.0, 2.0],
                        [40.0, -2.0],
                    ]
                )
            )
            model.embedding_model[0].model.bias_params.copy_(torch.tensor([0.5, 1.0]))
        inputs = torch.tensor(
            [
                [
                    [[1.0, 2.0], [3.0, 4.0]],
                    [[5.0, 6.0], [7.0, 8.0]],
                ]
            ]
        )

        output = model(inputs)

        expected = torch.tensor([[[9.0, -9.0], [730.5, -5.0]]])
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.device.type, "cpu")
        self.assertTrue(torch.isfinite(output).all())

    def test_too_small_input_is_rejected_before_unfold(self) -> None:
        model = PatchEmbeddingLinear(
            linear_config(
                patch_size=4,
                stride=1,
                padding=0,
                embedding_stack_config=linear_stack_config(),
            )
        )

        with self.assertRaisesRegex(ValueError, "at least 4 pixels, received 2x3"):
            model(torch.ones(1, 1, 2, 3))


class ConvPatchEmbeddingBehaviorTests(unittest.TestCase):
    def test_single_and_multi_layer_stacks_use_effective_patch_geometry(
        self,
    ) -> None:
        cases = (
            (
                conv_config(
                    patch_size=2,
                    conv_stack_config=conv_stack_config(
                        kernel_size=2,
                        stride=1,
                    ),
                ),
                torch.ones(1, 1, 4, 5),
                (1, 13, 2),
            ),
            (
                conv_config(
                    patch_size=4,
                    conv_stack_config=conv_stack_config(
                        num_layers=2,
                        kernel_size=2,
                        stride=2,
                    ),
                ),
                torch.ones(1, 1, 8, 12),
                (1, 7, 2),
            ),
        )

        for config, inputs, expected_shape in cases:
            with self.subTest(
                patch_size=config.patch_size,
                num_layers=config.conv_stack_config.num_layers,
            ):
                model = PatchEmbeddingConv(config)
                output = model(inputs)

                self.assertEqual(output.shape, expected_shape)
                self.assertEqual(
                    len(model.patch_model),
                    config.conv_stack_config.num_layers,
                )
                self.assertTrue(
                    all(layer.model.kernel_size == 2 for layer in model.patch_model)
                )

    def test_rectangular_multichannel_convolution_is_exact_and_isolated(
        self,
    ) -> None:
        stack_config = conv_stack_config(
            input_dim=95,
            output_dim=97,
            kernel_size=2,
            stride=1,
        )
        model = PatchEmbeddingConv(
            conv_config(
                embedding_dim=2,
                num_input_channels=2,
                patch_size=2,
                conv_stack_config=stack_config,
            )
        )
        model.eval()
        convolution = model.patch_model[0].model.model
        with torch.no_grad():
            model.class_token.copy_(torch.tensor([[[100.0, 200.0]]]))
            convolution.weight.zero_()
            convolution.weight[0, 0].fill_(1.0)
            convolution.weight[1, 1, 0, 0] = 1.0
            convolution.bias.copy_(torch.tensor([0.5, -1.0]))
        sample = torch.tensor(
            [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
            ]
        )
        inputs = torch.stack([sample, sample * 2.0])

        output = model(inputs)

        expected = torch.tensor(
            [
                [[100.0, 200.0], [12.5, 9.0], [16.5, 19.0]],
                [[100.0, 200.0], [24.5, 19.0], [32.5, 39.0]],
            ]
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(output.shape, (2, 3, 2))
        self.assertEqual(model.patch_model[0].model.input_dim, 2)
        self.assertEqual(model.patch_model[0].model.output_dim, 2)
        self.assertEqual(
            (stack_config.input_dim, stack_config.output_dim),
            (95, 97),
        )
        self.assertTrue(torch.isfinite(output).all())

    def test_too_small_input_is_rejected_before_convolution(self) -> None:
        model = PatchEmbeddingConv(
            conv_config(
                patch_size=4,
                conv_stack_config=conv_stack_config(kernel_size=4),
            )
        )

        with self.assertRaisesRegex(ValueError, "at least 4 pixels, received 2x3"):
            model(torch.ones(1, 1, 2, 3))


class PatchTrainingAndStateBehaviorTests(unittest.TestCase):
    def test_class_token_opt_out_is_parameter_free_and_preserves_patch_gradients(
        self,
    ) -> None:
        cases = (
            (
                PatchEmbeddingLinear,
                linear_config(class_token_flag=False),
            ),
            (
                PatchEmbeddingConv,
                conv_config(
                    class_token_flag=False,
                    conv_stack_config=conv_stack_config(stride=2),
                ),
            ),
        )
        inputs = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4)

        for module_type, config in cases:
            with self.subTest(module_type=module_type.__name__):
                model = config.build()
                self.assertIsInstance(model, module_type)
                values = inputs.clone().requires_grad_()

                output = model(values)
                output.square().mean().backward()

                self.assertEqual(output.shape, (2, 4, 2))
                self.assertFalse(hasattr(model, "class_token"))
                self.assertNotIn("class_token", model.state_dict())
                self.assertIsNotNone(values.grad)
                self.assertGreater(values.grad.abs().sum().item(), 0.0)
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0, name)

                restored = config.build()
                self.assertIsInstance(restored, module_type)
                incompatible = restored.load_state_dict(
                    model.state_dict(),
                    strict=True,
                )
                self.assertEqual(incompatible.missing_keys, [])
                self.assertEqual(incompatible.unexpected_keys, [])

    def test_omitted_and_none_class_token_flags_enable_the_class_token(self) -> None:
        omitted = PatchEmbeddingLinear(linear_config())
        explicit_none = PatchEmbeddingLinear(linear_config(class_token_flag=None))
        explicit_none.load_state_dict(omitted.state_dict(), strict=True)
        inputs = torch.randn(2, 1, 4, 4)

        self.assertTrue(omitted.class_token_flag)
        self.assertTrue(explicit_none.class_token_flag)
        self.assertIn("class_token", omitted.state_dict())
        self.assertEqual(omitted(inputs).shape, (2, 5, 2))
        torch.testing.assert_close(explicit_none(inputs), omitted(inputs))

    def test_dropout_zero_is_a_noop_and_one_is_train_only_for_both_variants(
        self,
    ) -> None:
        cases = (
            (
                PatchEmbeddingLinear,
                linear_config(dropout_probability=0.0),
                linear_config(dropout_probability=1.0),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4),
            ),
            (
                PatchEmbeddingConv,
                conv_config(dropout_probability=0.0),
                conv_config(dropout_probability=1.0),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4),
            ),
        )

        for module_type, baseline_config, dropped_config, inputs in cases:
            with self.subTest(module_type=module_type.__name__):
                baseline = baseline_config.build()
                self.assertIsInstance(baseline, module_type)
                dropped = dropped_config.build()
                self.assertIsInstance(dropped, module_type)
                dropped.load_state_dict(baseline.state_dict(), strict=True)

                baseline.train()
                train_baseline = baseline(inputs)
                baseline.eval()
                eval_baseline = baseline(inputs)
                repeated_baseline = baseline(inputs)
                dropped.eval()
                eval_dropped = dropped(inputs)
                dropped.train()
                train_dropped = dropped(inputs)

                torch.testing.assert_close(
                    train_baseline,
                    eval_baseline,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    repeated_baseline,
                    eval_baseline,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    eval_dropped,
                    eval_baseline,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    train_dropped,
                    torch.zeros_like(train_dropped),
                    rtol=0,
                    atol=0,
                )
                self.assertGreater(eval_baseline.abs().sum().item(), 0.0)

    def test_float64_noncontiguous_inputs_preserve_dtype_device_and_values(
        self,
    ) -> None:
        cases = (
            PatchEmbeddingLinear(
                linear_config(
                    num_input_channels=2,
                    stride=1,
                    embedding_stack_config=linear_stack_config(),
                )
            ),
            PatchEmbeddingConv(
                conv_config(
                    num_input_channels=2,
                    conv_stack_config=conv_stack_config(stride=1),
                )
            ),
        )
        source = torch.arange(48, dtype=torch.float64).reshape(2, 2, 4, 3)
        inputs = source.transpose(-1, -2)
        self.assertFalse(inputs.is_contiguous())

        for model in cases:
            with self.subTest(model=type(model).__name__):
                model.double()
                model.eval()
                noncontiguous_output = model(inputs)
                contiguous_output = model(inputs.contiguous())

                torch.testing.assert_close(
                    noncontiguous_output,
                    contiguous_output,
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(noncontiguous_output.shape, (2, 7, 2))
                self.assertEqual(noncontiguous_output.dtype, torch.float64)
                self.assertEqual(noncontiguous_output.device.type, "cpu")
                self.assertTrue(torch.isfinite(noncontiguous_output).all())

    @pytest.mark.training
    def test_all_trainable_paths_have_finite_nonzero_gradients_and_update(
        self,
    ) -> None:
        cases = (
            (
                PatchEmbeddingLinear(linear_config()),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4) + 1.0,
            ),
            (
                PatchEmbeddingConv(conv_config()),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4) + 1.0,
            ),
        )

        for model, raw_inputs in cases:
            with self.subTest(model=type(model).__name__):
                with torch.no_grad():
                    model.class_token.fill_(1.0)
                    for name, parameter in model.named_parameters():
                        if name != "class_token":
                            parameter.fill_(0.25)
                inputs = raw_inputs.clone().requires_grad_()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                before = {
                    name: parameter.detach().clone()
                    for name, parameter in model.named_parameters()
                }

                loss = model(inputs).square().sum()
                loss.backward()

                torch.testing.assert_close(
                    model.class_token.grad,
                    torch.full_like(model.class_token, 4.0),
                    rtol=0,
                    atol=0,
                )
                self.assertIsNotNone(inputs.grad)
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0.0)
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0, name)

                optimizer.step()

                for name, parameter in model.named_parameters():
                    self.assertFalse(torch.equal(parameter, before[name]), name)

    def test_strict_state_roundtrip_continues_exact_outputs(self) -> None:
        cases = (
            (
                PatchEmbeddingLinear,
                linear_config(),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4),
            ),
            (
                PatchEmbeddingConv,
                conv_config(),
                torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4),
            ),
        )

        for module_type, config, inputs in cases:
            with self.subTest(module_type=module_type.__name__):
                model = config.build()
                self.assertIsInstance(model, module_type)
                model.eval()
                with torch.no_grad():
                    for index, parameter in enumerate(model.parameters()):
                        values = torch.arange(
                            parameter.numel(),
                            dtype=parameter.dtype,
                            device=parameter.device,
                        ).reshape_as(parameter)
                        parameter.copy_(values / 10.0 + index)
                expected = model(inputs)
                state = model.state_dict()

                restored = config.build()
                self.assertIsInstance(restored, module_type)
                incompatible = restored.load_state_dict(state, strict=True)
                restored.eval()
                actual = restored(inputs)

                self.assertEqual(incompatible.missing_keys, [])
                self.assertEqual(incompatible.unexpected_keys, [])
                self.assertEqual(tuple(restored.state_dict()), tuple(state))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    restored(inputs),
                    expected,
                    rtol=0,
                    atol=0,
                )


class PatchInterfaceBehaviorTests(unittest.TestCase):
    def test_unknown_attribute_has_the_standard_module_error(self) -> None:
        import emperor.patch as patch

        with self.assertRaises(AttributeError) as error:
            attrgetter("DoesNotExist")(patch)

        self.assertEqual(
            str(error.exception),
            "module 'emperor.patch' has no attribute 'DoesNotExist'",
        )
        self.assertIsNone(error.exception.__cause__)

    def test_public_interface_eagerly_exports_implementations(
        self,
    ) -> None:
        script = """\
import json
import sys

import emperor.patch as patch

private_modules = (
    "emperor.patch._base",
    "emperor.patch._config",
    "emperor.patch._validation",
    "emperor.patch._variants",
    "emperor.patch._variants.convolutional",
    "emperor.patch._variants.linear",
)
before = {name: name in sys.modules for name in private_modules}
config_first = patch.LinearPatchEmbeddingConfig
config_second = patch.LinearPatchEmbeddingConfig
print(json.dumps({
    "all": patch.__all__,
    "before": before,
    "config_cached": config_first is config_second,
    "config_module": config_first.__module__,
    "implementation_exports": {
        name: hasattr(patch, name)
        for name in ("PatchBase", "PatchEmbeddingLinear", "PatchEmbeddingConv")
    },
}))
"""

        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertEqual(
            json.loads(completed.stdout),
            {
                "all": [
                    "PatchConfig",
                    "LinearPatchEmbeddingConfig",
                    "ConvPatchEmbeddingConfig",
                    "Conv2dLayerConfig",
                    "PatchBase",
                    "PatchEmbeddingLinear",
                    "PatchEmbeddingConv",
                ],
                "before": {
                    "emperor.patch._base": True,
                    "emperor.patch._config": True,
                    "emperor.patch._validation": True,
                    "emperor.patch._variants": True,
                    "emperor.patch._variants.convolutional": True,
                    "emperor.patch._variants.linear": True,
                },
                "config_cached": True,
                "config_module": "emperor.patch._config",
                "implementation_exports": {
                    "PatchBase": True,
                    "PatchEmbeddingLinear": True,
                    "PatchEmbeddingConv": True,
                },
            },
        )


if __name__ == "__main__":
    unittest.main()
