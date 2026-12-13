import unittest

import torch

from emperor.convs import Conv2dLayerConfig
from emperor.halting import SoftHaltingConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStack,
    LayerStackConfig,
    MirroredLayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.patch import (
    ConvPatchEmbeddingConfig,
    LinearPatchEmbeddingConfig,
    PatchBase,
    PatchConfig,
    PatchEmbeddingConv,
    PatchEmbeddingLinear,
)
from emperor.patch._validation import PatchValidator


class DerivedLayerStackConfig(LayerStackConfig):
    pass


class BuildOnlyCollaborator:
    def build(self, overrides: object = None) -> None:
        raise AssertionError("invalid collaborator must not be built")


def linear_stack_config(
    stack_config_type: type[LayerStackConfig] = LayerStackConfig,
) -> LayerStackConfig:
    return stack_config_type(
        input_dim=1,
        hidden_dim=4,
        output_dim=4,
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
            layer_model_config=LinearLayerConfig(bias_flag=True),
        ),
    )


def convolutional_stack_config(
    *,
    kernel_size: int = 2,
    stride: int = 1,
    num_layers: int = 1,
    stack_config_type: type[LayerStackConfig] = LayerStackConfig,
) -> LayerStackConfig:
    return stack_config_type(
        input_dim=1,
        hidden_dim=4,
        output_dim=4,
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
                padding=0,
                bias_flag=True,
            ),
        ),
    )


def linear_config(
    *,
    stride: int = 2,
    padding: int = 0,
    embedding_stack_config: LayerStackConfig | None = None,
) -> LinearPatchEmbeddingConfig:
    if embedding_stack_config is None:
        embedding_stack_config = linear_stack_config()
    return LinearPatchEmbeddingConfig(
        embedding_dim=4,
        num_input_channels=1,
        patch_size=2,
        dropout_probability=0.0,
        stride=stride,
        padding=padding,
        embedding_stack_config=embedding_stack_config,
    )


def conv_config(
    *, conv_stack_config: LayerStackConfig, patch_size: int = 2
) -> ConvPatchEmbeddingConfig:
    return ConvPatchEmbeddingConfig(
        embedding_dim=4,
        num_input_channels=1,
        patch_size=patch_size,
        dropout_probability=0.0,
        conv_stack_config=conv_stack_config,
    )


def projection_config(stack: LayerStackConfig) -> LinearLayerConfig | Conv2dLayerConfig:
    assert stack.layer_config is not None
    projection = stack.layer_config.layer_model_config
    assert isinstance(projection, (LinearLayerConfig, Conv2dLayerConfig))
    return projection


def malformed_common_config(field: str, value: object) -> PatchConfig:
    config = PatchConfig(
        embedding_dim=4, num_input_channels=1, patch_size=2, dropout_probability=0.0
    )
    setattr(config, field, value)
    return config


class PatchValidatorBehaviorTests(unittest.TestCase):
    def test_invalid_scalar_geometry_is_rejected_before_random_draws(self) -> None:
        invalid_values = (True, 0, -1, 1.5, (1,))
        fields = ("num_layers", "kernel_size", "stride")

        for field_name in fields:
            for invalid_value in invalid_values:
                with self.subTest(field_name=field_name, value=invalid_value):
                    stack_config = convolutional_stack_config(
                        kernel_size=3,
                        stride=2,
                        num_layers=2,
                    )
                    layer_model_config = projection_config(stack_config)
                    assert isinstance(layer_model_config, Conv2dLayerConfig)
                    owner = (
                        stack_config
                        if field_name == "num_layers"
                        else layer_model_config
                    )
                    setattr(owner, field_name, invalid_value)
                    snapshot = (
                        stack_config.num_layers,
                        layer_model_config.kernel_size,
                        layer_model_config.stride,
                    )
                    torch.default_generator.manual_seed(700)
                    rng_state = torch.random.get_rng_state()

                    settings = conv_config(patch_size=7, conv_stack_config=stack_config)
                    error = ValueError if type(invalid_value) is int else TypeError
                    with self.assertRaisesRegex(error, field_name):
                        settings.build()
                    self.assertEqual(
                        (
                            stack_config.num_layers,
                            layer_model_config.kernel_size,
                            layer_model_config.stride,
                        ),
                        snapshot,
                    )
                    torch.testing.assert_close(
                        torch.random.get_rng_state(),
                        rng_state,
                        rtol=0,
                        atol=0,
                    )

    def test_ordinary_and_mirrored_geometry_counts_physical_layers(self) -> None:
        for stack_type, expected_size in (
            (LayerStackConfig, 7),
            (MirroredLayerStackConfig, 31),
        ):
            with self.subTest(stack=stack_type):
                stack = convolutional_stack_config(
                    kernel_size=3,
                    stride=2,
                    num_layers=2,
                    stack_config_type=stack_type,
                )
                settings = conv_config(
                    patch_size=expected_size, conv_stack_config=stack
                )
                self.assertEqual(settings.geometry().patch_size, expected_size)

    def test_wrong_linear_topology_fails_before_parameter_initialization(self) -> None:
        settings = linear_config(embedding_stack_config=convolutional_stack_config())
        rng_state = torch.get_rng_state()
        with self.assertRaises(TypeError) as error:
            settings.build()
        self.assertEqual(
            str(error.exception),
            "embedding_stack_config.layer_config.layer_model_config must accept "
            "2D patch rows, got Conv2dLayerConfig",
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_invalid_nested_settings_do_not_change_next_build(self) -> None:
        for is_linear in (True, False):
            for field, value, error in (
                ("layer_config", None, ValueError),
                ("layer_config", object(), TypeError),
                ("num_layers", 0, ValueError),
                ("layer_model_config", None, ValueError),
                ("layer_model_config", object(), TypeError),
                ("bias_flag", None, ValueError),
                ("bias_flag", 1, TypeError),
            ):
                with self.subTest(linear=is_linear, field=field, value=value):
                    if is_linear:
                        stack = linear_stack_config()
                        settings = linear_config(embedding_stack_config=stack)
                        stack_field = "embedding_stack_config"
                    else:
                        stack = convolutional_stack_config()
                        settings = conv_config(conv_stack_config=stack)
                        stack_field = "conv_stack_config"
                    owner: object = stack
                    if field == "layer_model_config":
                        assert stack.layer_config is not None
                        owner = stack.layer_config
                    if field == "bias_flag":
                        owner = projection_config(stack)
                    setattr(owner, field, value)
                    rng_state = torch.get_rng_state()
                    with self.assertRaisesRegex(error, field) as failure:
                        settings.build()
                    if owner is not stack:
                        path = f"{stack_field}.layer_config.layer_model_config"
                        if field == "bias_flag":
                            path += ".bias_flag"
                        message = str(failure.exception)
                        self.assertTrue(message.startswith(f"{path} "), message)
                        if value is not None:
                            self.assertIn(f"got {type(value).__name__}", message)
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
                    actual = linear_config().build()
                    torch.set_rng_state(rng_state)
                    expected = linear_config().build()
                    torch.testing.assert_close(
                        actual.state_dict(), expected.state_dict(), rtol=0, atol=0
                    )

    def test_resolved_stack_dimensions_and_final_bias_override_are_used(self) -> None:
        for is_linear in (True, False):
            stack = linear_stack_config() if is_linear else convolutional_stack_config()
            stack.input_dim = None
            stack.output_dim = None
            stack.last_layer_bias_option = LastLayerBiasOptions.DISABLED
            projection_config(stack).bias_flag = None
            settings = (
                linear_config(embedding_stack_config=stack)
                if is_linear
                else conv_config(conv_stack_config=stack)
            )
            model = settings.build()
            if is_linear:
                assert isinstance(model, PatchEmbeddingLinear)
                projection = model.embedding_model
            else:
                assert isinstance(model, PatchEmbeddingConv)
                projection = model.patch_model
            assert isinstance(projection, LayerStack)
            self.assertEqual(projection.input_dim, 4 if is_linear else 1)
            self.assertEqual(projection.output_dim, 4)
            self.assertIs(projection[0].model.bias_flag, False)
            self.assertIsNone(projection_config(stack).bias_flag)

    def test_stack_checks_see_patch_width_and_output_overrides_before_init(
        self,
    ) -> None:
        for linear, input_dim in ((True, 18), (False, 2)):
            with self.subTest(linear=linear):
                stack = (
                    linear_stack_config() if linear else convolutional_stack_config()
                )
                stack.num_layers = 2
                stack.input_dim = stack.hidden_dim
                stack.shared_halting_config = SoftHaltingConfig()
                config = (
                    linear_config(embedding_stack_config=stack)
                    if linear
                    else conv_config(conv_stack_config=stack)
                )
                config.patch_size = 3
                config.num_input_channels = 2
                config.embedding_dim = 7
                rng_state = torch.get_rng_state()
                with self.assertRaisesRegex(
                    ValueError, f"input_dim={input_dim}, hidden_dim=4, output_dim=7"
                ):
                    config.build()
                self.assertEqual((stack.input_dim, stack.output_dim), (4, 4))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_final_bias_override_does_not_supply_earlier_biases(self) -> None:
        for stack_type, depth, effective_size in (
            (LayerStackConfig, 2, 3),
            (MirroredLayerStackConfig, 1, 3),
        ):
            with self.subTest(stack_type=stack_type):
                stack = convolutional_stack_config(
                    stack_config_type=stack_type, num_layers=depth
                )
                stack.last_layer_bias_option = LastLayerBiasOptions.ENABLED
                projection_config(stack).bias_flag = None
                config = conv_config(conv_stack_config=stack, patch_size=effective_size)
                rng_state = torch.get_rng_state()
                with self.assertRaisesRegex(ValueError, "bias_flag"):
                    config.build()
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))

    def test_padding_and_missing_convolution_parameters_fail_before_rng(self) -> None:
        for field, value, error in (
            ("padding", -1, ValueError),
            ("padding", False, TypeError),
            ("kernel_size", None, ValueError),
            ("stride", None, ValueError),
            ("padding", None, ValueError),
        ):
            with self.subTest(field=field, value=value):
                stack = convolutional_stack_config()
                setattr(projection_config(stack), field, value)
                rng_state = torch.get_rng_state()
                with self.assertRaisesRegex(error, field):
                    conv_config(conv_stack_config=stack).build()
                self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))

    def test_real_patch_modules_use_the_real_validator(self) -> None:
        for module_type in (PatchBase, PatchEmbeddingLinear, PatchEmbeddingConv):
            with self.subTest(module_type=module_type.__name__):
                self.assertIs(module_type.VALIDATOR, PatchValidator)

    def test_stack_collaborators_reject_invalid_nominal_types_before_build(
        self,
    ) -> None:
        invalid_values = (object(), LinearLayerConfig(), BuildOnlyCollaborator())
        cases = (
            (linear_config(), "embedding_stack_config"),
            (
                conv_config(conv_stack_config=convolutional_stack_config()),
                "conv_stack_config",
            ),
        )
        for config, field_name in cases:
            for invalid_value in invalid_values:
                with self.subTest(
                    module_type=config.registry_owner().__name__,
                    invalid_type=type(invalid_value).__name__,
                ):
                    torch.default_generator.manual_seed(701)
                    rng_state = torch.random.get_rng_state()
                    setattr(config, field_name, invalid_value)

                    with self.assertRaises(TypeError) as error:
                        if isinstance(config, LinearPatchEmbeddingConfig):
                            PatchEmbeddingLinear(config)
                        else:
                            PatchEmbeddingConv(config)

                    self.assertEqual(
                        str(error.exception),
                        f"{field_name} must be an instance of LayerStackConfig for "
                        f"{type(config).__name__}, got "
                        f"{type(invalid_value).__name__}",
                    )
                    torch.testing.assert_close(
                        torch.random.get_rng_state(),
                        rng_state,
                        rtol=0,
                        atol=0,
                    )

    def test_linear_patch_accepts_layer_stack_config_subclasses(self) -> None:
        stack_config = linear_stack_config(DerivedLayerStackConfig)
        model = PatchEmbeddingLinear(linear_config(embedding_stack_config=stack_config))

        output = model(torch.ones(2, 1, 4, 4))

        self.assertIs(model.cfg.embedding_stack_config, stack_config)
        self.assertEqual(output.shape, (2, 5, 4))

    def test_convolutional_patch_rejects_non_convolutional_stack_topology(
        self,
    ) -> None:
        config = conv_config(conv_stack_config=linear_stack_config())

        with self.assertRaises(TypeError) as error:
            PatchEmbeddingConv(config)

        self.assertEqual(
            str(error.exception),
            "conv_stack_config.layer_config.layer_model_config must be an instance "
            "of Conv2dLayerConfig for ConvPatchEmbeddingConfig, got "
            "LinearLayerConfig",
        )

    def test_convolutional_patch_rejects_mismatched_effective_geometry_before_rng(
        self,
    ) -> None:
        cases = (
            (
                2,
                convolutional_stack_config(kernel_size=3),
                3,
            ),
            (
                3,
                convolutional_stack_config(
                    kernel_size=2,
                    stride=2,
                    num_layers=2,
                ),
                4,
            ),
            (
                4,
                convolutional_stack_config(
                    kernel_size=2,
                    num_layers=2,
                    stack_config_type=MirroredLayerStackConfig,
                ),
                5,
            ),
        )

        for patch_size, stack_config, effective_patch_size in cases:
            with self.subTest(
                patch_size=patch_size,
                effective_patch_size=effective_patch_size,
                stack_type=type(stack_config).__name__,
            ):
                torch.default_generator.manual_seed(702)
                rng_state = torch.random.get_rng_state()
                config = conv_config(
                    patch_size=patch_size,
                    conv_stack_config=stack_config,
                )

                with self.assertRaises(ValueError) as error:
                    PatchEmbeddingConv(config)

                self.assertEqual(
                    str(error.exception),
                    "patch_size must match the effective convolutional receptive "
                    "field for ConvPatchEmbeddingConfig, got "
                    f"patch_size={patch_size} and "
                    f"effective_patch_size={effective_patch_size}",
                )
                torch.testing.assert_close(
                    torch.random.get_rng_state(),
                    rng_state,
                    rtol=0,
                    atol=0,
                )

    def test_required_common_field_error_is_exact(self) -> None:
        with self.assertRaises(ValueError) as error:
            PatchBase(
                PatchConfig(
                    num_input_channels=1,
                    patch_size=2,
                    dropout_probability=0.0,
                )
            )

        self.assertEqual(
            str(error.exception),
            "embedding_dim is required for PatchConfig, received None",
        )

    def test_common_field_type_errors_are_exact(self) -> None:
        invalid_cases = (
            ("embedding_dim", "4", "embedding_dim must be int"),
            ("num_input_channels", 1.0, "num_input_channels must be int"),
            ("patch_size", True, "patch_size must be int"),
            (
                "dropout_probability",
                0,
                "dropout_probability must be float",
            ),
        )

        for field_name, value, message_prefix in invalid_cases:
            config = malformed_common_config(field_name, value)
            with self.subTest(field_name=field_name):
                with self.assertRaises(TypeError) as error:
                    PatchBase(config)
                self.assertEqual(
                    str(error.exception),
                    f"{message_prefix} for PatchConfig, got {type(value).__name__}",
                )

    def test_every_common_dimension_is_validated_with_exact_message(self) -> None:
        for field_name in ("embedding_dim", "num_input_channels", "patch_size"):
            config = malformed_common_config(field_name, 0)
            with self.subTest(field_name=field_name):
                with self.assertRaises(ValueError) as error:
                    PatchBase(config)
                self.assertEqual(
                    str(error.exception),
                    f"{field_name} must be greater than 0, received 0",
                )

    def test_dropout_accepts_both_boundaries_and_rejects_outside_them(self) -> None:
        for probability in (0.0, 1.0):
            with self.subTest(probability=probability):
                model = PatchBase(
                    PatchConfig(
                        embedding_dim=4,
                        num_input_channels=1,
                        patch_size=2,
                        dropout_probability=probability,
                    )
                )
                self.assertEqual(model.dropout.p, probability)

        for probability in (-0.1, 1.1):
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError) as error:
                    PatchBase(
                        PatchConfig(
                            embedding_dim=4,
                            num_input_channels=1,
                            patch_size=2,
                            dropout_probability=probability,
                        )
                    )
                self.assertEqual(
                    str(error.exception),
                    "dropout_probability must be in [0.0, 1.0], "
                    f"received {probability}",
                )

    def test_class_token_flag_accepts_bool_or_none_and_rejects_other_values(
        self,
    ) -> None:
        for flag in (True, False, None):
            with self.subTest(flag=flag):
                model = PatchBase(
                    PatchConfig(
                        embedding_dim=4,
                        num_input_channels=1,
                        patch_size=2,
                        dropout_probability=0.0,
                        class_token_flag=flag,
                    )
                )
                self.assertEqual(model.class_token_flag, flag is not False)

        for value in (0, 1, "false"):
            with self.subTest(value=value):
                config = malformed_common_config("class_token_flag", value)
                with self.assertRaises(TypeError) as error:
                    PatchBase(config)
                self.assertEqual(
                    str(error.exception),
                    "class_token_flag must be bool or None for PatchConfig, got "
                    f"{type(value).__name__}",
                )

    def test_linear_stride_must_be_positive_at_construction(self) -> None:
        for stride in (0, -1):
            with self.subTest(stride=stride):
                with self.assertRaises(ValueError) as error:
                    PatchEmbeddingLinear(linear_config(stride=stride))
                self.assertEqual(
                    str(error.exception),
                    f"stride must be greater than 0, received {stride}",
                )

    def test_linear_padding_must_be_nonnegative_at_construction(self) -> None:
        with self.assertRaises(ValueError) as error:
            PatchEmbeddingLinear(linear_config(padding=-1))

        self.assertEqual(
            str(error.exception),
            "padding must be greater than or equal to 0, received -1",
        )

    def test_forward_input_error_contracts_are_exact(self) -> None:
        model = PatchEmbeddingLinear(linear_config())
        invalid_cases = (
            (
                [1, 2, 3],
                TypeError,
                "Input Error: forward input must be a Tensor, received list.",
            ),
            (
                torch.ones(1, 4, 4),
                ValueError,
                "Input Error: PatchBase expects a 4D input tensor "
                "(batch, channels, height, width), received a 3D tensor "
                "with shape (1, 4, 4).",
            ),
            (
                torch.ones(2, 3, 4, 5),
                ValueError,
                "Input Error: input channel dimension must match "
                "'num_input_channels', received num_input_channels=1 and "
                "input shape (2, 3, 4, 5).",
            ),
        )

        for value, error_type, expected_message in invalid_cases:
            with self.subTest(error_type=error_type.__name__):
                with self.assertRaises(error_type) as error:
                    model(value)
                self.assertEqual(str(error.exception), expected_message)


if __name__ == "__main__":
    unittest.main()
