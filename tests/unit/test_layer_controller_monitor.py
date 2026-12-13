import unittest

import torch

from emperor.layers import (
    ActivationOptions,
    AdditiveResidualConfig,
    AttentionResidualConfig,
    GateConfig,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerControllerMonitorCallback,
    LayerGateOptions,
    LayerNormPositionOptions,
    LayerStack,
    LayerStackConfig,
    LayerState,
    ResidualConfig,
    WeightedBlendResidualConfig,
    WeightedResidualConfig,
)
from emperor.layers._monitoring.diagnostics import _LayerGateTrackingContext
from emperor.linears import LinearLayerConfig
from support.monitor import (
    CaptureLightningModule,
    NoExperimentLightningModule,
    RecordingLightningModule,
    TrainerStub,
    orchestration_calls,
    same_bound_method,
)

ACTIVATION_METHOD_NAME = "_LayerPostprocessingDelegate__maybe_apply_activation"


class RejectingForwardHookModule(torch.nn.Identity):
    def __init__(self) -> None:
        super().__init__()
        self.reject_forward_hooks = True

    def register_forward_hook(self, *args, **kwargs):
        if self.reject_forward_hooks:
            raise RuntimeError("deliberate forward-hook registration failure")
        return super().register_forward_hook(*args, **kwargs)


class TestLayerControllerMonitorCallback(unittest.TestCase):
    def test_tracking_orchestrations_list_each_tracked_fact(self):
        cls = LayerControllerMonitorCallback
        cases = (
            (
                cls._LayerControllerMonitorCallback__track_gate_diagnostics,
                (
                    "__track_raw_gate_mean",
                    "__track_raw_gate_variance",
                    "__track_raw_gate_positive_fraction",
                    "__track_raw_gate_saturation_fraction",
                    "__track_effective_gate_mean",
                    "__track_effective_gate_variance",
                    "__track_effective_gate_positive_fraction",
                    "__track_effective_gate_saturation_fraction",
                ),
            ),
            (
                cls._LayerControllerMonitorCallback__track_dropout_diagnostics,
                (
                    "__track_dropout_zero_fraction",
                    "__track_dropped_nonzero_fraction",
                ),
            ),
            (
                cls._LayerControllerMonitorCallback__track_layer_norm_diagnostics,
                (
                    "__track_layer_norm_output_mean",
                    "__track_layer_norm_output_variance",
                    "__track_layer_norm_relative_delta_norm",
                ),
            ),
            (
                cls._LayerControllerMonitorCallback__track_activation_diagnostics,
                (
                    "__track_activation_zero_fraction",
                    "__track_activation_saturation_fraction",
                ),
            ),
            (
                cls._LayerControllerMonitorCallback__track_residual_diagnostics,
                (
                    "__track_residual_contribution_ratio",
                    "__track_residual_input_ratio",
                ),
            ),
        )

        for orchestration, expected_calls in cases:
            with self.subTest(orchestration=orchestration.__name__):
                self.assertEqual(
                    orchestration_calls(orchestration),
                    expected_calls,
                )

    def linear_stack_config(self, dim: int = 4) -> LayerStackConfig:
        return LayerStackConfig(
            input_dim=dim,
            hidden_dim=dim,
            output_dim=dim,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=LayerConfig(
                input_dim=dim,
                output_dim=dim,
                activation=ActivationOptions.DISABLED,
                residual_config=None,
                dropout_probability=0.0,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                gate_config=None,
                halting_config=None,
                memory_config=None,
                layer_model_config=LinearLayerConfig(
                    input_dim=dim,
                    output_dim=dim,
                    bias_flag=True,
                ),
            ),
        )

    def layer(
        self,
        with_gate: bool = True,
        gate_option: LayerGateOptions | None = None,
        activation: ActivationOptions = ActivationOptions.TANH,
        residual_option: type[ResidualConfig] = (AdditiveResidualConfig),
    ) -> Layer:
        return Layer(
            LayerConfig(
                input_dim=4,
                output_dim=4,
                activation=activation,
                residual_config=residual_option(
                    **(
                        {"coefficient_activation": ActivationOptions.SIGMOID}
                        if residual_option
                        in (WeightedResidualConfig, WeightedBlendResidualConfig)
                        else {}
                    ),
                    **(
                        {"block_size": 1, "rms_norm_epsilon": 1e-6}
                        if residual_option is AttentionResidualConfig
                        else {}
                    ),
                ),
                dropout_probability=0.25,
                layer_norm_position=LayerNormPositionOptions.BEFORE,
                gate_config=(
                    GateConfig(
                        model_config=self.linear_stack_config(),
                        option=gate_option or LayerGateOptions.MULTIPLIER,
                        activation=ActivationOptions.SIGMOID,
                    )
                    if with_gate
                    else None
                ),
                halting_config=None,
                memory_config=None,
                layer_model_config=LinearLayerConfig(
                    input_dim=4,
                    output_dim=4,
                    bias_flag=True,
                ),
            )
        )

    def state(self):
        return LayerState(hidden=torch.randn(3, 4))

    def test_rejects_non_positive_cadence(self):
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    LayerControllerMonitorCallback(log_every_n_steps=bad)

    def test_rejects_non_integer_cadence(self):
        for bad in (True, 1.5, "1"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError) as error:
                    LayerControllerMonitorCallback(log_every_n_steps=bad)
                self.assertEqual(
                    str(error.exception),
                    "log_every_n_steps must be a positive integer, "
                    f"received {type(bad).__name__}.",
                )

    def test_monitoring_hooks_delegate_modules_without_an_observation_interface(
        self,
    ):
        for residual_option in (
            AdditiveResidualConfig,
            WeightedResidualConfig,
            WeightedBlendResidualConfig,
        ):
            with self.subTest(residual=residual_option.__name__):
                layer = self.layer(with_gate=False, residual_option=residual_option)
                layer.eval()
                module = CaptureLightningModule(layer=layer)
                callback = LayerControllerMonitorCallback(log_every_n_steps=1)
                original_activation = getattr(
                    layer.pipeline.postprocessing, ACTIVATION_METHOD_NAME
                )
                self.assertFalse(hasattr(layer, "_install_controller_observation"))

                hidden = torch.tensor([[1.0, -2.0, 3.0, 0.5]], requires_grad=True)
                expected = layer(LayerState(hidden=hidden)).hidden
                expected_gradient = torch.autograd.grad(expected.sum(), hidden)[0]

                callback.on_fit_start(TrainerStub(), module)
                result = layer(LayerState(hidden=hidden))
                result.hidden.sum().backward()

                torch.testing.assert_close(result.hidden, expected)
                torch.testing.assert_close(hidden.grad, expected_gradient)
                self.assertIn("layer/activation/zero_fraction", module.logged_tags)
                self.assertIn("layer/residual/contribution_ratio", module.logged_tags)
                self.assertIn("layer/residual/input_ratio", module.logged_tags)

                callback.on_fit_end(TrainerStub(), module)
                self.assertTrue(
                    same_bound_method(
                        getattr(layer.pipeline.postprocessing, ACTIVATION_METHOD_NAME),
                        original_activation,
                    )
                )
                self.assertEqual(callback._wrapped_methods, [])
                self.assertEqual(layer.pipeline.residual.connection._forward_hooks, {})

    def test_discovers_only_layer_modules(self):
        module = CaptureLightningModule(layer=self.layer(), other=torch.nn.Linear(4, 4))
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)

        module.layer(self.state())
        self.assertIn("layer/gate/output_mean", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)

    def test_respects_global_step_cadence(self):
        layer = self.layer()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=2)
        callback.on_fit_start(TrainerStub(), module)

        module.global_step = 1
        layer(self.state())
        self.assertEqual(module.logged, [])

        module.global_step = 2
        layer(self.state())
        self.assertIn("layer/gate/output_mean", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)

    def test_repeated_fit_start_replaces_existing_instrumentation(self):
        layer = self.layer()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)
        first_hook_count = len(callback._hooks)
        first_replacement_count = len(callback._wrapped_methods)
        callback.on_fit_start(TrainerStub(), module)
        layer(self.state())

        self.assertEqual(len(callback._hooks), first_hook_count)
        self.assertEqual(len(callback._wrapped_methods), first_replacement_count)
        self.assertEqual(module.logged_tags.count("layer/gate/output_mean"), 1)
        callback.on_fit_end(TrainerStub(), module)
        self.assertEqual(callback._wrapped_methods, [])

    def test_independent_controllers_can_detach_in_registration_order(self) -> None:
        layer = self.layer()
        module = RecordingLightningModule(layer=layer)
        first = LayerControllerMonitorCallback(log_every_n_steps=1)
        second = LayerControllerMonitorCallback(log_every_n_steps=1)
        postprocessing = layer.pipeline.postprocessing
        first.on_fit_start(module.trainer, module)
        second.on_fit_start(module.trainer, module)
        first.on_fit_end(module.trainer, module)
        layer(self.state())
        self.assertEqual(module.logged_tags.count("layer/activation/zero_fraction"), 1)
        second.on_fit_end(module.trainer, module)
        self.assertNotIn(ACTIVATION_METHOD_NAME, vars(postprocessing))
        layer(self.state())
        self.assertEqual(module.logged_tags.count("layer/activation/zero_fraction"), 1)

    def test_partial_setup_failure_restores_real_hooks_for_retry(self):
        first_layer = self.layer()
        failing_layer = self.layer()
        rejecting_dropout = RejectingForwardHookModule()
        failing_layer.pipeline.postprocessing.dropout = rejecting_dropout
        module = CaptureLightningModule(first=first_layer, second=failing_layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        hook_targets = (
            first_layer.pipeline.postprocessing.gate.model,
            first_layer.pipeline.postprocessing.dropout,
            first_layer.pipeline.normalization.module,
            first_layer.pipeline.residual.connection,
            failing_layer.pipeline.postprocessing.gate.model,
            rejecting_dropout,
            failing_layer.pipeline.normalization.module,
            failing_layer.pipeline.residual.connection,
        )
        activation_methods = tuple(
            (
                layer.pipeline.postprocessing,
                getattr(layer.pipeline.postprocessing, ACTIVATION_METHOD_NAME),
            )
            for layer in (first_layer, failing_layer)
        )
        original_hooks = {
            id(target): dict(target._forward_hooks) for target in hook_targets
        }

        with self.assertRaisesRegex(
            RuntimeError,
            "deliberate forward-hook registration failure",
        ):
            callback.on_fit_start(TrainerStub(), module)

        self.assertEqual(callback._hooks, [])
        self.assertEqual(callback._wrapped_methods, [])
        self.assertEqual(callback._hooked_gate_model_ids, set())
        for target in hook_targets:
            self.assertEqual(target._forward_hooks, original_hooks[id(target)])
        for owner, original_activation in activation_methods:
            self.assertTrue(
                same_bound_method(
                    getattr(owner, ACTIVATION_METHOD_NAME),
                    original_activation,
                )
            )

        rejecting_dropout.reject_forward_hooks = False
        callback.on_fit_start(TrainerStub(), module)
        first_layer(self.state())
        failing_layer(self.state())

        self.assertGreater(len(callback._hooks), 0)
        self.assertIn("first/gate/output_mean", module.logged_tags)
        self.assertIn("second/dropout/zero_fraction", module.logged_tags)

        callback.on_fit_end(TrainerStub(), module)
        for target in hook_targets:
            self.assertEqual(target._forward_hooks, original_hooks[id(target)])
        for owner, original_activation in activation_methods:
            self.assertTrue(
                same_bound_method(
                    getattr(owner, ACTIVATION_METHOD_NAME),
                    original_activation,
                )
            )

    def test_logs_expected_finite_scalar_tags(self):
        layer = self.layer()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        layer(self.state())

        expected_tags = {
            "layer/gate/output_mean",
            "layer/gate/output_var",
            "layer/gate/positive_fraction",
            "layer/gate/saturation_fraction",
            "layer/gate/effective_mean",
            "layer/gate/effective_var",
            "layer/gate/effective_positive_fraction",
            "layer/gate/effective_saturation_fraction",
            "layer/residual/contribution_ratio",
            "layer/dropout/zero_fraction",
            "layer/layer_norm/output_mean",
            "layer/layer_norm/output_var",
            "layer/layer_norm/relative_delta_norm",
            "layer/activation/zero_fraction",
            "layer/activation/saturation_fraction",
        }
        self.assertTrue(expected_tags.issubset(set(module.logged_tags)))
        for tag in expected_tags:
            self.assertTrue(
                torch.isfinite(torch.as_tensor(module.logged_value(tag))).all(), tag
            )
        callback.on_fit_end(TrainerStub(), module)

    def test_skips_missing_layer_gate_metrics(self):
        layer = self.layer(with_gate=False)
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        layer(self.state())

        self.assertEqual(callback._hooked_gate_model_ids, set())
        self.assertFalse(
            any(tag.startswith("layer/gate/") for tag in module.logged_tags)
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_skips_disabled_activation_metrics(self):
        layer = self.layer(activation=ActivationOptions.DISABLED)
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        self.assertEqual(callback._wrapped_methods, [])
        layer(self.state())

        self.assertFalse(
            any(tag.startswith("layer/activation/") for tag in module.logged_tags)
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_attention_residual_skips_pairwise_metrics_and_cleans_up_safely(self):
        layer = self.layer(
            residual_option=AttentionResidualConfig,
        )
        state = self.state()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        layer(state)

        self.assertIn("layer/activation/zero_fraction", module.logged_tags)
        self.assertFalse(
            any(tag.startswith("layer/residual/") for tag in module.logged_tags)
        )
        callback.on_exception(TrainerStub(), module, RuntimeError("deliberate"))
        self.assertEqual(layer.pipeline.residual.connection._forward_hooks, {})
        self.assertEqual(callback._wrapped_methods, [])
        self.assertEqual(callback._hooks, [])

    def test_logs_effective_gate_values_with_selected_gate_option(self):
        layer = self.layer(gate_option=LayerGateOptions.MULTIPLIER)
        gate_layer = layer.pipeline.postprocessing.gate.model[0]
        with torch.no_grad():
            gate_layer.model.weight_params.zero_()
            gate_layer.model.bias_params.zero_()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        layer(self.state())

        torch.testing.assert_close(
            torch.as_tensor(module.logged_value("layer/gate/output_mean")),
            torch.tensor(0.0),
        )
        torch.testing.assert_close(
            torch.as_tensor(module.logged_value("layer/gate/effective_mean")),
            torch.tensor(0.5),
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_gate_diagnostics_tolerate_missing_effective_values(self):
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        raw_values = torch.tensor([-1.0, 1.0])
        layer = self.layer(with_gate=False)
        effective_values = (
            callback._LayerControllerMonitorCallback__effective_layer_gate_values(
                layer,
                raw_values,
            )
        )
        self.assertIs(effective_values, raw_values)

        module = CaptureLightningModule()
        callback._LayerControllerMonitorCallback__track_gate_diagnostics(
            _LayerGateTrackingContext(
                pl_module=module,
                module_name="layer",
                raw_values=raw_values,
                effective_values=None,
            )
        )

        self.assertEqual(
            set(module.logged_tags),
            {
                "layer/gate/output_mean",
                "layer/gate/output_var",
                "layer/gate/positive_fraction",
                "layer/gate/saturation_fraction",
            },
        )

    def test_runs_without_visual_experiment(self):
        layer = self.layer()
        module = NoExperimentLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        layer(self.state())

        self.assertIn("layer/gate/output_mean", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)

    def test_shared_gate_module_registers_one_hook(self):
        stack = LayerStack(
            LayerStackConfig(
                input_dim=4,
                hidden_dim=4,
                output_dim=4,
                num_layers=3,
                last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
                apply_output_postprocessing_flag=False,
                shared_gate_config=GateConfig(
                    model_config=self.linear_stack_config(4),
                    option=LayerGateOptions.MULTIPLIER,
                    activation=ActivationOptions.SIGMOID,
                ),
                layer_config=LayerConfig(
                    input_dim=4,
                    output_dim=4,
                    activation=ActivationOptions.DISABLED,
                    residual_config=None,
                    dropout_probability=0.0,
                    layer_norm_position=LayerNormPositionOptions.DISABLED,
                    gate_config=None,
                    halting_config=None,
                    memory_config=None,
                    layer_model_config=LinearLayerConfig(
                        input_dim=4,
                        output_dim=4,
                        bias_flag=True,
                    ),
                ),
            )
        )
        module = CaptureLightningModule(stack=stack)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        stack(self.state())

        self.assertEqual(len(callback._hooks), 1)
        self.assertEqual(
            module.logged_tags.count("stack.layers.0/gate/output_mean"),
            len(stack),
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_removes_hooks_and_clears_state_on_fit_end(self):
        layer = self.layer()
        module = CaptureLightningModule(layer=layer)
        callback = LayerControllerMonitorCallback(log_every_n_steps=1)
        original_activation = getattr(
            layer.pipeline.postprocessing, ACTIVATION_METHOD_NAME
        )

        callback.on_fit_start(TrainerStub(), module)
        self.assertTrue(callback._wrapped_methods)
        self.assertTrue(layer.pipeline.residual.connection._forward_hooks)
        self.assertGreater(len(callback._hooks), 0)

        callback.on_fit_end(TrainerStub(), module)

        self.assertTrue(
            same_bound_method(
                getattr(layer.pipeline.postprocessing, ACTIVATION_METHOD_NAME),
                original_activation,
            )
        )
        self.assertEqual(layer.pipeline.residual.connection._forward_hooks, {})
        self.assertEqual(callback._wrapped_methods, [])
        self.assertEqual(callback._hooks, [])
        self.assertEqual(callback._hooked_gate_model_ids, set())


if __name__ == "__main__":
    unittest.main()
