import unittest
from dataclasses import dataclass

import torch

from emperor.config import ConfigBase, optional_field
from emperor.halting import HaltingHiddenStateModeOptions, StickBreakingConfig
from emperor.layers import (
    ActivationOptions,
    GateConfig,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerGateOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
    NormalizationOptions,
    RecurrentLayer,
    RecurrentLayerConfig,
    RecurrentLayerMonitorCallback,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.nn import Module
from support.monitor import (
    CaptureLightningModule,
    NoExperimentLightningModule,
    RecordingLightningModule,
    TrainerStub,
    orchestration_calls,
    same_bound_method,
)


@dataclass
class IncrementBlockConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    increment: float | None = optional_field("Increment.")
    fail_on_call: int | None = optional_field("One-based call that raises.")

    def _registry_owner(self) -> type:
        return IncrementBlock


class IncrementBlock(Module):
    def __init__(
        self,
        cfg: IncrementBlockConfig,
        overrides: IncrementBlockConfig | None = None,
    ):
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.input_dim = self.cfg.input_dim
        self.output_dim = self.cfg.output_dim
        self.increment = self.cfg.increment
        self.call_count = 0

    def forward(self, state: LayerState) -> LayerState:
        self.call_count += 1
        state.hidden = state.hidden + self.increment
        if self.call_count == self.cfg.fail_on_call:
            raise RuntimeError("target transition failed")
        return state


class ConstantGate(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, state: LayerState) -> LayerState:
        return LayerState(hidden=torch.full_like(state.hidden, self.value))


class CountingGate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def forward(self, state: LayerState) -> LayerState:
        self.call_count += 1
        return LayerState(
            hidden=torch.full_like(state.hidden, float(self.call_count)),
        )


class TestRecurrentLayerMonitorCallback(unittest.TestCase):
    def test_tracking_orchestration_lists_each_tracked_fact(self):
        cls = RecurrentLayerMonitorCallback
        orchestration = cls._RecurrentLayerMonitorCallback__track_recurrent_diagnostics

        self.assertEqual(
            orchestration_calls(orchestration),
            (
                "__track_actual_steps",
                "__track_hidden_delta_mean",
                "__track_maximum_hidden_delta",
                "__track_final_hidden_delta",
                "__track_convergence_ratio",
                "__track_maximum_step_fraction",
                "__track_settled_steps",
                "__track_active_steps",
                "__track_depth_transition_active",
                "__track_depth_transition_weight",
                "__track_per_step_hidden_delta_mean",
                "__track_gate_open_mean",
                "__track_gate_open_fraction",
                "__track_gate_saturation_fraction",
                "__track_hidden_delta_history",
                "__track_hidden_delta_histogram",
                "__track_hidden_delta_heatmap",
            ),
        )

    def gate_config(self, dim: int = 4) -> LayerStackConfig:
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

    def recurrent(
        self,
        with_gate: bool = True,
        gate_option: LayerGateOptions | None = None,
        gate_activation: ActivationOptions | None = ActivationOptions.SIGMOID,
    ) -> RecurrentLayer:
        cfg = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=3,
            initial_iterations=3,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
            ),
            gate_config=(
                GateConfig(
                    model_config=self.gate_config(),
                    option=gate_option or LayerGateOptions.MULTIPLIER,
                    activation=gate_activation,
                )
                if with_gate
                else None
            ),
            residual_config=None,
            halting_config=None,
        )
        return RecurrentLayer(cfg)

    def state(self):
        return LayerState(hidden=torch.zeros(2, 4))

    def tiny_recursive_model(self, with_gate: bool = False):
        return TinyRecursiveModelRecurrentConfig(
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
            ),
            latent_updates_per_answer_update=2,
            answer_update_count=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            initialization_standard_deviation=0.0,
            gate_config=(
                GateConfig(
                    model_config=self.gate_config(),
                    option=LayerGateOptions.MULTIPLIER,
                    activation=ActivationOptions.SIGMOID,
                )
                if with_gate
                else None
            ),
        ).build()

    def hierarchical_reasoning_model(self):
        transition_config = IncrementBlockConfig(
            input_dim=4,
            output_dim=4,
            increment=0.25,
        )
        return HierarchicalReasoningModelRecurrentConfig(
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            high_block_config=transition_config,
            low_block_config=transition_config,
            high_cycles=2,
            initial_iterations=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=1,
            low_cycles=2,
            initialization_standard_deviation=0.0,
        ).build()

    def test_rejects_non_positive_cadence(self):
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    RecurrentLayerMonitorCallback(log_every_n_steps=bad)

    def test_rejects_non_positive_history_size(self):
        for bad in (0, -1):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    RecurrentLayerMonitorCallback(history_size=bad)

    def test_rejects_non_integer_options(self):
        for option_name in ("log_every_n_steps", "history_size"):
            for bad in (True, 1.5, "1"):
                with self.subTest(option_name=option_name, bad=bad):
                    with self.assertRaises(TypeError) as error:
                        RecurrentLayerMonitorCallback(**{option_name: bad})
                    self.assertEqual(
                        str(error.exception),
                        f"{option_name} must be a positive integer, "
                        f"received {type(bad).__name__}.",
                    )

    def test_discovers_only_recurrent_layers(self):
        module = CaptureLightningModule(
            recurrent=self.recurrent(), other=torch.nn.Linear(4, 4)
        )
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)

        self.assertEqual(set(callback._delta_history), {"recurrent"})
        callback.on_fit_end(TrainerStub(), module)

    def test_respects_runtime_diagnostic_capability(self):
        recurrent = self.recurrent()
        recurrent.supports_recurrent_diagnostics = False
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)

        self.assertEqual(callback._delta_history, {})
        self.assertEqual(callback._observed_recurrent_layers, [])

    def test_gate_value_fallback_is_sigmoid(self):
        gate_logits = torch.tensor([-1.0, 0.0, 1.0])

        effective_values = RecurrentLayerMonitorCallback._RecurrentLayerMonitorCallback__effective_recurrent_gate_values(
            torch.nn.Identity(),
            gate_logits,
        )

        torch.testing.assert_close(effective_values, torch.sigmoid(gate_logits))

    def test_respects_global_step_cadence(self):
        recurrent = self.recurrent()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=2)
        callback.on_fit_start(TrainerStub(), module)

        module.global_step = 1
        recurrent(self.state())
        self.assertEqual(module.logged, [])

        module.global_step = 2
        recurrent(self.state())
        self.assertIn("recurrent/recurrent/actual_steps", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)

    def test_two_monitors_preserve_step_counts_and_the_previous_observer(self) -> None:
        transitions: list[torch.Tensor] = []

        def record_step(previous: torch.Tensor, current: torch.Tensor) -> None:
            transitions.append(current - previous)

        for order in ((0, 1), (1, 0)):
            with self.subTest(removal_order=order):
                recurrent = self.recurrent(with_gate=False)
                module = RecordingLightningModule(layer=recurrent)
                trainer = module.trainer
                recurrent.step.set_diagnostic_observer(record_step)
                callbacks = [
                    RecurrentLayerMonitorCallback(log_every_n_steps=1) for _ in order
                ]
                for callback in callbacks:
                    callback.on_fit_start(trainer, module)
                for index, remaining in zip((*order, None), (2, 1, 0), strict=True):
                    module.logged.clear()
                    transitions.clear()
                    recurrent(self.state())
                    actual_steps = [
                        float(value)
                        for tag, value in module.logged
                        if tag == "layer/recurrent/actual_steps"
                    ]
                    self.assertEqual(actual_steps, [3.0] * remaining)
                    self.assertEqual(len(transitions), 3)
                    if index is not None:
                        callbacks[index].on_fit_end(trainer, module)
                self.assertIs(recurrent.step.diagnostic_observer, record_step)
                self.assertNotIn("forward", vars(recurrent))

    def test_repeated_fit_start_replaces_existing_instrumentation(self):
        recurrent = self.recurrent()
        original_forward = recurrent.forward
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)
        callback.on_fit_start(TrainerStub(), module)
        recurrent(self.state())

        self.assertEqual(len(callback._wrapped_methods), 1)
        self.assertEqual(callback._observed_recurrent_layers, [recurrent])
        self.assertEqual(
            module.logged_tags.count("recurrent/recurrent/actual_steps"),
            1,
        )
        callback.on_fit_end(TrainerStub(), module)
        self.assertTrue(same_bound_method(recurrent.forward, original_forward))

    def test_minimum_depth_is_reported_as_realized_recurrent_steps(self):
        dim = 4
        halting_gate_config = LayerStackConfig(
            input_dim=dim,
            hidden_dim=dim,
            output_dim=2,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DISABLED,
            apply_output_postprocessing_flag=False,
            layer_config=LayerConfig(
                activation=ActivationOptions.DISABLED,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                residual_config=None,
                dropout_probability=0.0,
                gate_config=None,
                halting_config=None,
                memory_config=None,
                layer_model_config=LinearLayerConfig(bias_flag=False),
            ),
        )
        recurrent = (
            RecurrentLayerConfig(
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=dim,
                output_dim=dim,
                max_steps=5,
                initial_iterations=5,
                iteration_increment=1,
                forward_calls_before_iteration_increment=1,
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                block_config=IncrementBlockConfig(
                    input_dim=dim,
                    output_dim=dim,
                    increment=0.25,
                ),
                halting_config=StickBreakingConfig(
                    input_dim=dim,
                    threshold=0.49,
                    ponder_cost_weight=1.0,
                    min_steps=3,
                    dropout_probability=0.0,
                    hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
                    halting_gate_config=halting_gate_config,
                ),
            )
            .build()
            .eval()
        )
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        torch.testing.assert_close(
            module.logged_value("recurrent/recurrent/actual_steps"),
            torch.tensor(3.0),
        )
        self.assertEqual(
            len(callback._observations[id(recurrent)].step_deltas),
            3,
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_smooth_handoff_reports_target_path_and_pre_forward_schedule(self):
        recurrent = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=3,
            initial_iterations=2,
            gradient_transition_count=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=4,
            smooth_iteration_growth_flag=True,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
            ),
        ).build()
        for _ in range(4):
            recurrent(self.state())
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        expected_metrics = {
            "actual_steps": 3.0,
            "max_step_fraction": 1.0,
            "settled_steps": 2.0,
            "active_steps": 3.0,
            "depth_transition_active": 1.0,
            "depth_transition_weight": 0.5,
        }
        for metric_name, expected in expected_metrics.items():
            with self.subTest(metric_name=metric_name):
                torch.testing.assert_close(
                    torch.as_tensor(
                        module.logged_value(f"recurrent/recurrent/{metric_name}")
                    ),
                    torch.tensor(expected),
                )
        self.assertEqual(
            len(callback._observations[id(recurrent)].step_deltas),
            3,
        )
        self.assertEqual(
            recurrent.recurrent_iteration_schedule.snapshot().transition_weight,
            1.0,
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_full_gradient_smooth_handoff_reports_each_nested_transition_once(
        self,
    ) -> None:
        recurrent = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=3,
            initial_iterations=2,
            no_gradient_transition_count=0,
            iteration_increment=1,
            forward_calls_before_iteration_increment=4,
            smooth_iteration_growth_flag=True,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
            ),
        ).build()
        recurrent.recurrent_iteration_schedule.forward_call_progress.fill_(4)
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        observation = callback._observations[id(recurrent)]
        self.assertEqual(recurrent.block_model.call_count, 3)
        self.assertEqual(len(observation.step_deltas), 3)
        torch.testing.assert_close(
            torch.as_tensor(
                module.logged_value("recurrent/recurrent/depth_transition_weight")
            ),
            torch.tensor(0.5),
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_smooth_handoff_gate_metrics_exclude_the_provisional_source_suffix(
        self,
    ) -> None:
        recurrent = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=3,
            initial_iterations=2,
            gradient_transition_count=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=4,
            smooth_iteration_growth_flag=True,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
            ),
            gate_config=GateConfig(
                model_config=self.gate_config(),
                option=LayerGateOptions.MULTIPLIER,
                activation=ActivationOptions.SIGMOID,
            ),
        ).build()
        for _ in range(4):
            recurrent(self.state())
        recurrent.pipeline.postprocessing.gate.model = CountingGate()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        observation = callback._observations[id(recurrent)]
        actual_gate_means = torch.stack(
            [gate_values.mean() for gate_values in observation.gate_values]
        )
        expected_target_gate_means = torch.sigmoid(torch.tensor([1.0, 3.0, 4.0]))
        torch.testing.assert_close(
            actual_gate_means,
            expected_target_gate_means,
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_failed_smooth_handoff_discards_partial_monitor_observation(self):
        recurrent = RecurrentLayerConfig(
            recurrent_normalization=NormalizationOptions.LAYER_NORM,
            input_dim=4,
            output_dim=4,
            max_steps=3,
            initial_iterations=2,
            gradient_transition_count=2,
            iteration_increment=1,
            forward_calls_before_iteration_increment=4,
            smooth_iteration_growth_flag=True,
            recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
            block_config=IncrementBlockConfig(
                input_dim=4,
                output_dim=4,
                increment=0.25,
                fail_on_call=4,
            ),
        ).build()
        recurrent.recurrent_iteration_schedule.load_state_dict(
            {"forward_call_progress": torch.tensor(4, dtype=torch.long)},
            strict=True,
        )
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        with self.assertRaisesRegex(RuntimeError, "target transition failed"):
            recurrent(self.state())

        self.assertNotIn(id(recurrent), callback._observations)
        self.assertNotIn(id(recurrent), callback._latest_gate_logits)
        self.assertEqual(
            recurrent.recurrent_iteration_schedule.snapshot().forward_call_progress,
            4,
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_nested_smooth_handoffs_report_only_the_target_transition_path(self):
        transition_config = IncrementBlockConfig(
            input_dim=4,
            output_dim=4,
            increment=0.25,
        )
        recurrent_configs = (
            TinyRecursiveModelRecurrentConfig(
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=4,
                output_dim=4,
                block_config=transition_config,
                latent_updates_per_answer_update=1,
                answer_update_count=2,
                initial_iterations=1,
                gradient_transition_count=2,
                iteration_increment=1,
                forward_calls_before_iteration_increment=4,
                smooth_iteration_growth_flag=True,
                initialization_standard_deviation=0.0,
            ),
            HierarchicalReasoningModelRecurrentConfig(
                recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
                recurrent_normalization=NormalizationOptions.LAYER_NORM,
                input_dim=4,
                output_dim=4,
                high_block_config=transition_config,
                low_block_config=transition_config,
                high_cycles=2,
                low_cycles=1,
                initial_iterations=1,
                gradient_transition_count=2,
                iteration_increment=1,
                forward_calls_before_iteration_increment=4,
                smooth_iteration_growth_flag=True,
                initialization_standard_deviation=0.0,
            ),
        )

        for recurrent_config in recurrent_configs:
            with self.subTest(config_type=type(recurrent_config).__name__):
                recurrent = recurrent_config.build()
                for _ in range(4):
                    recurrent(self.state())
                module = CaptureLightningModule(recurrent=recurrent)
                callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
                callback.on_fit_start(TrainerStub(), module)

                recurrent(self.state())

                expected_metrics = {
                    "actual_steps": 4.0,
                    "max_step_fraction": 1.0,
                    "settled_steps": 2.0,
                    "active_steps": 4.0,
                    "depth_transition_active": 1.0,
                    "depth_transition_weight": 0.5,
                }
                for metric_name, expected in expected_metrics.items():
                    torch.testing.assert_close(
                        torch.as_tensor(
                            module.logged_value(f"recurrent/recurrent/{metric_name}")
                        ),
                        torch.tensor(expected),
                    )
                self.assertEqual(
                    len(callback._observations[id(recurrent)].step_deltas),
                    4,
                )
                callback.on_fit_end(TrainerStub(), module)

    def test_tiny_recursive_model_uses_shared_recurrent_diagnostic_capability(self):
        recurrent = self.tiny_recursive_model()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(
            log_every_n_steps=1,
            log_per_step_scalars=True,
        )
        callback.on_fit_start(TrainerStub(), module)

        hidden = torch.zeros(2, 4, requires_grad=True)
        output = recurrent(LayerState(hidden=hidden))
        output.hidden.sum().backward()

        self.assertEqual(
            module.logged_value("recurrent/recurrent/actual_steps"),
            torch.tensor(6.0),
        )
        self.assertEqual(
            module.logged_value("recurrent/recurrent/max_step_fraction"),
            torch.tensor(1.0),
        )
        self.assertEqual(
            len(
                [
                    tag
                    for tag in module.logged_tags
                    if "/step_" in tag and tag.endswith("/hidden_delta_mean")
                ]
            ),
            6,
        )
        self.assertFalse(any("/gate/" in tag for tag in module.logged_tags))
        self.assertIsNotNone(hidden.grad)
        observation = callback._observations[id(recurrent)]
        self.assertEqual(len(observation.step_deltas), 6)
        for step_delta in observation.step_deltas:
            self.assertEqual(step_delta.dtype, torch.float32)
            self.assertFalse(step_delta.requires_grad)

        callback.on_fit_end(TrainerStub(), module)
        self.assertIsNone(recurrent.step.diagnostic_observer)

    def test_tiny_recursive_model_reports_gate_metrics_once_per_answer(self):
        recurrent = self.tiny_recursive_model(with_gate=True)
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        observation = callback._observations[id(recurrent)]
        self.assertEqual(len(observation.gate_values), recurrent.answer_update_count)
        self.assertIn("recurrent/recurrent/gate/open_mean", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)
        self.assertEqual(callback._observed_recurrent_layers, [])

    def test_hierarchical_reasoning_model_reports_every_low_and_high_clock_through_the_shared_capability(
        self,
    ):
        recurrent = self.hierarchical_reasoning_model()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(
            log_every_n_steps=1,
            log_per_step_scalars=True,
        )
        callback.on_fit_start(TrainerStub(), module)

        hidden = torch.zeros(2, 4, requires_grad=True)
        output = recurrent(LayerState(hidden=hidden))
        output.hidden.sum().backward()

        self.assertEqual(
            module.logged_value("recurrent/recurrent/actual_steps"),
            torch.tensor(6.0),
        )
        self.assertEqual(
            module.logged_value("recurrent/recurrent/max_step_fraction"),
            torch.tensor(1.0),
        )
        observation = callback._observations[id(recurrent)]
        self.assertEqual(len(observation.step_deltas), 6)
        self.assertTrue(
            all(
                delta.dtype == torch.float32 and not delta.requires_grad
                for delta in observation.step_deltas
            )
        )
        self.assertFalse(any("/gate/" in tag for tag in module.logged_tags))
        self.assertIsNotNone(hidden.grad)

        callback.on_fit_end(TrainerStub(), module)
        self.assertIsNone(recurrent.step.diagnostic_observer)

    def test_logs_expected_finite_scalars(self):
        recurrent = self.recurrent()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        expected_tags = {
            "recurrent/recurrent/actual_steps",
            "recurrent/recurrent/hidden_delta_mean",
            "recurrent/recurrent/hidden_delta_max",
            "recurrent/recurrent/hidden_delta_final",
            "recurrent/recurrent/convergence_ratio",
            "recurrent/recurrent/max_step_fraction",
            "recurrent/recurrent/settled_steps",
            "recurrent/recurrent/active_steps",
            "recurrent/recurrent/depth_transition_active",
            "recurrent/recurrent/depth_transition_weight",
            "recurrent/recurrent/gate/open_mean",
            "recurrent/recurrent/gate/open_fraction",
            "recurrent/recurrent/gate/saturation_fraction",
        }
        self.assertEqual(set(module.logged_tags), expected_tags)
        self.assertNotIn(
            "recurrent/recurrent/preserved_halted_hidden_fraction",
            module.logged_tags,
        )
        for tag in expected_tags:
            self.assertTrue(
                torch.isfinite(torch.as_tensor(module.logged_value(tag))).all(), tag
            )
        callback.on_fit_end(TrainerStub(), module)

    def test_logs_per_step_scalars_when_enabled(self):
        recurrent = self.recurrent()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(
            log_every_n_steps=1,
            log_per_step_scalars=True,
        )
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        step_tags = {
            f"recurrent/recurrent/step_{index}/hidden_delta_mean"
            for index in range(recurrent.max_steps)
        }
        self.assertTrue(step_tags.issubset(set(module.logged_tags)))
        for tag in step_tags:
            self.assertTrue(
                torch.isfinite(torch.as_tensor(module.logged_value(tag))).all(),
                tag,
            )
        callback.on_fit_end(TrainerStub(), module)

    def test_recurrent_gate_monitor_uses_selected_gate_transform(self):
        recurrent = self.recurrent(
            gate_option=LayerGateOptions.MULTIPLIER,
            gate_activation=ActivationOptions.TANH,
        )
        recurrent.pipeline.postprocessing.gate.model = ConstantGate(1.0)
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        expected = torch.tanh(torch.tensor(1.0))
        torch.testing.assert_close(
            torch.as_tensor(module.logged_value("recurrent/recurrent/gate/open_mean")),
            expected,
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_skips_missing_recurrent_gate_metrics(self):
        recurrent = self.recurrent(with_gate=False)
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        self.assertEqual(callback._hooks, [])
        self.assertIn("recurrent/recurrent/actual_steps", module.logged_tags)
        self.assertFalse(
            any(
                tag.startswith("recurrent/recurrent/gate/")
                for tag in module.logged_tags
            )
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_emits_histograms_and_images_when_experiment_supports_them(self):
        recurrent = self.recurrent()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        experiment = module.logger.experiment
        self.assertTrue(
            any(
                tag == "recurrent/recurrent/histogram/hidden_delta"
                for tag, _, _ in experiment.histograms
            )
        )
        self.assertTrue(
            any(
                tag == "recurrent/recurrent/heatmap/hidden_delta_by_step"
                for tag, _, _, _ in experiment.images
            )
        )
        callback.on_fit_end(TrainerStub(), module)

    def test_skips_visual_summaries_without_experiment(self):
        recurrent = self.recurrent()
        module = NoExperimentLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)
        callback.on_fit_start(TrainerStub(), module)

        recurrent(self.state())

        self.assertIn("recurrent/recurrent/actual_steps", module.logged_tags)
        callback.on_fit_end(TrainerStub(), module)

    def test_delta_history_is_bounded_and_detached(self):
        recurrent = self.recurrent()
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(
            log_every_n_steps=1,
            history_size=2,
        )
        callback.on_fit_start(TrainerStub(), module)

        for global_step in range(3):
            module.global_step = global_step
            recurrent(self.state())

        history = callback._delta_history["recurrent"]
        self.assertEqual(len(history), 2)
        for tensor in history.tensors:
            self.assertEqual(tensor.device.type, "cpu")
            self.assertFalse(tensor.requires_grad)
        callback.on_fit_end(TrainerStub(), module)

    def test_restores_wrappers_and_clears_state_on_fit_end(self):
        recurrent = self.recurrent()
        original_forward = recurrent.forward
        module = CaptureLightningModule(recurrent=recurrent)
        callback = RecurrentLayerMonitorCallback(log_every_n_steps=1)

        callback.on_fit_start(TrainerStub(), module)
        self.assertIsNot(recurrent.forward, original_forward)
        self.assertIsNotNone(recurrent.step.diagnostic_observer)

        callback.on_fit_end(TrainerStub(), module)

        self.assertTrue(same_bound_method(recurrent.forward, original_forward))
        self.assertEqual(callback._wrapped_methods, [])
        self.assertEqual(callback._observations, {})
        self.assertEqual(callback._observed_recurrent_layers, [])
        self.assertIsNone(recurrent.step.diagnostic_observer)


if __name__ == "__main__":
    unittest.main()
