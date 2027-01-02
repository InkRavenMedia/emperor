"""Monitoring contracts measured on real tensor and sequence forwards."""

from dataclasses import replace
from math import isfinite
from typing import cast
from unittest.mock import Mock, patch

import pytest
import torch
from lightning import LightningModule, Trainer
from torch import nn

from emperor.neuron import (
    NeuronCluster,
    NeuronClusterConfig,
    NeuronClusterMonitorCallback,
    NeuronSequenceRoutingOptions,
)
from emperor.neuron._monitoring.diagnostics import NeuronDiagnostics
from emperor.sampler import CentroidRouterConfig
from emperor.transformer import TransformerEncoderLayerState
from unit.test_neuron import NeuronTestCase, ScriptedSampler
from unit.test_neuron_cluster_monitor import FakeExperiment, FakeLightningModule
from unit.test_neuron_winner_route_act import _cluster, _Departures, _Scores
from unit.test_transformer import encoder_stack


class TestNeuronMonitorIntegrity(NeuronTestCase):
    def attach(self, cluster: NeuronCluster) -> None:
        self.experiment = FakeExperiment()
        self.module = FakeLightningModule(cluster, experiment=self.experiment)
        self.host = cast(LightningModule, self.module)
        self.trainer = Mock(spec=Trainer)
        self.monitor = NeuronClusterMonitorCallback(log_every_n_steps=1)
        self.monitor.on_fit_start(self.trainer, self.host)
        self.addCleanup(self.monitor.on_fit_end, self.trainer, self.host)

    def emit(self) -> dict[str, float]:
        self.module.global_step += 1
        self.monitor.on_train_batch_end(self.trainer, self.host, None, None, 0)
        values = self.module.logged_scalars
        return {
            key.removeprefix("neuron_cluster/cluster/"): float(value)
            for key, value in values
        }

    def cluster(
        self, mode: NeuronSequenceRoutingOptions | None = None
    ) -> NeuronCluster:
        model = (
            encoder_stack(embedding_dim=self.input_dim, num_layers=1) if mode else None
        )
        config = NeuronClusterConfig(
            x_axis_total_neurons=1,
            y_axis_total_neurons=1,
            z_axis_total_neurons=1,
            max_steps=1,
            sequence_routing_mode=mode,
            neuron_config=self.full_sampler_neuron_config(model_config=model),
        )
        return NeuronCluster(config)

    def test_train_start_uses_the_restored_step_as_the_emission_baseline(self):
        cluster = self.cluster()
        self.attach(cluster)
        self.module.global_step = 21
        self.monitor.on_train_start(self.trainer, self.host)
        self.monitor.on_train_batch_end(self.trainer, self.host, None, None, 0)
        self.assertEqual(self.module.logged_scalars, [])
        cluster(torch.ones(2, self.input_dim))
        self.assertIn("route/depth_mean", self.emit())
        self.assertEqual(self.experiment.histograms[0][2], 22)

    def test_token_act_counts_mixed_exits_once_and_keeps_cls_depth_separate(self):
        cluster = _cluster(token=True)
        first, second = cluster.cluster.values()
        # Two images finish CLS and later force or escape the last patch.
        # The third finishes at threshold and the fourth is entirely padding.
        real = (1, 2, 0.75)
        _Departures(first, [real] * 3, [real] * 3, [real, (0, 2, 0.75)])
        _Departures(second)
        padding = torch.tensor(
            [
                [False, True, False],
                [False, False, True],
                [True, False, True],
                [True, True, True],
            ]
        )
        self.attach(cluster)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _Scores(
                monkeypatch,
                first,
                [0.6, 0.2, 0.6, 0.2, 0.6],
                [0.45, 0.3, 0.45, 0.3, 0.45],
            )
            _, trace = cluster(
                TransformerEncoderLayerState(
                    torch.ones(4, 3, 4, dtype=torch.float64), key_padding_mask=padding
                ),
                return_trace=True,
            )
        trace.validate_token_act()
        self.assertIsNone(trace.entry_gate_scored_mask)
        torch.testing.assert_close(trace.token_valid_mask, ~padding)
        self.assertEqual(
            trace.token_depth.tolist(),
            [[3, 0, 4], [3, 4, 0], [0, 3, 0], [0, 0, 0]],
        )
        second_visit, third, cap = (s.token_act for s in trace.steps)
        self.assertEqual(second_visit.gate_scored_count.tolist(), [2, 2, 1, 0])
        self.assertEqual(third.threshold_halt_count.tolist(), [1, 1, 1, 0])
        self.assertEqual(third.threshold_with_prior_mass_count.tolist(), [1, 1, 1, 0])
        self.assertEqual(cap.live_count.tolist(), [1, 1, 0, 0])
        self.assertEqual(cap.forced_halt_count.tolist(), [1, 0, 0, 0])
        self.assertEqual(cap.escaped_count.tolist(), [0, 1, 0, 0])

        # A trace consumer cannot corrupt the monitor's private snapshot.
        cap.escaped_mask[1, 0] = True
        with self.assertRaisesRegex(ValueError, "exactly once"):
            trace.validate_token_act()
        metrics = self.emit()
        self.assertNotIn("route/gate_scored_count", metrics)
        for name, count in {
            "token_valid": 5,
            "token_live": 17,
            "token_gate_scored": 10,
            "token_ever_scored": 5,
            "token_contributing_score": 5,
            "token_threshold_halt": 3,
            "token_threshold_with_prior_mass": 3,
            "token_forced_halt": 1,
            "token_escaped": 1,
            "cls_valid": 2,
            "image_valid": 3,
            "image_ever_scored": 3,
            "image_mixed": 2,
            "image_threshold_halt": 1,
            "image_forced_halt": 1,
            "image_winner_escape": 1,
            "image_escaped_before_score": 0,
        }.items():
            self.assertEqual(metrics[f"route/{name}_count"], count, name)
        self.assertAlmostEqual(metrics["route/token_depth_mean"], 17 / 5, places=6)
        self.assertEqual(metrics["route/token_depth_max"], 4)
        self.assertEqual(metrics["route/cls_depth_mean"], 3)
        self.assertAlmostEqual(metrics["route/depth_mean"], 11 / 3, places=6)

    def test_threshold_on_first_score_has_no_prior_mass(self):
        cluster = _cluster(token=True, minimum=1)
        first, _ = cluster.cluster.values()
        self.attach(cluster)
        with pytest.MonkeyPatch.context() as monkeypatch:
            _Scores(monkeypatch, first, [0.9999])
            _, trace = cluster(
                TransformerEncoderLayerState(torch.ones(1, 1, 4, dtype=torch.float64)),
                return_trace=True,
            )
        self.assertFalse(trace.steps)
        metrics = self.emit()
        self.assertEqual(metrics["route/token_threshold_halt_count"], 1)
        self.assertEqual(metrics["route/token_threshold_with_prior_mass_count"], 0)
        trace.entry_token_act.threshold_with_prior_mass_mask.fill_(True)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            trace.validate_token_act()

    def test_scored_position_with_zero_sigmoid_mass_is_not_a_prior_contributor(self):
        cluster = _cluster(token=True, minimum=1)
        first, _ = cluster.cluster.values()
        _Departures(first, [(1, 2, 0.75)])
        self.attach(cluster)
        # A finite logit can underflow to a zero sigmoid. Both tokens cross
        # on their second score, but only the second spent mass previously.
        with pytest.MonkeyPatch.context() as monkeypatch:
            scores = _Scores(monkeypatch, first, [0.5, 0.5], [0.9999, 0.9999])
            with torch.no_grad():
                scores.logits[0][0] = -1000
            cluster(
                TransformerEncoderLayerState(torch.ones(1, 2, 4, dtype=torch.float64))
            )
        metrics = self.emit()
        self.assertEqual(metrics["route/token_gate_scored_count"], 4)
        self.assertEqual(metrics["route/token_threshold_halt_count"], 2)
        self.assertEqual(metrics["route/token_threshold_with_prior_mass_count"], 1)

    def test_token_act_separates_sparse_escape_before_scoring_from_halting(self):
        cluster = _cluster(token=True)
        first, _ = cluster.cluster.values()
        _Departures(first, [(0, 2, 0.75)])
        self.attach(cluster)
        cluster(TransformerEncoderLayerState(torch.ones(1, 3, 4, dtype=torch.float64)))
        metrics = self.emit()
        self.assertEqual(metrics["route/image_escaped_before_score_count"], 1)
        self.assertEqual(metrics["route/token_escaped_count"], 3)
        self.assertEqual(metrics["route/token_gate_scored_count"], 0)
        self.assertEqual(metrics["route/token_threshold_halt_count"], 0)
        self.assertEqual(metrics["route/token_forced_halt_count"], 0)
        self.assertEqual(metrics["route/token_depth_mean"], 2)

    def test_empty_token_act_has_no_terminal_events_or_nonfinite_metrics(self):
        cluster = _cluster(token=True)
        self.attach(cluster)
        for batch in (0, 2):
            _, trace = cluster(
                TransformerEncoderLayerState(
                    torch.ones(batch, 3, 4, dtype=torch.float64),
                    key_padding_mask=torch.ones(batch, 3, dtype=torch.bool),
                ),
                return_trace=True,
            )
            trace.validate_token_act()
            self.assertFalse(trace.steps)
            self.assertEqual(trace.token_depth.shape, (batch, 3))
            self.assertFalse(trace.token_depth.any())
            self.module.logged_scalars.clear()
            metrics = self.emit()
            self.assertNotIn("route/depth_mean", metrics)
            self.assertEqual(metrics["route/token_valid_count"], 0)
            self.assertTrue(
                all(v == 0 for k, v in metrics.items() if k.startswith("route/"))
            )
            trace.entry_token_act = replace(
                trace.entry_token_act, live_mask=torch.ones(batch, 2, dtype=torch.bool)
            )
            with self.assertRaisesRegex(ValueError, "aligned Boolean"):
                trace.validate_token_act()

    def test_nested_growth_and_pruning_update_monitors_before_emission(self):
        state = TransformerEncoderLayerState(torch.ones(1, 3, 4))
        for width in (1, 2):
            for growing in (True, False):
                with self.subTest(width=width, growing=growing):
                    inner = NeuronClusterConfig(
                        x_axis_total_neurons=1,
                        y_axis_total_neurons=1,
                        z_axis_total_neurons=1,
                        max_steps=1,
                        beam_width=width,
                        sequence_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
                        neuron_config=self.full_sampler_neuron_config(
                            model_config=encoder_stack(embedding_dim=4, num_layers=1)
                        ),
                    )
                    outer = replace(
                        inner,
                        z_axis_total_neurons=2,
                        initial_z_axis_total_neurons=1 if growing else 2,
                        growth_threshold=1 if growing else None,
                        pruning_threshold=None if growing else 1,
                        neuron_config=self.full_sampler_neuron_config(
                            model_config=inner
                        ),
                    ).build()
                    first = outer.cluster["neuron_1_1_1"]
                    slot = self.terminal_connection_index(
                        first.terminal, (1, 1, 2 if growing else 1)
                    )
                    first.terminal.sampler = ScriptedSampler([slot], [1.0])
                    self.attach(outer)
                    if not growing:
                        retired = outer.cluster["neuron_1_1_2"].nucleus.model
                    survivor = first.nucleus.model
                    wrapper = vars(survivor).get("forward")
                    prefix = "neuron_cluster.cluster.neuron_1_1_"
                    original = prefix + "1.nucleus.model"
                    changed = prefix + "2.nucleus.model"
                    history = self.monitor._survival_history[original]
                    outer(state)
                    values = self.emit()
                    event = "growth" if growing else "pruning"
                    self.assertEqual(values[f"{event}/events"], 1)
                    self.assertEqual(
                        changed + "/cluster/neuron_count" in values, growing
                    )
                    if not growing:
                        self.assertNotIn("forward", vars(retired))
                        self.assertNotIn(self.monitor._OWNER_ATTRIBUTE, vars(retired))
                        self.assertNotIn(changed, self.monitor._survival_history)
                    self.module.logged_scalars.clear()
                    outer(state)
                    with patch.object(
                        self.module, "named_modules", side_effect=AssertionError
                    ):
                        values = self.emit()
                    self.assertEqual(
                        changed + "/cluster/route/depth_mean" in values,
                        growing and width == 1,
                    )
                    self.assertIs(self.monitor._survival_history[original], history)
                    self.assertEqual(len(history), 2 if width == 1 else 0)
                    self.assertIs(vars(survivor).get("forward"), wrapper)
                    self.monitor.on_fit_end(self.trainer, self.host)
                    for site in outer.cluster.values():
                        self.assertNotIn("forward", vars(site.nucleus.model))

    def test_halted_tensor_rows_stop_adding_depth_while_a_peer_continues(self):
        cluster = (
            NeuronClusterConfig(
                x_axis_total_neurons=1,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                max_steps=3,
                neuron_config=self.full_sampler_neuron_config(),
                halting_config=self.halting_config(threshold=0.9),
            )
            .build()
            .eval()
        )
        cluster.entry_sampler = ScriptedSampler([0], [1.0])
        (site,) = cluster.cluster.values()
        center = self.terminal_connection_index(site.terminal, (1, 1, 1))
        site.terminal.sampler = ScriptedSampler([center], [1.0])
        gate = cluster.halting_model.halting_gate_model.layers[0].model.weight_params
        with torch.no_grad():
            gate.zero_()
            gate[:, 1] = 4
        visits = []

        def count_visits(module, args):
            visits.append(args[0][:, 0].tolist())

        hook = site.nucleus.register_forward_pre_hook(count_visits)
        self.addCleanup(hook.remove)
        inputs = torch.tensor([1.0, 0.0625, -1.0])[:, None].expand(-1, 4)
        single_outputs = []
        for row, depth in zip(inputs, (1, 2, 4), strict=True):
            visits.clear()
            value, _, trace = cluster(row[None], return_trace=True)
            self.assertEqual(len(visits), depth)
            self.assertEqual(
                NeuronDiagnostics.calculate_route(trace).route_depth.item(), depth
            )
            single_outputs.append(value)
        visits.clear()
        self.attach(cluster)
        output, _, trace = cluster(inputs, return_trace=True)
        self.assertEqual(visits, [[1.0, 0.0625, -1.0], [0.0625, -1.0], [-1.0], [-1.0]])
        torch.testing.assert_close(output, torch.cat(single_outputs))
        self.assertEqual(trace.entry_halt_mask.tolist(), [True, False, False])
        self.assertEqual(
            [step.active_mask.tolist() for step in trace.steps],
            [[False, True, True], [False, False, True], [False, False, True]],
        )
        route = NeuronDiagnostics.calculate_route(trace)
        torch.testing.assert_close(route.route_depth, torch.tensor([1.0, 2.0, 4.0]))
        torch.testing.assert_close(
            route.survival, torch.tensor([1.0, 2 / 3, 1 / 3, 1 / 3])
        )
        metrics = self.emit()
        self.assertAlmostEqual(metrics["route/depth_mean"], 7 / 3, places=6)
        self.assertEqual(metrics["route/depth_max"], 4.0)
        self.monitor.on_fit_end(self.trainer, self.host)
        without_trace, _ = cluster(inputs)
        torch.testing.assert_close(output, without_trace, rtol=0, atol=0)

        edge = self.terminal_connection_index(site.terminal, (0, 1, 1))
        site.terminal.sampler = ScriptedSampler([edge], [1.0])
        visits.clear()
        _, _, escaped = cluster(inputs, return_trace=True)
        self.assertEqual(visits, [[1.0, 0.0625, -1.0]])
        self.assertEqual(
            escaped.steps[0].escape_mask[:, 0].tolist(), [False, True, True]
        )
        self.assertFalse(escaped.steps[0].active_mask.any())

    def test_signed_centroid_entry_omits_only_probability_metrics(self):
        sampler = self.sampler_config(
            num_experts=2,
            top_k=2,
            router_config=CentroidRouterConfig(
                input_dim=4, num_experts=2, noisy_topk_flag=False
            ),
        )
        cluster = (
            NeuronClusterConfig(
                x_axis_total_neurons=2,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                max_steps=1,
                neuron_config=self.full_sampler_neuron_config(),
                entry_sampler_config=sampler,
            )
            .build()
            .eval()
        )
        direction = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        centroids = cluster.entry_sampler.router.state.centroids
        centroids.copy_(torch.cat((direction, -direction)))
        self.attach(cluster)
        _, _, trace = cluster(direction, return_trace=True)
        torch.testing.assert_close(
            trace.entry_probabilities, torch.tensor([[1.0, -1.0]])
        )
        metrics = self.emit()
        self.assertFalse(any(key.startswith("entry/") for key in metrics))
        self.assertEqual(metrics["route/active_neuron_count"], 2.0)
        self.assertTrue(all(isfinite(value) for value in metrics.values()))
        self.assertEqual(len(self.experiment.images), 2)
        centroids[1].copy_(direction[0])
        cluster(direction)
        self.assertAlmostEqual(
            self.emit()["entry/routing_entropy"], torch.tensor(2.0).log().item()
        )

    def test_empty_batch_skips_undefined_statistics_and_leaves_next_capture_intact(
        self,
    ):
        cluster = self.cluster()
        self.attach(cluster)
        cluster(torch.empty(0, self.input_dim))
        metrics = self.emit()

        self.assertEqual(metrics["neuron_count"], 1)
        self.assertTrue(all(isfinite(value) for value in metrics.values()))
        self.assertFalse(any(key.startswith(("entry/", "route/")) for key in metrics))
        self.assertEqual(self.experiment.histograms, [])
        self.assertEqual(self.experiment.images, [])
        cluster(torch.ones(2, self.input_dim))
        self.assertIn("route/depth_max", self.emit())

    def test_skip_utilization_work_without_an_eligible_image_writer(self):
        cluster = self.cluster()
        self.attach(cluster)
        self.monitor._emission_policy.media_every_n_steps = 2
        with patch.object(NeuronDiagnostics, "neuron_utilization") as utilization:
            cluster(torch.ones(2, self.input_dim))
            self.assertIn("route/depth_mean", self.emit())
            self.module.logger.experiment = object()
            cluster(torch.ones(2, self.input_dim))
            self.assertIn("route/depth_mean", self.emit())
            utilization.assert_not_called()
        self.module.logger.experiment = self.experiment
        self.monitor._emission_policy.media_every_n_steps = 1
        cluster(torch.ones(2, self.input_dim))
        self.emit()
        self.assertEqual(len(self.experiment.images), 2)

    def test_sequence_loss_logs_only_the_contribution_and_preserves_returned_total(
        self,
    ):
        def contribute_loss(
            module: nn.Module,
            inputs: tuple[object, ...],
            output: TransformerEncoderLayerState,
        ) -> TransformerEncoderLayerState:
            loss = (
                output.loss if output.loss is not None else output.hidden.new_zeros(())
            )
            return replace(output, loss=loss + 3)

        for mode in (
            NeuronSequenceRoutingOptions.SEQUENTIAL,
            NeuronSequenceRoutingOptions.LEARNED,
        ):
            with self.subTest(mode=mode):
                cluster = self.cluster(mode)
                self.attach(cluster)
                incoming = torch.tensor(37.0, requires_grad=True)
                state = TransformerEncoderLayerState(
                    hidden=torch.ones(2, 3, self.input_dim), loss=incoming
                )
                if mode == NeuronSequenceRoutingOptions.SEQUENTIAL:
                    neuron = next(iter(cluster.cluster.values()))
                    hook = neuron.nucleus.register_forward_hook(contribute_loss)
                    self.addCleanup(hook.remove)
                result = cluster(state)
                contribution = (
                    3.0 if mode == NeuronSequenceRoutingOptions.SEQUENTIAL else 0.0
                )
                self.assertEqual(result.loss.item(), 37.0 + contribution)
                self.assertTrue(result.loss.requires_grad)
                metrics = self.emit()
                self.assertEqual(metrics["loss/auxiliary_loss"], contribution)
                if mode == NeuronSequenceRoutingOptions.SEQUENTIAL:
                    self.assertEqual(metrics["route/active_neuron_count"], 1.0)
                    self.assertEqual(metrics["route/depth_mean"], 0.0)

    def test_failed_capture_discards_the_prior_sample_and_releases_the_observer(self):
        cluster = self.cluster()
        original = cluster.forward
        self.attach(cluster)
        with self.assertRaisesRegex(TypeError, "NeuronCluster input"):
            cluster(object())
        cluster(torch.ones(2, self.input_dim))
        with self.assertRaises(ValueError) as failure:
            cluster(torch.ones(2, self.input_dim + 1))
        self.assertNotIn("route/depth_mean", self.emit())
        self.monitor.on_exception(self.trainer, self.host, failure.exception)
        self.assertEqual(cluster.forward, original)
        self.attach(cluster)
        cluster(torch.ones(2, self.input_dim))
        self.assertIn("route/depth_mean", self.emit())

    def test_explicit_trace_and_returned_loss_do_not_alias_pending_metrics(self):
        cluster = self.cluster()
        self.attach(cluster)
        _, loss, trace = cluster(torch.ones(2, self.input_dim), return_trace=True)
        expected_loss = float(loss.detach())
        depth = trace.entry_active_mask.float()
        for step in trace.steps:
            depth += step.active_mask.float()
        expected_depth = float(depth.mean())

        loss.detach().fill_(101.0)
        trace.entry_active_mask.logical_not_()
        trace.entry_selected_coordinates.zero_()
        metrics = self.emit()
        self.assertEqual(metrics["loss/auxiliary_loss"], expected_loss)
        self.assertEqual(metrics["route/depth_mean"], expected_depth)
