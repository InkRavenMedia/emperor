import unittest
from dataclasses import replace

import torch

from emperor.neuron import NeuronClusterConfig
from emperor.neuron._monitoring.diagnostics import NeuronDiagnostics
from unit.test_neuron import NeuronTestCase


class TestNeuronMonitoringDiagnostics(NeuronTestCase):
    def entry_trace(self, inputs, top_k=1):
        cluster = (
            NeuronClusterConfig(
                x_axis_total_neurons=2,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                max_steps=1,
                neuron_config=self.full_sampler_neuron_config(),
                entry_sampler_config=self.sampler_config(num_experts=2, top_k=top_k),
            )
            .build()
            .eval()
        )
        entry_layer = cluster.entry_sampler.router.model.layers[0].model
        with torch.no_grad():
            entry_layer.weight_params.zero_()
            entry_layer.bias_params.zero_()
            entry_layer.weight_params[0] = torch.tensor([1.0, -1.0])
        _, _, trace = cluster(inputs, return_trace=True)
        return trace

    def test_balanced_top_one_destinations_have_log_two_entropy_and_zero_variation(
        self,
    ):
        trace = self.entry_trace(
            torch.tensor([[2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]])
        )
        self.assertFalse(
            torch.equal(
                trace.entry_selected_coordinates[0], trace.entry_selected_coordinates[1]
            )
        )
        metrics = NeuronDiagnostics.calculate_entry_routing(trace)
        torch.testing.assert_close(metrics.mean_entropy, torch.zeros(()))
        torch.testing.assert_close(metrics.marginal_entropy, torch.tensor(2.0).log())
        torch.testing.assert_close(metrics.coefficient_of_variation, torch.zeros(()))

    def test_single_entry_routing_has_zero_finite_variation(self) -> None:
        cluster = (
            NeuronClusterConfig(
                x_axis_total_neurons=1,
                y_axis_total_neurons=1,
                z_axis_total_neurons=1,
                max_steps=1,
                neuron_config=self.full_sampler_neuron_config(),
            )
            .build()
            .eval()
        )
        _, _, trace = cluster(torch.ones(2, self.input_dim), return_trace=True)

        metrics = NeuronDiagnostics.calculate_entry_routing(trace)

        self.assertIsNotNone(metrics)
        self.assertEqual(float(metrics.coefficient_of_variation), 0.0)
        self.assertTrue(torch.isfinite(metrics.coefficient_of_variation))

    def test_collapsed_top_one_retains_unused_destination_bin(self):
        trace = self.entry_trace(
            torch.tensor([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])
        )
        metrics = NeuronDiagnostics.calculate_entry_routing(trace)
        torch.testing.assert_close(metrics.marginal_entropy, torch.zeros(()))
        torch.testing.assert_close(metrics.coefficient_of_variation, torch.ones(()))

    def test_top_k_metrics_follow_destinations_when_selection_order_changes(self):
        trace = self.entry_trace(
            torch.tensor([[2.0, 0.0, 0.0, 0.0], [-2.0, 0.0, 0.0, 0.0]]), top_k=2
        )
        metrics = NeuronDiagnostics.calculate_entry_routing(trace)
        torch.testing.assert_close(metrics.marginal_entropy, torch.tensor(2.0).log())
        torch.testing.assert_close(metrics.coefficient_of_variation, torch.zeros(()))
        normalized = trace.entry_probabilities / trace.entry_probabilities.sum(
            -1, keepdim=True
        )
        expected_entropy = -(normalized * normalized.log()).sum(-1).mean()
        torch.testing.assert_close(metrics.mean_entropy, expected_entropy)
        reordered = replace(
            trace,
            entry_probabilities=trace.entry_probabilities.flip(-1),
            entry_selected_coordinates=trace.entry_selected_coordinates.flip(-2),
        )
        reordered_metrics = NeuronDiagnostics.calculate_entry_routing(reordered)
        for name in metrics.__dataclass_fields__:
            torch.testing.assert_close(
                getattr(metrics, name), getattr(reordered_metrics, name)
            )

    def test_repeated_destinations_accumulate_and_zero_mass_stays_finite(self):
        trace = self.entry_trace(torch.ones(2, self.input_dim), top_k=2)
        repeated = replace(
            trace, entry_selected_coordinates=trace.entry_coordinates[0].expand(2, 2, 3)
        )
        metrics = NeuronDiagnostics.calculate_entry_routing(repeated)
        torch.testing.assert_close(metrics.marginal_entropy, torch.zeros(()))
        torch.testing.assert_close(metrics.coefficient_of_variation, torch.ones(()))
        zero_mass = replace(
            trace, entry_probabilities=torch.zeros_like(trace.entry_probabilities)
        )
        zero_metrics = NeuronDiagnostics.calculate_entry_routing(zero_mass)
        for name in zero_metrics.__dataclass_fields__:
            torch.testing.assert_close(getattr(zero_metrics, name), torch.zeros(()))

    def test_empty_observations_have_no_entry_metrics(self):
        trace = self.entry_trace(torch.empty(0, self.input_dim))
        self.assertIsNone(NeuronDiagnostics.calculate_entry_routing(trace))

    def test_bad_gates_in_one_row_cannot_contaminate_entry_statistics(self):
        trace = self.entry_trace(torch.ones(2, self.input_dim), top_k=2)
        for invalid in (-0.25, float("inf"), -float("inf"), float("nan")):
            with self.subTest(invalid=invalid):
                gates = torch.tensor([[1.0, 0.5], [1.0, invalid]])
                observation = replace(trace, entry_probabilities=gates)
                self.assertIsNone(
                    NeuronDiagnostics.calculate_entry_routing(observation)
                )

    def test_entry_entropy_of_equal_gates_is_independent_of_scale(self):
        trace = self.entry_trace(torch.ones(2, self.input_dim), top_k=2)
        for dtype in (torch.float32, torch.float64):
            limits = torch.finfo(dtype)
            for value in (limits.tiny, limits.max):
                with self.subTest(dtype=dtype, value=value):
                    observation = replace(
                        trace,
                        entry_probabilities=torch.full((2, 2), value, dtype=dtype),
                    )
                    metrics = NeuronDiagnostics.calculate_entry_routing(observation)
                    torch.testing.assert_close(
                        metrics.mean_entropy, torch.tensor(2.0).log()
                    )
                    torch.testing.assert_close(
                        metrics.marginal_entropy, torch.tensor(2.0).log()
                    )
                    torch.testing.assert_close(
                        metrics.coefficient_of_variation, torch.zeros(())
                    )

    def test_sparse_destinations_keep_all_three_coordinates_at_integer_limits(self):
        trace = self.entry_trace(torch.ones(64, self.input_dim), top_k=2)
        limits = torch.iinfo(torch.int64)
        max_offset = 2**21 - 1
        for low, high in (
            (limits.min, limits.max),
            (limits.min, limits.min + max_offset),
            (limits.max - max_offset, limits.max),
        ):
            with self.subTest(low=low, high=high):
                entries = torch.tensor(
                    [[low, high, low], [high, high, high], [low, high, high]]
                )
                selected = entries[torch.tensor([[0, 1], [0, 2]]).repeat(32, 1)]
                sample = replace(
                    trace,
                    entry_coordinates=entries,
                    entry_selected_coordinates=selected,
                    entry_probabilities=torch.ones_like(trace.entry_probabilities),
                    steps=[],
                )
                entry = NeuronDiagnostics.calculate_entry_routing(sample)
                torch.testing.assert_close(
                    entry.marginal_entropy, 1.5 * torch.tensor(2.0).log()
                )
                route = NeuronDiagnostics.calculate_route(sample)
                torch.testing.assert_close(route.active_neuron_count, torch.tensor(3.0))
                torch.testing.assert_close(
                    NeuronDiagnostics.neuron_utilization(sample, 3, 10),
                    torch.zeros(3, 10),
                )


if __name__ == "__main__":
    unittest.main()
