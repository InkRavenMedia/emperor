import unittest
from types import SimpleNamespace

import torch

from emperor.attention._monitoring.diagnostics import (
    AttentionDiagnostics,
    AttentionMonitorAdapter,
    AttentionObservation,
)
from emperor.attention._runtime import MultiHeadAttentionInputs


class TestAttentionDiagnosticsFastContracts(unittest.TestCase):
    def diagnostics(self) -> AttentionDiagnostics:
        return AttentionDiagnostics()

    def test_rank_four_weights_never_use_the_flattened_rank_three_path(self):
        adapter = AttentionMonitorAdapter()

        canonical = adapter.canonicalize(
            torch.ones(4, 3, 1, 2),
            num_heads=2,
        )

        self.assertIsNone(canonical)

    def test_approximation_receives_the_merged_attention_mask(self):
        merged_attention_mask = object()
        processor_inputs = MultiHeadAttentionInputs(
            query=object(),
            key=object(),
            value=object(),
            merged_attention_mask=merged_attention_mask,
        )
        approximation_calls = []
        diagnostics = self.diagnostics()
        diagnostics.approximate_attention_weights = lambda inputs: (
            approximation_calls.append(inputs)
        )
        diagnostics.mask_coverage = lambda _mask: torch.zeros(())

        metrics = diagnostics.calculate(
            AttentionObservation(
                processor_inputs=processor_inputs,
            ),
            num_heads=1,
            configured_dropout_probability=0.0,
        )

        self.assertEqual(
            approximation_calls,
            [processor_inputs],
        )
        self.assertIsNone(metrics.weight_source)

    def test_single_weight_continues_past_the_empty_weight_guard(self):
        class SingleWeightBranchReached(Exception):
            pass

        class SingleWeightProbe:
            @staticmethod
            def numel():
                return 1

            @staticmethod
            def sum(*, dim, keepdim):
                raise SingleWeightBranchReached((dim, keepdim))

        monitor_adapter = SimpleNamespace(
            canonicalize=lambda _weights, _heads: SingleWeightProbe()
        )

        with self.assertRaises(SingleWeightBranchReached):
            self.diagnostics().per_head_statistics(
                object(),
                num_heads=1,
                monitor_adapter=monitor_adapter,
            )

    def test_projection_norm_uses_the_last_dimension(self):
        expected = object()

        class ProjectionProbe:
            def detach(self):
                return self

            def float(self):
                return self

            def norm(self, *, dim):
                if dim != -1:
                    raise AssertionError(f"expected dim=-1, received {dim!r}")
                return SimpleNamespace(mean=lambda: expected)

        projected_inputs = MultiHeadAttentionInputs(
            query=ProjectionProbe(),
            key=object(),
            value=object(),
        )
        projection_norm = AttentionDiagnostics._AttentionDiagnostics__projection_norm

        actual = projection_norm(projected_inputs, "query")

        self.assertIs(actual, expected)


if __name__ == "__main__":
    unittest.main()
