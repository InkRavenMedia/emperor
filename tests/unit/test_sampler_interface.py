import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from lightning import LightningModule

from emperor.linears import LinearLayerConfig
from emperor.sampler import (
    BranchRouterConfig,
    CentroidRouterConfig,
    DecayBalanceConfig,
    ExactBalanceConfig,
    GatedBalanceConfig,
    HistogramBalanceConfig,
    IntegralBalanceConfig,
    PriceSelectionConfig,
    RouterConfig,
    SamplerConfig,
    SamplerModel,
    SamplerMonitorCallback,
    SignBalanceConfig,
    SinkhornSelectionConfig,
)
from support.sampler import sampler_config

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_EXPORTS = (
    "RouterConfig",
    "SamplerConfig",
    "RouterModel",
    "SamplerModel",
    "TokenSamplerConfig",
    "TokenSamplerModel",
    "TokenSamplingResult",
    "SamplerMonitorCallback",
    "SwitchLoss",
    "PriceSelectionConfig",
    "SinkhornSelectionConfig",
    "RoutingBatch",
    "IntegralBalanceConfig",
    "GatedBalanceConfig",
    "DecayBalanceConfig",
    "HistogramBalanceConfig",
    "ExactBalanceConfig",
    "SignBalanceConfig",
    "BranchRouterConfig",
    "CentroidRouterConfig",
)

EXPECTED_OWNERS = {
    "RouterConfig": "emperor.sampler._config",
    "SamplerConfig": "emperor.sampler._config",
    "RouterModel": "emperor.sampler._router",
    "SamplerModel": "emperor.sampler._sampler",
    "TokenSamplerConfig": "emperor.sampler._token_config",
    "TokenSamplerModel": "emperor.sampler._token_sampler",
    "TokenSamplingResult": "emperor.sampler._token_sampler",
    "SamplerMonitorCallback": "emperor.sampler._monitoring",
    "SwitchLoss": "emperor.sampler._selection.losses",
    "PriceSelectionConfig": "emperor.sampler._selection.price",
    "SinkhornSelectionConfig": "emperor.sampler._selection.sinkhorn",
    "RoutingBatch": "emperor.sampler._balancing.base",
    "IntegralBalanceConfig": "emperor.sampler._balancing.variants.integral",
    "GatedBalanceConfig": "emperor.sampler._balancing.variants.gated",
    "DecayBalanceConfig": "emperor.sampler._balancing.variants.decay",
    "HistogramBalanceConfig": "emperor.sampler._balancing.variants.histogram",
    "ExactBalanceConfig": "emperor.sampler._balancing.variants.exact",
    "SignBalanceConfig": "emperor.sampler._balancing.variants.sign",
    "BranchRouterConfig": "emperor.sampler._config",
    "CentroidRouterConfig": "emperor.sampler._config",
}

ROUTER_FIELDS = (
    "input_dim",
    "num_experts",
    "noisy_topk_flag",
    "model_config",
    "output_dim",
)

SAMPLER_FIELDS = (
    "top_k",
    "threshold",
    "filter_above_threshold",
    "num_topk_samples",
    "normalize_probabilities_flag",
    "noisy_topk_flag",
    "num_experts",
    "coefficient_of_variation_loss_weight",
    "switch_loss_weight",
    "zero_centred_loss_weight",
    "mutual_information_loss_weight",
    "router_config",
    "selection_config",
    "balancing_config",
)


class SamplerPublicInterfaceTests(unittest.TestCase):
    def test_routing_interface_returns_only_sampler_probabilities(self) -> None:
        self.assertTrue(hasattr(SamplerModel, "sample_probabilities_and_indices"))
        self.assertFalse(
            hasattr(SamplerModel, "sample_probabilities_log_scores_and_indices")
        )
        self.assertFalse(
            hasattr(
                SamplerModel,
                "sample_probabilities_log_scores_router_scores_and_indices",
            )
        )

    def test_unknown_attribute_raises_exact_module_error(self) -> None:
        import emperor.sampler as sampler

        with self.assertRaisesRegex(
            AttributeError,
            "^module 'emperor.sampler' has no attribute 'missing_sampler_export'$",
        ):
            _ = sampler.missing_sampler_export  # type: ignore[attr-defined]

    def test_exact_exports_resolve_eagerly_from_their_owning_modules(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import json
import sys

import emperor.sampler as sampler

private_modules = (
    "emperor.sampler._config",
    "emperor.sampler._router",
    "emperor.sampler._sampler",
    "emperor.sampler._token_config",
    "emperor.sampler._token_sampler",
    "emperor.sampler._monitoring",
    "emperor.sampler._selection.price",
    "emperor.sampler._selection.sinkhorn",
    "emperor.sampler._balancing.base",
    "emperor.sampler._balancing.variants.integral",
    "emperor.sampler._balancing.variants.gated",
    "emperor.sampler._balancing.variants.decay",
    "emperor.sampler._balancing.variants.histogram",
    "emperor.sampler._balancing.variants.exact",
    "emperor.sampler._balancing.variants.sign",
)
before = {name: name in sys.modules for name in private_modules}
runtime_before = {
    "lightning": "lightning" in sys.modules,
    "torch": "torch" in sys.modules,
}
owners = {name: getattr(sampler, name).__module__ for name in sampler.__all__}

print(json.dumps({
    "after": {name: name in sys.modules for name in private_modules},
    "all": sampler.__all__,
    "before": before,
    "owners": owners,
    "private_exports": {
        name: hasattr(sampler, name)
        for name in ("SamplerBase", "SamplerUsageTracker", "SamplerModelValidator")
    },
    "runtime_before": runtime_before,
}))
""",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            env={
                **os.environ,
                "MPLCONFIGDIR": str(
                    Path(tempfile.gettempdir()) / "matplotlib-sampler-interface"
                ),
            },
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)

        self.assertEqual(tuple(result["all"]), EXPECTED_EXPORTS)
        self.assertEqual(result["owners"], EXPECTED_OWNERS)
        expected_loaded = dict.fromkeys(result["before"], True)
        self.assertEqual(result["before"], expected_loaded)
        self.assertEqual(result["after"], expected_loaded)
        self.assertEqual(
            result["runtime_before"],
            {"lightning": True, "torch": True},
        )
        self.assertEqual(
            result["private_exports"],
            {
                "SamplerBase": False,
                "SamplerModelValidator": False,
                "SamplerUsageTracker": False,
            },
        )

    def test_config_schema_registry_owners_and_defaults_are_preserved(self) -> None:
        self.assertEqual(
            tuple(field.name for field in fields(RouterConfig)), ROUTER_FIELDS
        )
        self.assertEqual(
            tuple(field.name for field in fields(SamplerConfig)),
            SAMPLER_FIELDS,
        )
        self.assertTrue(
            all(
                getattr(RouterConfig(), field_name) is None
                for field_name in ROUTER_FIELDS
            )
        )
        self.assertTrue(
            all(
                getattr(SamplerConfig(), field_name) is None
                for field_name in SAMPLER_FIELDS
            )
        )
        self.assertEqual(RouterConfig().registry_owner().__name__, "RouterModel")
        self.assertEqual(BranchRouterConfig().registry_owner().__name__, "BranchRouter")
        self.assertEqual(
            CentroidRouterConfig().registry_owner().__name__, "CentroidRouter"
        )
        self.assertEqual(SamplerConfig().registry_owner().__name__, "SamplerModel")

    def test_routing_variants_reject_each_auxiliary_penalty_in_preflight(self) -> None:
        branch = BranchRouterConfig(
            input_dim=2,
            num_experts=4,
            noisy_topk_flag=False,
            model_config=LinearLayerConfig(bias_flag=False),
        )
        variants = (
            sampler_config(balancing_config=SignBalanceConfig()),
            sampler_config(balancing_config=IntegralBalanceConfig()),
            sampler_config(balancing_config=GatedBalanceConfig()),
            sampler_config(balancing_config=DecayBalanceConfig()),
            sampler_config(balancing_config=HistogramBalanceConfig()),
            sampler_config(balancing_config=ExactBalanceConfig()),
            sampler_config(selection_config=PriceSelectionConfig()),
            sampler_config(
                selection_config=SinkhornSelectionConfig(),
                normalize_probabilities_flag=True,
            ),
            sampler_config(router_config=branch, normalize_probabilities_flag=True),
            sampler_config(
                router_config=CentroidRouterConfig(
                    input_dim=2, num_experts=4, noisy_topk_flag=False
                )
            ),
        )
        for variant in variants:
            variant.validate_for_router_input_dim()
            policy = (
                variant.balancing_config
                or variant.selection_config
                or variant.router_config
            )
            for penalty in (
                "coefficient_of_variation_loss_weight",
                "switch_loss_weight",
                "zero_centred_loss_weight",
                "mutual_information_loss_weight",
            ):
                with self.subTest(policy=policy, penalty=penalty):
                    invalid = replace(variant, **{penalty: 0.1})
                    with self.assertRaises(ValueError):
                        invalid.validate_for_router_input_dim()
                    with self.assertRaises(ValueError):
                        invalid.build()

    def _monitor_sampler(
        self, sampler: SamplerModel
    ) -> tuple[SamplerMonitorCallback, LightningModule]:
        module = LightningModule()
        module.add_module("sampler", sampler)
        callback = SamplerMonitorCallback()
        trainer = Mock()
        callback.on_fit_start(trainer, module)
        self.addCleanup(callback.on_fit_end, trainer, module)
        return callback, module

    def test_masked_selection_and_unpadded_logits_report_the_same_usage(self) -> None:
        sampler = sampler_config(balancing_config=SignBalanceConfig()).build().eval()
        self._monitor_sampler(sampler)
        scores = torch.tensor([[2.0, 1.0, 0.0, -1.0], [-1.0, 0.0, 1.0, 2.0]])
        mask = torch.tensor([[True], [False]])
        padded = sampler.sample_probabilities_and_indices(scores, mask)
        tracker = sampler.usage_tracker
        assert tracker is not None
        counts = torch.tensor([1.0, 1.0, 0.0, 0.0])
        torch.testing.assert_close(tracker.last_expert_usage_counts, counts)
        torch.testing.assert_close(padded[0][1], torch.zeros(2))
        unpadded, logits = sampler.sample_with_routing_logits(scores[:1])
        torch.testing.assert_close(logits, scores[:1])
        torch.testing.assert_close(unpadded[0], padded[0][:1])
        torch.testing.assert_close(unpadded[1], padded[1][:1])
        torch.testing.assert_close(tracker.cumulative_expert_usage_counts, 2 * counts)

    def test_dense_centroid_usage_counts_zero_and_negative_assignments(self) -> None:
        config = sampler_config(
            top_k=3,
            num_experts=3,
            router_config=CentroidRouterConfig(
                input_dim=2, num_experts=3, noisy_topk_flag=False
            ),
        )
        sampler = config.build().eval()
        state = sampler.state_dict()
        state["router.state.centroids"] = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
        )
        sampler.load_state_dict(state, strict=True)
        callback, module = self._monitor_sampler(sampler)
        inputs = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
        sampler.sample_probabilities_and_indices(
            inputs, torch.tensor([[True], [False]])
        )
        tracker = sampler.usage_tracker
        assert tracker is not None
        torch.testing.assert_close(tracker.last_expert_usage_counts, torch.ones(3))
        torch.testing.assert_close(
            tracker.last_expert_usage_mass, torch.tensor([1.0, 0.0, 1.0])
        )
        with patch.object(module, "log") as log:
            callback.on_train_batch_end(Mock(), module, {}, inputs, 0)
        logged = dict(call.args for call in log.call_args_list)
        self.assertEqual(logged["sampler/batch/max_probability_mass"].item(), 0.5)
        self.assertEqual(logged["sampler/batch/min_probability_mass"].item(), 0.0)
        sampler.sample_with_routing_logits(inputs)
        torch.testing.assert_close(
            tracker.last_expert_usage_counts, torch.full((3,), 2.0)
        )


if __name__ == "__main__":
    unittest.main()
