"""Configuration contracts for independent token and slot mixture types."""

from dataclasses import fields
from unittest import TestCase

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    MixtureOfExpertsConfig,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
    SoftMoERouterConfig,
    SparseTopKMixtureOfExpertsConfig,
    TokenMixtureOfExpertsConfig,
)
from emperor.layers import LayerConfig, LayerStackConfig
from emperor.linears import LinearLayerConfig
from emperor.sampler import RouterConfig


class ExpertVariantConfigurations(TestCase):
    def test_an_incomplete_token_variant_cannot_assume_a_routing_layout(self):
        from emperor.experts._validation.token import TokenMixtureOfExpertsValidator

        with self.assertRaisesRegex(NotImplementedError, "routing width"):
            _ = TokenMixtureOfExpertsConfig(num_experts=3).routing_width
        with self.assertRaisesRegex(NotImplementedError, "external index"):
            TokenMixtureOfExpertsValidator.validate_external_indices(None)

    def test_only_concrete_configs_select_an_implementation(self):
        for config_type in (MixtureOfExpertsConfig, TokenMixtureOfExpertsConfig):
            with self.subTest(config_type=config_type.__name__):
                with self.assertRaisesRegex(ValueError, "abstract"):
                    config_type().build()

    def test_each_concrete_config_selects_its_own_implementation(self):
        from emperor.experts._variants.dense import DenseMixtureOfExperts
        from emperor.experts._variants.soft import SoftMixtureOfExperts
        from emperor.experts._variants.sparse_top_k import SparseTopKMixtureOfExperts

        for config, owner in (
            (DenseMixtureOfExpertsConfig(), DenseMixtureOfExperts),
            (SparseTopKMixtureOfExpertsConfig(), SparseTopKMixtureOfExperts),
            (SoftMixtureOfExpertsConfig(), SoftMixtureOfExperts),
        ):
            with self.subTest(config=type(config).__name__):
                self.assertIs(config.registry_owner(), owner)

    def test_variant_parameters_remain_local_to_their_algorithm(self):
        common_fields = {
            "input_dim",
            "output_dim",
            "num_experts",
            "expert_model_config",
        }
        token_fields = common_fields | {
            "sampler_config",
            "routing_initialization_mode",
            "weighted_parameters_flag",
            "weighting_position_option",
            "compute_expert_mixture_flag",
        }
        sparse_fields = token_fields | {
            "top_k",
            "capacity_factor",
            "dropped_token_behavior",
        }
        soft_fields = common_fields | {"slots_per_expert", "router_config"}
        for config_type, expected in (
            (MixtureOfExpertsConfig, common_fields),
            (TokenMixtureOfExpertsConfig, token_fields),
            (DenseMixtureOfExpertsConfig, token_fields),
            (SparseTopKMixtureOfExpertsConfig, sparse_fields),
            (SoftMixtureOfExpertsConfig, soft_fields),
            (MixtureOfExpertsModelConfig, {"input_dim", "output_dim", "stack_config"}),
        ):
            with self.subTest(config_type=config_type.__name__):
                self.assertEqual(
                    {field.name for field in fields(config_type)}, expected
                )

    def test_only_token_variants_define_a_routing_width(self):
        dense = DenseMixtureOfExpertsConfig(num_experts=5)
        sparse = SparseTopKMixtureOfExpertsConfig(num_experts=5, top_k=2)
        soft = SoftMixtureOfExpertsConfig(num_experts=5, slots_per_expert=8)
        self.assertEqual(dense.routing_width, 5)
        self.assertEqual(sparse.routing_width, 2)
        self.assertFalse(hasattr(soft, "routing_width"))
        with self.assertRaises(TypeError):
            DenseMixtureOfExpertsConfig(top_k=2)
        with self.assertRaises(TypeError):
            SoftMixtureOfExpertsConfig(top_k=2)

    def test_soft_scoring_inherits_only_the_expert_layer_template(self):
        expert_layer = LinearLayerConfig(bias_flag=False)
        scoring_layer = LinearLayerConfig(bias_flag=True)
        expert_stack = LayerStackConfig(
            hidden_dim=32,
            num_layers=3,
            layer_config=LayerConfig(layer_model_config=expert_layer),
        )
        scoring_stack = LayerStackConfig(
            hidden_dim=8,
            num_layers=2,
            layer_config=LayerConfig(layer_model_config=scoring_layer),
        )
        router = RouterConfig(model_config=scoring_stack, noisy_topk_flag=False)
        config = SoftMixtureOfExpertsConfig(
            input_dim=6,
            output_dim=9,
            num_experts=3,
            slots_per_expert=4,
            expert_model_config=expert_stack,
            router_config=router,
        )

        first = config.resolve_router_config()
        second = config.resolve_router_config()
        self.assertIsInstance(first, SoftMoERouterConfig)
        self.assertEqual(
            (first.input_dim, first.num_experts, first.slots_per_expert), (6, 3, 4)
        )
        resolved_stack = first.router_config.model_config
        self.assertEqual((resolved_stack.hidden_dim, resolved_stack.num_layers), (8, 2))
        resolved_layer = resolved_stack.layer_config.layer_model_config
        self.assertEqual(resolved_layer, expert_layer)
        self.assertIsNot(resolved_layer, expert_layer)
        self.assertIsNot(
            resolved_layer,
            second.router_config.model_config.layer_config.layer_model_config,
        )
        self.assertIs(scoring_stack.layer_config.layer_model_config, scoring_layer)
        self.assertIs(expert_stack.layer_config.layer_model_config, expert_layer)
