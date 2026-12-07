from __future__ import annotations

import unittest
from dataclasses import replace
from math import expm1, log

import torch
import torch.nn.functional as F

from emperor.augmentations.adaptive_parameters import (
    BankExpansionFactorOptions,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    OuterProductDynamicWeightConfig,
    SoftWeightedBankDynamicWeightConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.config import (
    WeightNormalizationConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
    DepthMappingLayer,
    DepthMappingLayerStack,
)
from emperor.augmentations.adaptive_parameters._weights.variants.hypernetwork import (
    HypernetworkDynamicWeight,
)
from emperor.augmentations.adaptive_parameters._weights.variants.layered_weighted_bank import (  # noqa: E501
    LayeredWeightedBankDynamicWeight,
)
from emperor.augmentations.adaptive_parameters._weights.variants.low_rank import (
    LowRankDynamicWeight,
)
from emperor.augmentations.adaptive_parameters._weights.variants.outer_product import (
    OuterProductDynamicWeight,
)
from emperor.augmentations.adaptive_parameters._weights.variants.soft_weighted_bank import (  # noqa: E501
    SoftWeightedBankDynamicWeight,
)
from support.adaptive_grouping import linear_stack_config


def common_weight_arguments(
    input_dim: int,
    output_dim: int,
) -> dict[str, object]:
    return {
        "input_dim": input_dim,
        "output_dim": output_dim,
        "generator_depth": 1,
        "decay_config": None,
        "model_config": linear_stack_config(7, 11),
    }


def single_config(
    input_dim: int = 2,
) -> OuterProductDynamicWeightConfig:
    return OuterProductDynamicWeightConfig(
        share_generator_flag=True,
        **common_weight_arguments(input_dim, input_dim),
    )


def dual_config(
    input_dim: int = 2,
    output_dim: int = 3,
) -> OuterProductDynamicWeightConfig:
    return OuterProductDynamicWeightConfig(
        share_generator_flag=False,
        **common_weight_arguments(input_dim, output_dim),
    )


def low_rank_config(
    input_dim: int = 2,
    output_dim: int = 3,
) -> LowRankDynamicWeightConfig:
    return LowRankDynamicWeightConfig(
        share_generator_flag=False,
        **common_weight_arguments(input_dim, output_dim),
    )


def hypernetwork_config(
    input_dim: int = 2,
    output_dim: int = 3,
) -> HypernetworkDynamicWeightConfig:
    return HypernetworkDynamicWeightConfig(
        **common_weight_arguments(input_dim, output_dim),
    )


def layered_bank_config(
    input_dim: int = 2,
    output_dim: int = 3,
    factor: BankExpansionFactorOptions = BankExpansionFactorOptions.FACTOR_OF_ONE,
) -> LayeredWeightedBankDynamicWeightConfig:
    return LayeredWeightedBankDynamicWeightConfig(
        **common_weight_arguments(input_dim, output_dim),
        bank_expansion_factor=factor,
    )


def soft_bank_config(
    input_dim: int = 2,
    output_dim: int = 3,
    factor: BankExpansionFactorOptions = BankExpansionFactorOptions.FACTOR_OF_ONE,
) -> SoftWeightedBankDynamicWeightConfig:
    return SoftWeightedBankDynamicWeightConfig(
        **common_weight_arguments(input_dim, output_dim),
        bank_expansion_factor=factor,
    )


def assign_depth_mapping(
    stack: DepthMappingLayerStack,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    depth_layer = stack.model[0].model
    if not isinstance(depth_layer, DepthMappingLayer):
        raise TypeError(
            f"Expected DepthMappingLayer, received {type(depth_layer).__name__}."
        )
    with torch.no_grad():
        depth_layer.weight_params.copy_(weight.unsqueeze(0))
        depth_layer.bias_params.copy_(bias.unsqueeze(0))


class AdaptiveParameterWeightMutationContractTests(unittest.TestCase):
    def test_each_leaf_constructor_applies_explicit_overrides(self) -> None:
        cases = (
            (
                OuterProductDynamicWeight,
                single_config(2),
                OuterProductDynamicWeightConfig(input_dim=3, output_dim=3),
                (3, 3, None),
            ),
            (
                OuterProductDynamicWeight,
                dual_config(2, 3),
                OuterProductDynamicWeightConfig(input_dim=3, output_dim=4),
                (3, 4, None),
            ),
            (
                LowRankDynamicWeight,
                low_rank_config(2, 3),
                LowRankDynamicWeightConfig(input_dim=3, output_dim=4),
                (3, 4, None),
            ),
            (
                HypernetworkDynamicWeight,
                hypernetwork_config(2, 3),
                HypernetworkDynamicWeightConfig(input_dim=3, output_dim=4),
                (3, 4, None),
            ),
            (
                LayeredWeightedBankDynamicWeight,
                layered_bank_config(2, 3),
                LayeredWeightedBankDynamicWeightConfig(
                    input_dim=3,
                    output_dim=4,
                    bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
                ),
                (3, 4, 2),
            ),
            (
                SoftWeightedBankDynamicWeight,
                soft_bank_config(2, 3),
                SoftWeightedBankDynamicWeightConfig(
                    input_dim=3,
                    output_dim=4,
                    bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
                ),
                (3, 4, 2),
            ),
        )

        for model_type, config, overrides, expected in cases:
            with self.subTest(config_type=type(config).__name__):
                model = model_type(config, overrides)
                actual_factor = getattr(model, "bank_expansion_factor", None)
                self.assertEqual(
                    (model.input_dim, model.output_dim, actual_factor),
                    expected,
                )

    def test_single_dual_low_rank_and_hypernetwork_add_exact_updates(self) -> None:
        inputs = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
        base = torch.tensor(
            [
                [10.0, 20.0, 30.0],
                [40.0, 50.0, 60.0],
            ]
        )
        output_projection = torch.tensor(
            [
                [1.0, -1.0, 0.5],
                [0.25, 2.0, -2.0],
            ]
        )
        identity = torch.eye(2)

        single = single_config().build()
        assign_depth_mapping(single.model, identity, torch.zeros(2))
        single_base = base[:, :2]
        single_expected = single_base.unsqueeze(0) + torch.einsum(
            "bi,bj->bij", inputs, inputs
        )
        generated_vectors = []
        handle = single.model.register_forward_hook(
            lambda _module, _inputs, output: generated_vectors.append(output)
        )
        try:
            self.assertTrue(torch.equal(single(single_base, inputs), single_expected))
        finally:
            handle.remove()
        self.assertEqual(len(generated_vectors), 1)

        dual = dual_config().build()
        assign_depth_mapping(dual.input_model, identity, torch.zeros(2))
        assign_depth_mapping(
            dual.output_model,
            output_projection,
            torch.zeros(3),
        )
        projected = inputs @ output_projection
        expected = base.unsqueeze(0) + torch.einsum(
            "bi,bj->bij",
            inputs,
            projected,
        )
        self.assertTrue(torch.equal(dual(base, inputs), expected))

        low_rank = LowRankDynamicWeight(low_rank_config())
        assign_depth_mapping(low_rank.input_model, identity, torch.zeros(2))
        assign_depth_mapping(
            low_rank.output_model,
            output_projection,
            torch.zeros(3),
        )
        self.assertTrue(torch.equal(low_rank(base, inputs), expected))

        hypernetwork = HypernetworkDynamicWeight(hypernetwork_config())
        flat_projection = torch.tensor(
            [
                [1.0, -1.0, 0.5, 0.25, 2.0, -2.0],
                [-0.5, 1.5, 2.0, 1.0, -1.0, 0.75],
            ]
        )
        assign_depth_mapping(
            hypernetwork.model,
            flat_projection,
            torch.zeros(6),
        )
        hyper_update = (inputs @ flat_projection).reshape(2, 2, 3)
        self.assertTrue(
            torch.equal(
                hypernetwork(base, inputs),
                base.unsqueeze(0) + hyper_update,
            )
        )

    def test_shared_low_rank_runs_one_generator_and_adds_the_gram_matrix(self) -> None:
        config = replace(
            low_rank_config(2, 2), generator_depth=2, share_generator_flag=True
        )
        model = config.build()
        self.assertIs(model.share_generator_flag, True)
        self.assertEqual(
            tuple(model.state_dict()),
            (
                "model.model.layers.0.model.weight_params",
                "model.model.layers.0.model.bias_params",
            ),
        )
        mapping = model.model.model[0].model
        with torch.no_grad():
            mapping.weight_params.copy_(torch.stack([torch.eye(2), -torch.eye(2)]))
            mapping.bias_params.copy_(torch.tensor([[0.0, 0.0], [3.0, 0.0]]))

        inputs = torch.tensor([[1.0, 2.0]])
        base = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
        observed_shapes = []
        with model.model.register_forward_hook(
            lambda _module, _args, output: observed_shapes.append(tuple(output.shape))
        ):
            actual = model(base, inputs)

        # The depth vectors [1, 2] and [2, -2] contribute their outer products.
        expected = base + torch.tensor([[[5.0, -2.0], [-2.0, 8.0]]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(observed_shapes, [(1, 2, 2)])

    def test_shared_low_rank_validates_resolved_dimensions_and_flag(self) -> None:
        config = replace(low_rank_config(2, 2), share_generator_flag=True)
        with self.assertRaisesRegex(ValueError, "input_dim == output_dim"):
            config.build(LowRankDynamicWeightConfig(output_dim=3))
        for flag, error in ((None, ValueError), (0, TypeError), ("true", TypeError)):
            with self.subTest(share_generator_flag=flag):
                with self.assertRaisesRegex(error, "share_generator_flag"):
                    replace(config, share_generator_flag=flag).build()

    def test_outer_product_configs_restore_legacy_square_checkpoints(self) -> None:
        identity = torch.eye(2).unsqueeze(0)
        bias = torch.zeros(1, 2)
        cases = (
            (
                single_config(),
                {
                    "model.model.layers.0.model.weight_params": identity,
                    "model.model.layers.0.model.bias_params": bias,
                },
                torch.tensor([[[1.0, 2.0], [2.0, 4.0]]]),
            ),
            (
                dual_config(2, 2),
                {
                    "input_model.model.layers.0.model.weight_params": identity,
                    "input_model.model.layers.0.model.bias_params": bias,
                    "output_model.model.layers.0.model.weight_params": torch.diag(
                        torch.tensor([2.0, 3.0])
                    ).unsqueeze(0),
                    "output_model.model.layers.0.model.bias_params": bias,
                },
                torch.tensor([[[2.0, 6.0], [4.0, 12.0]]]),
            ),
        )
        for config, state, expected in cases:
            with self.subTest(share_generator_flag=config.share_generator_flag):
                model = config.build()
                self.assertIs(type(model), OuterProductDynamicWeight)
                self.assertEqual(tuple(model.state_dict()), tuple(state))
                self.assertEqual(tuple(dict(model.named_parameters())), tuple(state))
                model.load_state_dict(state, strict=True)
                actual = model(torch.zeros(2, 2), torch.tensor([[1.0, 2.0]]))
                self.assertTrue(torch.equal(actual, expected))

    def test_share_generator_flag_changes_mode_after_overrides(self) -> None:
        shared_config = single_config()
        separate_model = shared_config.build(
            OuterProductDynamicWeightConfig(output_dim=3, share_generator_flag=False)
        )
        self.assertEqual(
            tuple(dict(separate_model.named_children())),
            ("input_model", "output_model"),
        )
        self.assertEqual(separate_model.output_dim, 3)
        self.assertIs(separate_model.share_generator_flag, False)
        self.assertIs(shared_config.share_generator_flag, True)

        separate_config = dual_config(2, 2)
        shared_model = separate_config.build(
            OuterProductDynamicWeightConfig(share_generator_flag=True)
        )
        self.assertEqual(tuple(dict(shared_model.named_children())), ("model",))
        self.assertIs(shared_model.share_generator_flag, True)
        self.assertIs(separate_config.share_generator_flag, False)

    def test_share_generator_flag_is_required_at_build_time(self) -> None:
        config = OuterProductDynamicWeightConfig(**common_weight_arguments(2, 3))

        with self.assertRaisesRegex(
            ValueError,
            "share_generator_flag is required for OuterProductDynamicWeightConfig, received None",
        ):
            config.build()

    def test_share_generator_flag_rejects_non_booleans(self) -> None:
        for invalid_flag in (0, 1, "true"):
            with self.subTest(share_generator_flag=invalid_flag):
                overrides = OuterProductDynamicWeightConfig(
                    share_generator_flag=invalid_flag
                )
                with self.assertRaisesRegex(
                    TypeError,
                    "share_generator_flag must be bool for OuterProductDynamicWeightConfig",
                ):
                    dual_config().build(overrides)

    def test_normalization_defaults_and_every_numeric_transform_are_exact(
        self,
    ) -> None:
        model = OuterProductDynamicWeight(
            single_config(),
            OuterProductDynamicWeightConfig(
                generator_depth=2,
                normalization_config=WeightNormalizationConfig(
                    normalization_option=WeightNormalizationOptions.SOFTSIGN,
                    normalization_position_option=WeightNormalizationPositionOptions.DISABLED,
                    normalization_learnable_scale_flag=True,
                ),
            ),
        ).double()
        torch.testing.assert_close(
            model.normalization_policy.raw_scale,
            torch.full((2,), 0.37816455709127766, dtype=torch.float64),
        )
        self.assertEqual(model.normalization_policy.clamp_limit.item(), 1.0)
        with torch.no_grad():
            model.normalization_policy.raw_scale.fill_(log(expm1(1.4)))
            model.normalization_policy.clamp_limit.fill_(2.0)
        vectors = torch.tensor(
            [
                [[1.0e-8, 2.0e-8, -3.0e-8], [3.0, -4.0, 1.0]],
                [[-2.0, 0.5, 4.0], [1.0e-9, -4.0e-9, 2.0e-9]],
            ],
            dtype=torch.float64,
        )
        cases = (
            (
                WeightNormalizationOptions.CLAMP,
                vectors.clamp(-2.0, 2.0),
            ),
            (
                WeightNormalizationOptions.L2_SCALE,
                F.normalize(vectors, dim=-1) * 1.5,
            ),
            (
                WeightNormalizationOptions.SOFT_CLAMP,
                2.0 * torch.tanh(vectors / 2.0),
            ),
            (
                WeightNormalizationOptions.RMS,
                vectors
                / (vectors.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1.0e-8)
                * 1.5,
            ),
            (
                WeightNormalizationOptions.SIGMOID_SCALE,
                (torch.sigmoid(vectors) * 2.0 - 1.0) * 1.5,
            ),
            (
                WeightNormalizationOptions.SOFTSIGN,
                vectors / (1 + vectors.abs()) * 1.5,
            ),
        )

        for option, expected in cases:
            with self.subTest(option=option):
                model.normalization_policy.normalization_option = option
                actual = model._apply_normalization_transform(vectors)
                self.assertTrue(
                    torch.allclose(actual, expected, atol=1e-15, rtol=1e-12)
                )

    def test_unsupported_normalization_errors_are_exact(self) -> None:
        model = OuterProductDynamicWeight(
            single_config(),
            OuterProductDynamicWeightConfig(
                normalization_config=WeightNormalizationConfig(
                    normalization_option=WeightNormalizationOptions.SOFTSIGN,
                    normalization_position_option=WeightNormalizationPositionOptions.DISABLED,
                    normalization_learnable_scale_flag=True,
                ),
            ),
        )
        vectors = torch.ones(1, 1, 2)

        model.normalization_policy.normalization_option = "DISABLED"
        with self.assertRaises(ValueError) as disabled_error:
            model.normalization_policy(vectors)
        self.assertEqual(
            str(disabled_error.exception),
            "Unsupported normalization_option value: 'DISABLED'.",
        )

        model.normalization_policy.normalization_position_option = "invalid"
        with self.assertRaises(ValueError) as position_error:
            model._compute_outer_product(vectors, vectors)
        self.assertEqual(
            str(position_error.exception),
            "Unsupported normalization_position_option value: 'invalid'.",
        )

        model.normalization_policy.normalization_option = "invalid"
        with self.assertRaises(ValueError) as normalization_error:
            model._apply_normalization_transform(vectors)
        self.assertEqual(
            str(normalization_error.exception),
            "Unsupported normalization_option value: 'invalid'.",
        )



if __name__ == "__main__":
    unittest.main()
