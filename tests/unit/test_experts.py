import math
import unittest
from dataclasses import replace
from itertools import product

import torch

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsLayerState,
    MixtureOfExpertsModelConfig,
    RoutingInitializationMode,
    SparseTopKMixtureOfExpertsConfig,
    TokenMixtureOfExpertsConfig,
)
from emperor.experts._layers.experts import Experts
from emperor.experts._model import MixtureOfExpertsModel
from emperor.experts._routing.capacity import ExpertCapacityHandler
from emperor.experts._variants.dense import DenseExperts, DenseMixtureOfExperts
from emperor.experts._variants.sparse_top_k import (
    SparseTopKExperts,
    SparseTopKMixtureOfExperts,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStack,
    LayerStackConfig,
    ResidualConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.sampler import (
    RouterConfig,
    RouterModel,
    SamplerConfig,
    SamplerModel,
)
from emperor.sampler._selection.full import SamplerFull
from emperor.sampler._selection.sparse import SamplerSparse
from emperor.sampler._selection.top_k import SamplerTopk

# Fixtures exercise both sparse widths and the all-expert implementation.
ROUTES = (
    (SparseTopKMixtureOfExpertsConfig, 1),
    (SparseTopKMixtureOfExpertsConfig, 3),
    (DenseMixtureOfExpertsConfig, 6),
)
FLAGS = (False, True)


class MixtureOfExpertsPresetMixin:
    def router_config(
        self,
        input_dim: int = 8,
        num_experts: int = 6,
        bias_flag: bool = False,
        noisy_topk_flag: bool = False,
        stack_num_layers: int = 2,
        stack_width: int = 0,
        stack_activation: ActivationOptions = ActivationOptions.RELU,
        stack_residual_connection_option: type[ResidualConfig] | None = None,
        stack_dropout_probability: float = 0.0,
    ) -> RouterConfig:
        hidden_dim = stack_width if stack_width > 0 else max(input_dim, num_experts)
        output_dim = num_experts * 2 if noisy_topk_flag else num_experts
        return RouterConfig(
            input_dim=input_dim,
            num_experts=num_experts,
            noisy_topk_flag=noisy_topk_flag,
            model_config=LayerStackConfig(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_layers=stack_num_layers,
                last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
                apply_output_postprocessing_flag=False,
                layer_config=LayerConfig(
                    activation=stack_activation,
                    layer_norm_position=LayerNormPositionOptions.DISABLED,
                    residual_config=None
                    if stack_residual_connection_option is None
                    else stack_residual_connection_option(),
                    dropout_probability=stack_dropout_probability,
                    gate_config=None,
                    halting_config=None,
                    memory_config=None,
                    layer_model_config=LinearLayerConfig(bias_flag=bias_flag),
                ),
            ),
        )

    def sampler_config(
        self,
        num_experts: int = 6,
        top_k: int = 3,
        threshold: float = 0.0,
        filter_above_threshold: bool = False,
        num_topk_samples: int = 0,
        normalize_probabilities_flag: bool = False,
        noisy_topk_flag: bool = False,
        coefficient_of_variation_loss_weight: float = 0.0,
        switch_loss_weight: float = 0.0,
        zero_centred_loss_weight: float = 0.0,
        mutual_information_loss_weight: float = 0.0,
        router_config: "RouterConfig | None" = None,
    ) -> SamplerConfig:
        return SamplerConfig(
            top_k=top_k,
            threshold=threshold,
            filter_above_threshold=filter_above_threshold,
            num_topk_samples=num_topk_samples,
            normalize_probabilities_flag=normalize_probabilities_flag,
            noisy_topk_flag=noisy_topk_flag,
            num_experts=num_experts,
            coefficient_of_variation_loss_weight=coefficient_of_variation_loss_weight,
            switch_loss_weight=switch_loss_weight,
            zero_centred_loss_weight=zero_centred_loss_weight,
            mutual_information_loss_weight=mutual_information_loss_weight,
            router_config=router_config,
        )

    def expert_model_config(
        self,
        input_dim: int = 8,
        output_dim: int = 6,
        bias_flag: bool = False,
        stack_num_layers: int = 2,
        stack_width: int = 0,
        stack_activation: ActivationOptions = ActivationOptions.RELU,
        stack_residual_connection_option: type[ResidualConfig] | None = None,
        stack_dropout_probability: float = 0.0,
    ) -> LayerStackConfig:
        hidden_dim = stack_width if stack_width > 0 else max(input_dim, output_dim)
        return LayerStackConfig(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=stack_num_layers,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=LayerConfig(
                activation=stack_activation,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                residual_config=None
                if stack_residual_connection_option is None
                else stack_residual_connection_option(),
                dropout_probability=stack_dropout_probability,
                gate_config=None,
                halting_config=None,
                memory_config=None,
                layer_model_config=LinearLayerConfig(bias_flag=bias_flag),
            ),
        )

    def preset(
        self,
        input_dim: int = 8,
        output_dim: int = 6,
        router_model_bias_flag: bool = False,
        router_model_noisy_topk_flag: bool = False,
        sampler_threshold: float = 0.0,
        sampler_filter_above_threshold: bool = False,
        sampler_num_topk_samples: int = 0,
        sampler_normalize_probabilities_flag: bool = False,
        sampler_switch_loss_weight: float = 0.0,
        sampler_zero_centred_loss_weight: float = 0.0,
        sampler_mutual_information_loss_weight: float = 0.0,
        sampler_coefficient_of_variation_loss_weight: float = 0.0,
        expert_type: type[
            TokenMixtureOfExpertsConfig
        ] = SparseTopKMixtureOfExpertsConfig,
        experts_top_k: int = 3,
        experts_num_experts: int = 6,
        experts_compute_expert_mixture_flag: bool = False,
        experts_weighting_position_option: ExpertWeightingPositionOptions = ExpertWeightingPositionOptions.BEFORE_EXPERTS,
        experts_routing_initialization_mode: RoutingInitializationMode = RoutingInitializationMode.DISABLED,
        experts_weighted_parameters_flag: bool = False,
        experts_capacity_factor: float = 0.0,
        experts_dropped_token_behavior: DroppedTokenOptions = DroppedTokenOptions.ZEROS,
        experts_model_bias_flag: bool = False,
        stack_num_layers: int = 2,
        stack_width: int = 0,
        stack_activation: ActivationOptions = ActivationOptions.RELU,
        stack_residual_connection_option: type[ResidualConfig] | None = None,
        stack_dropout_probability: float = 0.0,
    ) -> TokenMixtureOfExpertsConfig:
        if expert_type is DenseMixtureOfExpertsConfig:
            mixture = DenseMixtureOfExpertsConfig(num_experts=experts_num_experts)
        else:
            mixture = SparseTopKMixtureOfExpertsConfig(
                num_experts=experts_num_experts,
                top_k=experts_top_k,
                capacity_factor=experts_capacity_factor,
                dropped_token_behavior=experts_dropped_token_behavior,
            )
        return replace(
            mixture,
            input_dim=input_dim,
            output_dim=output_dim,
            expert_model_config=self.expert_model_config(
                input_dim=input_dim,
                output_dim=output_dim,
                bias_flag=experts_model_bias_flag,
                stack_num_layers=stack_num_layers,
                stack_width=stack_width,
                stack_activation=stack_activation,
                stack_residual_connection_option=stack_residual_connection_option,
                stack_dropout_probability=stack_dropout_probability,
            ),
            compute_expert_mixture_flag=experts_compute_expert_mixture_flag,
            weighted_parameters_flag=experts_weighted_parameters_flag,
            weighting_position_option=experts_weighting_position_option,
            routing_initialization_mode=experts_routing_initialization_mode,
            sampler_config=self.sampler_config(
                num_experts=experts_num_experts,
                top_k=mixture.routing_width,
                threshold=sampler_threshold,
                filter_above_threshold=sampler_filter_above_threshold,
                num_topk_samples=sampler_num_topk_samples,
                normalize_probabilities_flag=sampler_normalize_probabilities_flag,
                noisy_topk_flag=router_model_noisy_topk_flag,
                coefficient_of_variation_loss_weight=sampler_coefficient_of_variation_loss_weight,
                switch_loss_weight=sampler_switch_loss_weight,
                zero_centred_loss_weight=sampler_zero_centred_loss_weight,
                mutual_information_loss_weight=sampler_mutual_information_loss_weight,
                router_config=self.router_config(
                    input_dim=input_dim,
                    num_experts=experts_num_experts,
                    bias_flag=router_model_bias_flag,
                    noisy_topk_flag=router_model_noisy_topk_flag,
                    stack_num_layers=stack_num_layers,
                    stack_width=stack_width,
                    stack_activation=stack_activation,
                    stack_residual_connection_option=stack_residual_connection_option,
                    stack_dropout_probability=stack_dropout_probability,
                ),
            ),
        )

    def stack_preset(
        self,
        input_dim: int = 8,
        output_dim: int = 6,
        experts_stack_num_layers: int = 2,
        experts_stack_activation: ActivationOptions = ActivationOptions.RELU,
        experts_stack_residual_connection_option: type[ResidualConfig] | None = None,
        experts_stack_dropout_probability: float = 0.0,
        **kwargs: object,
    ) -> LayerStackConfig:
        hidden_dim = max(input_dim, output_dim)
        return LayerStackConfig(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_layers=experts_stack_num_layers,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=MixtureOfExpertsLayerConfig(
                activation=experts_stack_activation,
                layer_norm_position=LayerNormPositionOptions.DISABLED,
                residual_config=None
                if experts_stack_residual_connection_option is None
                else experts_stack_residual_connection_option(),
                dropout_probability=experts_stack_dropout_probability,
                gate_config=None,
                halting_config=None,
                memory_config=None,
                layer_model_config=self.preset(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    **kwargs,
                ),
            ),
        )

    def model_preset(self, **kwargs: object) -> MixtureOfExpertsModelConfig:
        stack_config = self.stack_preset(**kwargs)
        return MixtureOfExpertsModelConfig(
            input_dim=stack_config.input_dim,
            output_dim=stack_config.output_dim,
            stack_config=stack_config,
        )

    def external_routing_inputs(
        self,
        input_batch: torch.Tensor,
        sampler_config: SamplerConfig,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        router = RouterModel(sampler_config.router_config)
        sampler = SamplerModel(replace(sampler_config, router_config=None))
        logits = router.compute_logit_scores(input_batch)
        probabilities, indices, _, _ = sampler.sample_probabilities_and_indices(logits)
        return probabilities, indices


class TestMixtureOfExperts(MixtureOfExpertsPresetMixin, unittest.TestCase):
    def test_init_with_different_configs(self):
        for (expert_type, width), mode in product(ROUTES, RoutingInitializationMode):
            with self.subTest(expert_type=expert_type, width=width, mode=mode):
                config = self.preset(
                    expert_type=expert_type,
                    experts_top_k=width,
                    experts_routing_initialization_mode=mode,
                )
                mixture = config.build()
                if expert_type is DenseMixtureOfExpertsConfig:
                    self.assertIsInstance(mixture, DenseMixtureOfExperts)
                    self.assertIsInstance(mixture.expert_modules, DenseExperts)
                    self.assertFalse(hasattr(mixture.expert_modules, "capacity"))
                else:
                    self.assertIsInstance(mixture, SparseTopKMixtureOfExperts)
                    self.assertIsInstance(mixture.expert_modules, SparseTopKExperts)
                self.assertEqual(mixture.input_dim, config.input_dim)
                self.assertEqual(mixture.output_dim, config.output_dim)
                self.assertEqual(
                    mixture.expert_modules.expert_model_config,
                    config.expert_model_config,
                )
                self.assertEqual(mixture.top_k, width)
                self.assertEqual(mixture.num_experts, config.num_experts)
                self.assertEqual(
                    mixture.compute_expert_mixture_flag,
                    config.compute_expert_mixture_flag,
                )
                self.assertEqual(mixture.routing_initialization_mode, mode)
                self.assertEqual(mixture.cfg, config)

    def test_validator_rejects_invalid_config_values(self):
        cases = [
            ({"input_dim": 0}, ValueError),
            ({"input_dim": True}, TypeError),
            ({"output_dim": 0}, ValueError),
            ({"experts_top_k": 0}, ValueError),
            ({"experts_top_k": True}, TypeError),
            ({"experts_top_k": 7, "experts_num_experts": 6}, ValueError),
            ({"experts_num_experts": 0}, ValueError),
            ({"experts_capacity_factor": -0.1}, ValueError),
            (
                {
                    "input_dim": 8,
                    "output_dim": 6,
                    "experts_capacity_factor": 1.0,
                },
                ValueError,
            ),
            (
                {
                    "experts_top_k": 6,
                    "experts_num_experts": 6,
                    "experts_capacity_factor": 1.0,
                },
                ValueError,
            ),
        ]

        for overrides, expected_error in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(expected_error):
                    self.preset(**overrides).build()

    def test_validator_rejects_invalid_forward_reference_types(self):
        config = self.preset(
            experts_routing_initialization_mode=RoutingInitializationMode.LAYER
        )
        for field in (
            "expert_model_config",
            "weighting_position_option",
            "routing_initialization_mode",
            "dropped_token_behavior",
            "sampler_config",
        ):
            with self.subTest(field=field), self.assertRaises(TypeError):
                replace(config, **{field: object()}).build()
        with self.assertRaises(TypeError):
            replace(
                config, sampler_config=self.sampler_config(router_config=object())
            ).build()

    def test_external_routes_do_not_require_a_layer_sampler(self):
        for mode in (
            RoutingInitializationMode.DISABLED,
            RoutingInitializationMode.SHARED,
        ):
            with self.subTest(mode=mode):
                config = self.preset(experts_routing_initialization_mode=mode)
                model = replace(config, sampler_config=None).build()
                self.assertIsNone(model.sampler)
                self.assertIsNone(model.cfg.sampler_config)

    def test_default_dropped_token_behavior_returns_zero_rows(self):
        config = self.preset(
            input_dim=2,
            output_dim=2,
            experts_top_k=1,
            experts_capacity_factor=1.0,
            experts_dropped_token_behavior=None,
        )
        model = config.build().eval()
        outputs, _, _ = model(
            torch.ones(6, 2), torch.ones(6), torch.zeros(6, dtype=torch.long)
        )
        self.assertIsNone(model.cfg.dropped_token_behavior)
        torch.testing.assert_close(outputs[1:], torch.zeros(5, 2))

    def test_forward_rejects_external_routing_when_layer_owns_routing(self):
        cfg = self.preset(
            experts_routing_initialization_mode=RoutingInitializationMode.LAYER,
            experts_top_k=3,
            experts_num_experts=6,
        )
        model = cfg.build()
        input_batch = torch.randn(5, cfg.input_dim)
        probabilities = torch.rand(5, cfg.routing_width)
        indices = torch.randint(0, cfg.num_experts, (5, cfg.routing_width))

        with self.assertRaises(ValueError):
            model(input_batch, probabilities=probabilities, indices=indices)

    def test_forward_validator_rejects_invalid_runtime_inputs(self):
        cfg = self.preset(
            experts_routing_initialization_mode=RoutingInitializationMode.DISABLED,
            experts_top_k=3,
            experts_num_experts=6,
        )
        model = cfg.build()
        input_batch = torch.randn(5, cfg.input_dim)
        probabilities = torch.rand(5, cfg.routing_width)
        indices = torch.randint(0, cfg.num_experts, (5, cfg.routing_width))

        cases = [
            (
                "input_batch",
                [[1.0] * cfg.input_dim],
                probabilities,
                indices,
                TypeError,
            ),
            ("input_batch", torch.randn(5), probabilities, indices, ValueError),
            (
                "input_batch",
                torch.randn(5, cfg.input_dim + 1),
                probabilities,
                indices,
                ValueError,
            ),
            ("probabilities", input_batch, [0.1, 0.2], indices, TypeError),
            (
                "probabilities",
                input_batch,
                torch.rand(4, cfg.routing_width),
                indices,
                ValueError,
            ),
            (
                "probabilities",
                input_batch,
                torch.rand(5, cfg.routing_width + 1),
                indices,
                ValueError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.rand(5, cfg.routing_width),
                TypeError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.randint(0, cfg.num_experts, (4, cfg.routing_width)),
                ValueError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.randint(0, cfg.num_experts, (5, cfg.routing_width + 1)),
                ValueError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.full((5, cfg.routing_width), cfg.num_experts),
                ValueError,
            ),
        ]

        for field_name, batch, probs, route_indices, error_type in cases:
            with self.subTest(field_name=field_name):
                with self.assertRaises(error_type):
                    model(batch, probs, route_indices)

    def test_forward_validator_requires_external_routing_inputs(self):
        cfg = self.preset(
            experts_routing_initialization_mode=RoutingInitializationMode.DISABLED,
            experts_top_k=3,
            experts_num_experts=6,
        )
        model = cfg.build()
        input_batch = torch.randn(5, cfg.input_dim)
        probabilities = torch.rand(5, cfg.routing_width)

        with self.assertRaises(ValueError):
            model(input_batch)

        with self.assertRaises(ValueError):
            model(input_batch, probabilities=probabilities)

    def test_forward_validator_accepts_dense_routing_without_indices(self):
        cfg = self.preset(
            experts_routing_initialization_mode=RoutingInitializationMode.DISABLED,
            expert_type=DenseMixtureOfExpertsConfig,
            experts_num_experts=6,
            experts_compute_expert_mixture_flag=True,
        )
        model = cfg.build()
        input_batch = torch.randn(5, cfg.input_dim)
        probabilities = torch.rand(5, cfg.routing_width)

        output, skip_mask, loss = model(input_batch, probabilities=probabilities)

        self.assertEqual(output.shape, (5, cfg.output_dim))
        self.assertIsNone(skip_mask)
        self.assertEqual(loss.item(), 0.0)

    def test_expert_container_constructs_layer_stacks(self):
        config = self.preset()
        mixture = config.build()
        self.assertIsInstance(mixture.expert_modules, Experts)
        self.assertEqual(len(mixture.expert_modules), mixture.num_experts)
        for expert in mixture.expert_modules:
            self.assertIsInstance(expert, LayerStack)
            for layer in expert:
                self.assertIsInstance(layer, Layer)

    def test_sampler_implementation_and_ownership(self):
        selectors = (SamplerSparse, SamplerTopk, SamplerFull)
        for mode in RoutingInitializationMode:
            for (expert_type, width), selector in zip(ROUTES, selectors, strict=True):
                with self.subTest(mode=mode, width=width):
                    config = self.preset(
                        expert_type=expert_type,
                        experts_top_k=width,
                        experts_routing_initialization_mode=mode,
                    )
                    mixture = config.build()
                    if mode != RoutingInitializationMode.LAYER:
                        self.assertIsNone(mixture.sampler)
                        continue
                    self.assertIsInstance(mixture.sampler, SamplerModel)
                    self.assertIsInstance(mixture.sampler.router, RouterModel)
                    self.assertIsInstance(mixture.sampler.sampler_model, selector)
                    self.assertEqual(mixture.sampler.sampler_model.top_k, width)
                    inputs = torch.randn(5, config.input_dim)
                    probabilities, indices, mask, loss = (
                        mixture.sampler.sample_probabilities_and_indices(inputs)
                    )
                    self.assertEqual(probabilities.numel(), 5 * width)
                    if expert_type is DenseMixtureOfExpertsConfig:
                        self.assertIsNone(indices)
                    else:
                        self.assertEqual(indices.numel(), 5 * width)
                    self.assertIsNone(mask)
                    self.assertEqual(loss.item(), 0.0)

    def test_retained_rows_match_capacity_and_original_positions(self):
        # Expert IDs deliberately leave the last expert empty and overload the first.
        features = torch.arange(24, dtype=torch.float32).reshape(12, 2) + 1
        for width, factor, fallback in product(
            (1, 3), (0.0, 0.5, 1.0, 2.0), DroppedTokenOptions
        ):
            with self.subTest(width=width, capacity=factor, fallback=fallback):
                config = self.preset(
                    input_dim=2,
                    output_dim=2,
                    experts_top_k=width,
                    experts_capacity_factor=factor,
                    experts_dropped_token_behavior=fallback,
                    stack_num_layers=1,
                    stack_activation=ActivationOptions.DISABLED,
                )
                model = config.build().eval()
                routes = torch.tensor([[0, 1, 2], [4, 0, 3], [2, 4, 0]] * 4)[:, :width]
                if width == 1:
                    routes = routes.flatten()
                positions = routes.flatten()
                recorded = {}
                for expert_index, expert in enumerate(model.expert_modules):
                    with torch.no_grad():
                        expert[0].model.weight_params.copy_(
                            torch.eye(2) * (expert_index + 2)
                        )

                    def record_input(
                        module, args, index=expert_index, recorded=recorded
                    ):
                        recorded[index] = args[0].hidden.clone()

                    expert.register_forward_pre_hook(record_input)

                output, _, loss = model(
                    features, torch.ones_like(routes, dtype=features.dtype), routes
                )
                expected = torch.zeros_like(output)
                capacity = (
                    max(1, math.ceil(12 * width / config.num_experts * factor))
                    if factor
                    else positions.numel()
                )
                for expert_index in range(config.num_experts):
                    with self.subTest(expert=expert_index):
                        assigned = torch.where(positions == expert_index)[0]
                        if assigned.numel() == 0:
                            self.assertNotIn(expert_index, recorded)
                            continue
                        retained = assigned[:capacity]
                        dropped = assigned[capacity:]
                        retained_samples = features[retained // width]
                        torch.testing.assert_close(
                            recorded[expert_index], retained_samples
                        )
                        expected[retained] = retained_samples * (expert_index + 2)
                        if fallback == DroppedTokenOptions.IDENTITY:
                            expected[dropped] = features[dropped // width]
                self.assertEqual(loss.item(), 0.0)
                torch.testing.assert_close(output, expected)

    def test_expert_calls_and_reconstruction_match_per_assignment_reference(self):
        inputs = torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        for (expert_type, width), position, weighted, reduced in product(
            ROUTES, ExpertWeightingPositionOptions, FLAGS, FLAGS
        ):
            with self.subTest(
                width=width, position=position, weighted=weighted, reduced=reduced
            ):
                cfg = self.preset(
                    expert_type=expert_type,
                    input_dim=2,
                    output_dim=2,
                    experts_top_k=width,
                    experts_weighting_position_option=position,
                    experts_weighted_parameters_flag=weighted,
                    experts_compute_expert_mixture_flag=reduced,
                    experts_model_bias_flag=True,
                    stack_num_layers=1,
                    stack_activation=ActivationOptions.DISABLED,
                )
                model = cfg.build().eval()
                self.assertIsNone(model.sampler)
                if expert_type is DenseMixtureOfExpertsConfig:
                    routes = torch.arange(cfg.num_experts).expand(3, -1)
                    ids = None
                else:
                    routes = torch.tensor([[4, 2, 3], [3, 4, 1], [0, 2, 5]])[:, :width]
                    ids = routes
                probabilities = torch.linspace(0.1, 0.9, steps=3 * width).reshape(
                    3, width
                )
                recorded = {}
                for expert_index, expert in enumerate(model.expert_modules):
                    with torch.no_grad():
                        expert[0].model.weight_params.copy_(
                            torch.eye(2) * (expert_index + 1)
                        )
                        expert[0].model.bias_params.fill_(expert_index + 2)

                    def record_input(
                        module, args, index=expert_index, recorded=recorded
                    ):
                        self.assertNotIn(index, recorded)
                        recorded[index] = args[0].hidden.clone()

                    expert.register_forward_pre_hook(record_input)

                outputs, mask, loss = model(inputs, probabilities, ids)
                token_features = inputs.unsqueeze(1).expand(-1, width, -1)
                if (
                    weighted
                    and position == ExpertWeightingPositionOptions.BEFORE_EXPERTS
                ):
                    token_features = token_features * probabilities.unsqueeze(-1)
                for expert_index in range(cfg.num_experts):
                    with self.subTest(expert=expert_index):
                        selector = routes == expert_index
                        if selector.any():
                            torch.testing.assert_close(
                                recorded[expert_index], token_features[selector]
                            )
                        else:
                            self.assertNotIn(expert_index, recorded)
                expected = token_features * (routes.unsqueeze(-1) + 1) + (
                    routes.unsqueeze(-1) + 2
                )
                if (
                    weighted
                    and position == ExpertWeightingPositionOptions.AFTER_EXPERTS
                ):
                    expected = expected * probabilities.unsqueeze(-1)
                expected = expected.sum(dim=1) if reduced else expected.flatten(0, 1)
                torch.testing.assert_close(outputs, expected)
                self.assertIsNone(mask)
                self.assertEqual(loss.item(), 0.0)

    def test_forward_runs_complete_routing_pipeline(self):
        ownership = (
            RoutingInitializationMode.DISABLED,
            RoutingInitializationMode.LAYER,
        )
        for depth, position, (expert_type, width), mode, reduced, weighted in product(
            (1, 2, 3), ExpertWeightingPositionOptions, ROUTES, ownership, FLAGS, FLAGS
        ):
            capacity_cases = (
                product((0.0, 1.0, 1.5), DroppedTokenOptions)
                if expert_type is SparseTopKMixtureOfExpertsConfig
                else [(0.0, None)]
            )
            for factor, fallback in capacity_cases:
                with self.subTest(
                    depth=depth,
                    position=position,
                    width=width,
                    mode=mode,
                    reduced=reduced,
                    weighted=weighted,
                    capacity=factor,
                    fallback=fallback,
                ):
                    cfg = self.preset(
                        expert_type=expert_type,
                        input_dim=8,
                        output_dim=8 if factor else 6,
                        experts_top_k=width,
                        experts_weighting_position_option=position,
                        experts_routing_initialization_mode=mode,
                        experts_weighted_parameters_flag=weighted,
                        experts_compute_expert_mixture_flag=reduced,
                        experts_capacity_factor=factor,
                        experts_dropped_token_behavior=fallback,
                        stack_num_layers=depth,
                    )
                    model = cfg.build()
                    inputs = torch.randn(10, cfg.input_dim)
                    probabilities = indices = None
                    if mode == RoutingInitializationMode.DISABLED:
                        probabilities, indices = self.external_routing_inputs(
                            inputs, cfg.sampler_config
                        )
                    output, mask, loss = model(inputs, probabilities, indices)
                    self.assertEqual(
                        output.shape, (10 if reduced else 10 * width, cfg.output_dim)
                    )
                    self.assertIsNone(mask)
                    self.assertEqual(loss.item(), 0.0)

    def test_forward_backpropagates_to_each_dense_expert(self):
        num_experts = 4
        cfg = self.preset(
            input_dim=4,
            output_dim=4,
            expert_type=DenseMixtureOfExpertsConfig,
            experts_num_experts=num_experts,
            experts_compute_expert_mixture_flag=True,
            experts_routing_initialization_mode=RoutingInitializationMode.DISABLED,
            stack_num_layers=1,
            stack_activation=ActivationOptions.DISABLED,
        )
        model = cfg.build()
        input_batch = torch.ones(3, cfg.input_dim, requires_grad=True)
        probabilities = torch.full(
            (input_batch.size(0), cfg.routing_width),
            1.0 / cfg.routing_width,
        )

        output, skip_mask, total_loss = model(input_batch, probabilities=probabilities)
        (output.sum() + total_loss).backward()

        self.assertIsNone(skip_mask)
        self.assertIsNotNone(input_batch.grad)
        self.assertTrue(torch.any(input_batch.grad.abs() > 0))
        for expert in model.expert_modules:
            with self.subTest(expert=expert.__class__.__name__):
                nonzero_grads = [
                    parameter.grad
                    for parameter in expert.parameters()
                    if parameter.requires_grad
                    and parameter.grad is not None
                    and torch.any(parameter.grad.abs() > 0)
                ]
                self.assertTrue(len(nonzero_grads) > 0)


class TestMixtureOfExpertsStack(MixtureOfExpertsPresetMixin, unittest.TestCase):
    def test_init_with_default_config(self):
        num_layer_options = [1, 2, 3]

        for num_layers in num_layer_options:
            message = f"Testing configuration with num_layers={num_layers}"
            with self.subTest(msg=message):
                c = self.stack_preset(
                    experts_stack_num_layers=num_layers,
                )
                m = c.build()
                self.assertIsInstance(m, LayerStack)

    def test_stack_dimensions_and_routing(self):
        for depth, position, (expert_type, width), mode, weighted in product(
            (1, 2, 3),
            ExpertWeightingPositionOptions,
            ROUTES,
            (RoutingInitializationMode.LAYER, RoutingInitializationMode.DISABLED),
            FLAGS,
        ):
            with self.subTest(
                depth=depth,
                position=position,
                width=width,
                mode=mode,
                weighted=weighted,
            ):
                config = self.stack_preset(
                    expert_type=expert_type,
                    experts_top_k=width,
                    experts_weighting_position_option=position,
                    experts_routing_initialization_mode=mode,
                    experts_weighted_parameters_flag=weighted,
                    experts_compute_expert_mixture_flag=True,
                    experts_stack_num_layers=depth,
                )
                model = config.build()
                inputs = torch.randn(10, config.input_dim)
                probabilities = indices = None
                if mode == RoutingInitializationMode.DISABLED:
                    leaf = config.layer_config.layer_model_config
                    probabilities, indices = self.external_routing_inputs(
                        inputs, leaf.sampler_config
                    )
                output = model(
                    MixtureOfExpertsLayerState(
                        hidden=inputs,
                        probabilities=probabilities,
                        indices=indices,
                        loss=torch.tensor(0.0),
                    )
                )
                self.assertEqual(output.hidden.shape, (10, config.output_dim))
                self.assertEqual(output.loss.item(), 0.0)

    def test_forward_accumulates_existing_state_loss_and_layer_sampler_loss(self):
        cfg = self.stack_preset(
            input_dim=4,
            output_dim=4,
            experts_top_k=2,
            experts_num_experts=4,
            experts_compute_expert_mixture_flag=True,
            experts_routing_initialization_mode=RoutingInitializationMode.LAYER,
            sampler_zero_centred_loss_weight=0.25,
            experts_stack_num_layers=1,
            stack_num_layers=1,
            stack_activation=ActivationOptions.DISABLED,
        )
        model = cfg.build()
        initial_loss = torch.tensor(2.0)
        state = MixtureOfExpertsLayerState(
            hidden=torch.ones(5, cfg.input_dim),
            loss=initial_loss,
        )

        result_state = model(state)

        self.assertEqual(result_state.hidden.shape, (5, cfg.output_dim))
        self.assertIsNotNone(result_state.loss)
        self.assertGreater(result_state.loss.item(), initial_loss.item())


class TestMixtureOfExpertsModel(MixtureOfExpertsPresetMixin, unittest.TestCase):
    def test_init_with_default_config(self):
        num_layer_options = [1, 2, 3]

        for num_layers in num_layer_options:
            message = f"Testing configuration with num_layers={num_layers}"
            with self.subTest(msg=message):
                c = self.model_preset(
                    stack_num_layers=num_layers,
                    experts_stack_num_layers=num_layers,
                )
                m = MixtureOfExpertsModel(c)

                self.assertIsInstance(m.expert_stack, LayerStack)
                moe_layer = m.expert_stack[0]

                for expert in moe_layer.model.expert_modules:
                    self.assertIsInstance(expert, LayerStack)

    def test_shared_routing_creates_model_owned_sampler(self):
        num_layers = 3
        c = self.model_preset(
            experts_stack_num_layers=num_layers,
            experts_routing_initialization_mode=RoutingInitializationMode.SHARED,
            experts_compute_expert_mixture_flag=True,
            stack_num_layers=1,
        )

        model = MixtureOfExpertsModel(c)

        self.assertIsInstance(model.shared_sampler, SamplerModel)
        self.assertIsInstance(model.shared_sampler.router, RouterModel)
        self.assertIsInstance(model.expert_stack, LayerStack)
        self.assertEqual(len(model.expert_stack), num_layers)
        for moe_layer in model.expert_stack:
            self.assertEqual(
                moe_layer.model.routing_initialization_mode,
                RoutingInitializationMode.SHARED,
            )
            self.assertIsNone(moe_layer.model.sampler)

        hidden = torch.randn(10, model.input_dim)
        result_state = Layer.run_model_from_hidden(model, hidden)
        self.assertEqual(result_state.hidden.shape, (10, model.cfg.output_dim))

    def test_validator_rejects_invalid_model_reference_types(self):
        cfg = self.model_preset(
            experts_routing_initialization_mode=RoutingInitializationMode.SHARED,
            experts_compute_expert_mixture_flag=True,
        )
        cases = [
            ("stack_config", object()),
            ("sampler_config", object()),
            ("sampler_config", None),
            (
                "sampler_config.router_config",
                self.sampler_config(router_config=object()),
            ),
            ("sampler_config.router_config", self.sampler_config(router_config=None)),
        ]

        for field_name, invalid_value in cases:
            with self.subTest(field=field_name):
                invalid_config = (
                    replace(cfg, stack_config=invalid_value)
                    if field_name == "stack_config"
                    else cfg
                )
                if field_name != "stack_config":
                    invalid_config.stack_config.layer_config.layer_model_config.sampler_config = invalid_value
                with self.assertRaises(TypeError):
                    invalid_config.build()

    def test_layer_or_external_routing_never_allocates_a_shared_sampler(self):
        for mode in (
            RoutingInitializationMode.DISABLED,
            RoutingInitializationMode.LAYER,
        ):
            with self.subTest(mode=mode):
                config = self.model_preset(experts_routing_initialization_mode=mode)
                model = config.build()
                self.assertIsNone(model.shared_sampler)
                for layer in model.expert_stack:
                    self.assertEqual(
                        layer.model.sampler is None,
                        mode == RoutingInitializationMode.DISABLED,
                    )

    def test_stack_config_override_is_applied(self):
        c = self.model_preset(
            experts_routing_initialization_mode=RoutingInitializationMode.LAYER,
            experts_compute_expert_mixture_flag=True,
            experts_num_experts=6,
            experts_top_k=3,
            stack_num_layers=2,
            experts_stack_num_layers=2,
        )
        overrides = MixtureOfExpertsModelConfig(
            stack_config=replace(c.stack_config, num_layers=3)
        )

        model = MixtureOfExpertsModel(c, overrides)

        self.assertEqual(model.stack_config.num_layers, 3)
        hidden = torch.randn(10, c.input_dim)
        result_state = Layer.run_model_from_hidden(model, hidden)
        self.assertEqual(result_state.hidden.shape, (10, model.cfg.output_dim))

    def test_each_layer_derives_its_routing_width_from_the_concrete_leaf(self):
        for expert_type, width in ROUTES:
            with self.subTest(width=width):
                cfg = self.model_preset(expert_type=expert_type, experts_top_k=width)
                model = cfg.build()
                for layer in model.expert_stack:
                    self.assertEqual(layer.model.top_k, width)

    def test_shared_singleton_matches_layer_owned_singleton(self):
        models = []
        for mode in (RoutingInitializationMode.LAYER, RoutingInitializationMode.SHARED):
            with torch.random.fork_rng():
                torch.manual_seed(207)
                config = self.model_preset(
                    expert_type=DenseMixtureOfExpertsConfig,
                    experts_num_experts=1,
                    experts_stack_num_layers=1,
                    experts_routing_initialization_mode=mode,
                    experts_weighted_parameters_flag=True,
                    experts_compute_expert_mixture_flag=True,
                )
                models.append(config.build().eval())
        inputs = torch.randn(7, 8)
        local, shared = (Layer.run_model_from_hidden(model, inputs) for model in models)
        torch.testing.assert_close(shared.hidden, local.hidden)
        torch.testing.assert_close(shared.loss, local.loss)
        self.assertIsNone(shared.indices)

    def test_shared_loss_with_optional_stack_and_sampler_contributions(self):
        from unittest.mock import patch

        cfg = self.model_preset(
            experts_routing_initialization_mode=RoutingInitializationMode.SHARED
        )
        model = cfg.build()
        inputs = torch.randn(2, 8)
        for shared, stack in product(
            (None, torch.tensor(2.0)), (None, torch.tensor(3.0))
        ):
            with self.subTest(shared=shared, stack=stack):
                state = MixtureOfExpertsLayerState(hidden=inputs, loss=stack)
                with (
                    patch.object(
                        model.shared_sampler,
                        "sample_probabilities_and_indices",
                        return_value=(None, None, None, shared),
                    ),
                    patch.object(model.expert_stack, "forward", return_value=state),
                ):
                    result = Layer.run_model_from_hidden(model, inputs)
                if stack is None or shared is None:
                    self.assertIs(result.loss, shared if stack is None else stack)
                else:
                    torch.testing.assert_close(result.loss, torch.tensor(5.0))

    def test_forward_combines_existing_state_loss_with_shared_sampler_loss(self):
        cfg = self.model_preset(
            input_dim=4,
            output_dim=4,
            experts_top_k=2,
            experts_num_experts=4,
            experts_routing_initialization_mode=RoutingInitializationMode.SHARED,
            experts_compute_expert_mixture_flag=True,
            sampler_zero_centred_loss_weight=0.25,
            experts_stack_num_layers=1,
            stack_num_layers=1,
            stack_activation=ActivationOptions.DISABLED,
        )
        model = MixtureOfExpertsModel(cfg)
        initial_loss = torch.tensor(2.0)
        input_state = MixtureOfExpertsLayerState(
            hidden=torch.ones(5, cfg.input_dim),
            loss=initial_loss,
        )

        result_state = model(input_state)

        self.assertEqual(result_state.hidden.shape, (5, cfg.output_dim))
        self.assertIsNotNone(result_state.loss)
        self.assertGreater(result_state.loss.item(), initial_loss.item())

    def test_model_stacks_execute_across_routing_ownership_and_depths(self):
        for depth, position, (expert_type, width), mode, weighted in product(
            (1, 2, 3),
            ExpertWeightingPositionOptions,
            ROUTES,
            RoutingInitializationMode,
            FLAGS,
        ):
            with self.subTest(
                depth=depth,
                position=position,
                width=width,
                mode=mode,
                weighted=weighted,
            ):
                cfg = self.model_preset(
                    expert_type=expert_type,
                    experts_top_k=width,
                    experts_weighting_position_option=position,
                    experts_routing_initialization_mode=mode,
                    experts_weighted_parameters_flag=weighted,
                    experts_compute_expert_mixture_flag=True,
                    experts_stack_num_layers=depth,
                    stack_num_layers=depth,
                )
                model = cfg.build()
                self.assertIsInstance(model.expert_stack, LayerStack)
                inputs = torch.randn(10, cfg.input_dim)
                if mode == RoutingInitializationMode.DISABLED:
                    leaf = cfg.stack_config.layer_config.layer_model_config
                    probabilities, indices = self.external_routing_inputs(
                        inputs, leaf.sampler_config
                    )
                    state = MixtureOfExpertsLayerState(
                        hidden=inputs, probabilities=probabilities, indices=indices
                    )
                    result = model(state)
                else:
                    result = Layer.run_model_from_hidden(model, inputs)
                self.assertEqual(result.hidden.shape, (10, cfg.output_dim))
                self.assertEqual(result.loss.item(), 0.0)

    def test_forward_without_expert_mixture_expands_single_layer_output(self):
        num_experts = 6
        batch_size = 10

        for routing_initialization_mode in RoutingInitializationMode:
            for expert_type, top_k in ROUTES:
                message = f"Testing with routing_initialization_mode={routing_initialization_mode}, top_k={top_k}"
                with self.subTest(msg=message):
                    c = self.model_preset(
                        expert_type=expert_type,
                        experts_top_k=top_k,
                        experts_routing_initialization_mode=routing_initialization_mode,
                        experts_compute_expert_mixture_flag=False,
                        experts_num_experts=num_experts,
                        experts_stack_num_layers=1,
                    )
                    model = MixtureOfExpertsModel(c)
                    input = torch.randn(batch_size, c.input_dim)
                    probabilities = indices = None
                    if (
                        routing_initialization_mode
                        == RoutingInitializationMode.DISABLED
                    ):
                        leaf_cfg = c.stack_config.layer_config.layer_model_config
                        probabilities, indices = self.external_routing_inputs(
                            input, leaf_cfg.sampler_config
                        )
                    input_state = MixtureOfExpertsLayerState(
                        hidden=input,
                        probabilities=probabilities,
                        indices=indices,
                    )

                    result_state = model(input_state)

                    self.assertEqual(
                        result_state.hidden.shape,
                        (batch_size * top_k, c.output_dim),
                    )
                    self.assertEqual(result_state.loss.item(), 0.0)


class TestExpertAssignments(MixtureOfExpertsPresetMixin, unittest.TestCase):
    def test_token_expansion_and_assignment_reduction(self):
        for depth, (expert_type, width), position, weighted, reduced in product(
            (1, 2, 3), ROUTES, ExpertWeightingPositionOptions, FLAGS, FLAGS
        ):
            with self.subTest(
                depth=depth,
                width=width,
                position=position,
                weighted=weighted,
                reduced=reduced,
            ):
                cfg = self.preset(
                    expert_type=expert_type,
                    experts_top_k=width,
                    experts_weighting_position_option=position,
                    experts_weighted_parameters_flag=weighted,
                    experts_compute_expert_mixture_flag=reduced,
                    stack_num_layers=depth,
                )
                map_config = replace(
                    cfg,
                    weighted_parameters_flag=False,
                    compute_expert_mixture_flag=False,
                )
                reduce_config = replace(
                    cfg,
                    input_dim=6,
                    output_dim=8,
                    weighted_parameters_flag=True,
                    compute_expert_mixture_flag=True,
                    weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
                )
                mapper = map_config.build()
                reducer = reduce_config.build()
                inputs = torch.randn(10, 8)
                probabilities, indices = self.external_routing_inputs(
                    inputs, cfg.sampler_config
                )
                mapped, mask, map_loss = mapper(inputs, probabilities, indices)
                self.assertEqual(mapped.shape, (10 * width, 6))
                self.assertIsNone(mask)
                self.assertEqual(map_loss.item(), 0.0)
                output, returned_mask, reduce_loss = reducer.forward_assignments(
                    mapped, probabilities, indices, mask
                )
                self.assertEqual(output.shape, (10, 8))
                self.assertIsNone(returned_mask)
                self.assertEqual(reduce_loss.item(), 0.0)

    def test_expanded_rows_are_already_routed(self):
        # Distinguishable assignment values catch accidentally indexing inputs by token.
        for expert_type, width in ROUTES:
            with self.subTest(width=width):
                cfg = self.preset(
                    expert_type=expert_type,
                    experts_top_k=width,
                    input_dim=2,
                    output_dim=2,
                    stack_num_layers=1,
                    stack_activation=ActivationOptions.DISABLED,
                    experts_weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
                    experts_weighted_parameters_flag=True,
                    experts_compute_expert_mixture_flag=True,
                )
                model = cfg.build()
                with torch.no_grad():
                    for index, expert in enumerate(model.expert_modules):
                        expert[0].model.weight_params.copy_(torch.eye(2) * (index + 1))
                if expert_type is DenseMixtureOfExpertsConfig:
                    routes = torch.arange(6).expand(4, -1)
                    ids = None
                else:
                    routes = torch.tensor([[3, 5, 0], [4, 2, 1], [0, 2, 5], [1, 2, 3]])[
                        :, :width
                    ]
                    ids = routes
                probabilities = torch.linspace(0.1, 0.9, steps=4 * width).reshape(
                    4, width
                )
                assignments = torch.arange(16 * width, dtype=torch.float32).reshape(
                    -1, 4
                )[:, ::2]
                output, _, loss = model.forward_assignments(
                    assignments, probabilities, ids
                )
                scaled = assignments.reshape(4, width, 2) * (routes.unsqueeze(-1) + 1)
                expected = (scaled * probabilities.unsqueeze(-1)).sum(dim=1)
                torch.testing.assert_close(output, expected)
                self.assertEqual(loss.item(), 0.0)

    def test_forward_validator_rejects_invalid_runtime_inputs(self):
        cfg = self.preset(
            input_dim=6,
            output_dim=8,
            experts_top_k=3,
            experts_num_experts=6,
            experts_weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
            experts_weighted_parameters_flag=True,
            experts_compute_expert_mixture_flag=True,
        )
        model = cfg.build()
        input_batch = torch.randn(15, cfg.input_dim)
        probabilities = torch.rand(5, cfg.top_k)
        indices = torch.randint(0, cfg.num_experts, (5, cfg.top_k))

        cases = [
            ("input_batch", torch.randn(15), probabilities, indices, ValueError),
            (
                "input_batch",
                torch.randn(15, cfg.input_dim + 1),
                probabilities,
                indices,
                ValueError,
            ),
            ("probabilities", input_batch, [0.1, 0.2], indices, TypeError),
            (
                "probabilities",
                input_batch,
                torch.rand(5, cfg.top_k + 1),
                indices,
                ValueError,
            ),
            (
                "probabilities",
                torch.randn(14, cfg.input_dim),
                probabilities,
                indices,
                ValueError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.rand(5, cfg.top_k),
                TypeError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.randint(0, cfg.num_experts, (5, cfg.top_k + 1)),
                ValueError,
            ),
            (
                "indices",
                input_batch,
                probabilities,
                torch.full((5, cfg.top_k), cfg.num_experts),
                ValueError,
            ),
            (
                "indices",
                torch.randn(14, cfg.input_dim),
                probabilities,
                indices,
                ValueError,
            ),
        ]

        for field_name, batch, probs, route_indices, error_type in cases:
            with self.subTest(field_name=field_name):
                with self.assertRaises(error_type):
                    model.forward_assignments(batch, probs, route_indices)


class TestExpertCapacityHandler(unittest.TestCase):
    def handler(self, factor, behavior=DroppedTokenOptions.ZEROS):
        return ExpertCapacityHandler(
            SparseTopKMixtureOfExpertsConfig(
                capacity_factor=factor,
                num_experts=5,
                top_k=2,
                dropped_token_behavior=behavior,
            )
        )

    def test_within_capacity_returns_all_without_shuffling(self):
        positions = torch.tensor([3, 7])
        for factor in (0.0, 1.0, 1.5, 2.0):
            with self.subTest(factor=factor):
                state = torch.get_rng_state()
                retained, dropped = self.handler(factor).split(
                    positions, batch_size=10, training=True
                )
                torch.testing.assert_close(retained, positions)
                self.assertEqual(dropped.numel(), 0)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_overflow_splits_one_permutation_in_training(self):
        for factor in (0.5, 1.0, 1.5):
            with self.subTest(factor=factor), torch.random.fork_rng():
                capacity = math.ceil(10 * 2 / 5 * factor)
                positions = torch.arange(capacity + 2) * 3
                torch.manual_seed(9)
                expected = positions[torch.randperm(len(positions))]
                torch.manual_seed(9)
                retained, dropped = self.handler(factor).split(
                    positions, batch_size=10, training=True
                )
                torch.testing.assert_close(retained, expected[:capacity])
                torch.testing.assert_close(dropped, expected[capacity:])

    def test_reusing_handler_does_not_reuse_positions(self):
        handler = self.handler(0.5)
        handler.split(torch.arange(10), batch_size=10, training=True)
        positions = torch.tensor([10, 20, 30, 40])
        retained, dropped = handler.split(positions, batch_size=10, training=False)
        torch.testing.assert_close(retained, positions[:2])
        torch.testing.assert_close(dropped, positions[2:])
        retained, dropped = handler.split(positions[:1], batch_size=10, training=True)
        torch.testing.assert_close(retained, positions[:1])
        self.assertEqual(dropped.numel(), 0)

    def test_dropped_samples_match_fallback(self):
        inputs = torch.randn(4, 8)
        dropped_indices = torch.tensor([2, 3])
        for behavior in DroppedTokenOptions:
            with self.subTest(behavior=behavior):
                actual = self.handler(1.0, behavior).dropped_samples(
                    inputs, dropped_indices
                )
                expected = (
                    inputs[dropped_indices]
                    if behavior == DroppedTokenOptions.IDENTITY
                    else torch.zeros(2, 8)
                )
                torch.testing.assert_close(actual, expected)
