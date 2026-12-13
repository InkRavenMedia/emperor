import unittest

import torch

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    MixtureOfExpertsLayerState,
    RoutingInitializationMode,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.experts._routing.capacity import ExpertCapacityHandler
from emperor.experts._routing.weighting import ExpertWeightingHandler
from emperor.experts._token import TokenMixtureOfExperts
from emperor.experts._validation.model import MixtureOfExpertsModelValidator
from emperor.halting import HaltingHiddenStateModeOptions, StickBreakingConfig
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    Layer,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.sampler import RouterConfig, SamplerConfig
from unit.test_expert_behavioral_contracts import (
    _linear_stack,
    _mixture_config,
    _mixture_model_config,
    _sampler_config,
)


def _copy_expert_weights(
    model: TokenMixtureOfExperts,
    weights: tuple[torch.Tensor, ...],
) -> None:
    with torch.no_grad():
        for expert_stack, weight in zip(
            model.expert_modules,
            weights,
            strict=True,
        ):
            expert_stack[0].model.weight_params.copy_(weight)


def _router_config(input_dim: int = 7, num_experts: int = 2) -> RouterConfig:
    return RouterConfig(
        input_dim=input_dim,
        num_experts=num_experts,
        noisy_topk_flag=False,
        model_config=_linear_stack(input_dim, num_experts),
    )


def _owned_sampler_config(
    *,
    input_dim: int = 7,
    top_k: int = 1,
    num_experts: int = 2,
) -> SamplerConfig:
    config = _sampler_config(top_k=top_k, num_experts=num_experts)
    config.router_config = _router_config(input_dim, num_experts)
    return config


def _halting_expert_stack(dim: int = 2) -> LayerStackConfig:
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
            layer_model_config=LinearLayerConfig(bias_flag=True),
        ),
    )
    return LayerStackConfig(
        input_dim=dim,
        hidden_dim=dim,
        output_dim=dim,
        num_layers=2,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        shared_halting_config=StickBreakingConfig(
            input_dim=dim,
            threshold=1.0,
            ponder_cost_weight=1.0,
            min_steps=1,
            dropout_probability=0.0,
            hidden_state_mode=HaltingHiddenStateModeOptions.RAW,
            halting_gate_config=halting_gate_config,
        ),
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


class ExpertMutationContractTests(unittest.TestCase):
    def assert_exact_error(
        self,
        exception_type: type[Exception],
        expected_message: str,
        callback,
    ) -> None:
        with self.assertRaises(exception_type) as error:
            callback()
        self.assertEqual(str(error.exception), expected_message)

    def test_dense_map_uses_sample_major_order_and_explicit_overrides(
        self,
    ) -> None:
        config = _mixture_config()
        config.routing_initialization_mode = RoutingInitializationMode.LAYER
        overrides = DenseMixtureOfExpertsConfig(
            weighted_parameters_flag=False,
            compute_expert_mixture_flag=False,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
        )
        model = config.build(overrides)
        self.assertEqual(
            config.routing_initialization_mode, RoutingInitializationMode.LAYER
        )
        self.assertTrue(config.compute_expert_mixture_flag)
        weights = (
            torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
            torch.tensor([[0.0, 1.0], [3.0, 0.0]]),
        )
        _copy_expert_weights(model, weights)
        inputs = torch.tensor([[1.0, 2.0], [-1.0, 3.0]], requires_grad=True)
        probabilities = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
        expected = torch.stack(
            (
                inputs.detach()[0] @ weights[0],
                inputs.detach()[0] @ weights[1],
                inputs.detach()[1] @ weights[0],
                inputs.detach()[1] @ weights[1],
            )
        )

        output, _skip_mask, loss = model(
            inputs, probabilities=probabilities, indices=None
        )

        torch.testing.assert_close(output, expected)
        self.assertFalse(model.cfg.weighted_parameters_flag)
        self.assertFalse(model.compute_expert_mixture_flag)
        self.assertEqual(
            model.routing_initialization_mode,
            RoutingInitializationMode.DISABLED,
        )
        self.assertIsNone(model.sampler)
        self.assertEqual(loss.item(), 0.0)
        output.square().sum().backward()
        self.assertGreater(inputs.grad.abs().sum().item(), 0.0)

    def test_reduce_preserves_unforced_explicit_overrides(self) -> None:
        config = _mixture_config()
        config.weighted_parameters_flag = False
        config.compute_expert_mixture_flag = False
        config.weighting_position_option = ExpertWeightingPositionOptions.BEFORE_EXPERTS
        config.routing_initialization_mode = RoutingInitializationMode.LAYER
        overrides = DenseMixtureOfExpertsConfig(
            input_dim=3,
            output_dim=3,
            compute_expert_mixture_flag=True,
            weighted_parameters_flag=True,
            weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
        )
        model = config.build(overrides)
        self.assertEqual(model.input_dim, 3)
        self.assertEqual(model.output_dim, 3)
        self.assertTrue(model.cfg.weighted_parameters_flag)
        self.assertTrue(model.compute_expert_mixture_flag)
        self.assertEqual(
            model.cfg.weighting_position_option,
            ExpertWeightingPositionOptions.AFTER_EXPERTS,
        )
        self.assertEqual(
            model.routing_initialization_mode,
            RoutingInitializationMode.DISABLED,
        )

        self.assertFalse(config.weighted_parameters_flag)
        self.assertFalse(config.compute_expert_mixture_flag)
        self.assertEqual(
            config.weighting_position_option,
            ExpertWeightingPositionOptions.BEFORE_EXPERTS,
        )
        self.assertEqual(
            config.routing_initialization_mode, RoutingInitializationMode.LAYER
        )

    def test_sparse_reduce_restores_routing_order_before_exact_weighted_sum(
        self,
    ) -> None:
        model = _mixture_config(top_k=2, num_experts=3).build()
        weights = (
            torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
            torch.tensor([[0.0, 1.0], [3.0, 0.0]]),
            torch.tensor([[2.0, -1.0], [1.0, 1.0]]),
        )
        _copy_expert_weights(model, weights)
        flattened_map_output = torch.tensor(
            [[1.0, 2.0], [4.0, -2.0], [-1.0, 3.0], [2.0, 5.0]],
            requires_grad=True,
        )
        probabilities = torch.tensor([[0.2, 0.8], [0.3, 0.7]])
        indices = torch.tensor([[2, 0], [1, 2]])
        expected_rows = torch.stack(
            [
                flattened_map_output.detach()[row] @ weights[expert_index.item()]
                for row, expert_index in enumerate(indices.flatten())
            ]
        )
        expected = (
            (expected_rows * probabilities.flatten()[:, None])
            .reshape(2, 2, 2)
            .sum(dim=1)
        )

        output, _skip_mask, loss = model.forward_assignments(
            flattened_map_output,
            probabilities=probabilities,
            indices=indices,
        )

        torch.testing.assert_close(output, expected)
        self.assertEqual(loss.item(), 0.0)
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(flattened_map_output.grad).all())
        self.assertGreater(flattened_map_output.grad.abs().sum().item(), 0.0)

    def test_sparse_reduce_does_not_execute_an_unselected_expert(self) -> None:
        model = _mixture_config(top_k=1, num_experts=3).build()
        weights = (
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([[2.0, 0.0], [0.0, 3.0]]),
            torch.tensor([[4.0, 0.0], [0.0, 5.0]]),
        )
        _copy_expert_weights(model, weights)
        inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

        output, _skip_mask, loss = model.forward_assignments(
            inputs,
            probabilities=torch.ones(2),
            indices=torch.tensor([0, 1]),
        )

        expected = torch.stack((inputs.detach()[0], inputs.detach()[1] @ weights[1]))
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        self.assertEqual(loss.item(), 0.0)
        output.sum().backward()
        for selected_expert in model.expert_modules[:2]:
            gradient = selected_expert[0].model.weight_params.grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(), 0.0)
        self.assertIsNone(model.expert_modules[2][0].model.weight_params.grad)

    def test_sparse_forward_rejects_duplicate_expert_ids_per_sample(self) -> None:
        model = _mixture_config(top_k=2, num_experts=3).build()

        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must contain distinct expert ids for each "
            "input sample in sparse MixtureOfExperts routing, received duplicate "
            "expert ids in sample rows [0].",
            lambda: model(
                torch.tensor([[1.0, 2.0]]),
                probabilities=torch.tensor([[0.25, 0.75]]),
                indices=torch.tensor([[0, 0]]),
            ),
        )

    def test_sparse_forward_detects_a_duplicate_after_the_first_route(self) -> None:
        model = _mixture_config(top_k=3, num_experts=4).build()

        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must contain distinct expert ids for each "
            "input sample in sparse MixtureOfExperts routing, received duplicate "
            "expert ids in sample rows [0].",
            lambda: model(
                torch.tensor([[1.0, 2.0]]),
                probabilities=torch.tensor([[0.2, 0.3, 0.5]]),
                indices=torch.tensor([[0, 2, 2]]),
            ),
        )

    def test_sparse_forward_rejects_an_empty_input_batch(self) -> None:
        model = _mixture_config(top_k=1, num_experts=2).build()

        self.assert_exact_error(
            ValueError,
            "Input Error: MixtureOfExperts requires at least one input sample, "
            "received input shape (0, 2).",
            lambda: model(
                torch.empty(0, 2),
                probabilities=torch.empty(0),
                indices=torch.empty(0, dtype=torch.long),
            ),
        )

    def test_top_k_one_column_routing_preserves_samples_and_gradients(self) -> None:
        config = _mixture_config(
            input_dim=1,
            output_dim=1,
            top_k=1,
            num_experts=3,
        )
        config.capacity_factor = 1.0
        model = config.build()
        _copy_expert_weights(
            model,
            (
                torch.tensor([[2.0]]),
                torch.tensor([[3.0]]),
                torch.tensor([[5.0]]),
            ),
        )
        inputs = torch.tensor([[2.0], [5.0]], requires_grad=True)

        output, _skip_mask, loss = model(
            inputs,
            probabilities=torch.tensor([[0.25], [0.75]]),
            indices=torch.tensor([[1], [0]]),
        )

        torch.testing.assert_close(
            output,
            torch.tensor([[1.5], [7.5]]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(loss.item(), 0.0)

        output.sum().backward()

        torch.testing.assert_close(
            inputs.grad,
            torch.tensor([[0.75], [1.5]]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.expert_modules[0][0].model.weight_params.grad,
            torch.tensor([[3.75]]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.expert_modules[1][0].model.weight_params.grad,
            torch.tensor([[0.5]]),
            rtol=0,
            atol=0,
        )
        self.assertIsNone(model.expert_modules[2][0].model.weight_params.grad)

    def test_capacity_boundary_keeps_one_and_public_forward_keeps_dropped_row(
        self,
    ) -> None:
        handler = ExpertCapacityHandler(
            SparseTopKMixtureOfExpertsConfig(
                capacity_factor=0.5,
                num_experts=4,
                top_k=1,
                dropped_token_behavior=DroppedTokenOptions.ZEROS,
            )
        )
        torch.manual_seed(7)
        kept, dropped = handler.split(
            torch.tensor([0, 1]),
            batch_size=4,
            training=True,
        )
        self.assertEqual(handler.top_k, 1)
        self.assertEqual(kept.numel(), 1)
        self.assertEqual(dropped.numel(), 1)
        self.assertEqual(
            set(torch.cat((kept, dropped)).tolist()),
            {0, 1},
        )

        config = _mixture_config(
            input_dim=1,
            output_dim=1,
            top_k=1,
            num_experts=2,
        )
        config.capacity_factor = 1.0
        model = config.build()
        _copy_expert_weights(model, (torch.tensor([[2.0]]), torch.tensor([[3.0]])))
        torch.manual_seed(11)
        output, _, _ = model(
            torch.tensor([[2.0], [5.0]]),
            probabilities=torch.ones(2),
            indices=torch.zeros(2, dtype=torch.long),
        )

        self.assertEqual(output.shape, (2, 1))
        self.assertEqual(torch.count_nonzero(output).item(), 1)
        self.assertIn(output.abs().sum().item(), (4.0, 10.0))

    def test_training_capacity_preserves_the_exact_seeded_permutation(self) -> None:
        capacity = ExpertCapacityHandler(
            SparseTopKMixtureOfExpertsConfig(
                capacity_factor=1.0,
                num_experts=2,
                top_k=1,
                dropped_token_behavior=DroppedTokenOptions.ZEROS,
            )
        )
        token_indices = torch.arange(4)
        seed = 19
        torch.manual_seed(seed)
        expected_shuffle = torch.randperm(token_indices.numel())
        torch.manual_seed(seed)

        retained, dropped = capacity.split(
            token_indices,
            batch_size=4,
            training=True,
        )

        torch.testing.assert_close(torch.cat((retained, dropped)), expected_shuffle)

    def test_evaluation_capacity_shuffle_preserves_meta_device(self) -> None:
        capacity = ExpertCapacityHandler(
            SparseTopKMixtureOfExpertsConfig(
                capacity_factor=1.0,
                num_experts=4,
                top_k=1,
                dropped_token_behavior=DroppedTokenOptions.ZEROS,
            )
        )
        token_indices = torch.empty(2, dtype=torch.long, device="meta")

        kept, dropped = capacity.split(
            token_indices,
            batch_size=4,
            training=False,
        )

        self.assertEqual(kept.device.type, "meta")
        self.assertEqual(dropped.device.type, "meta")

    def test_map_preserves_unforced_caller_overrides(self) -> None:
        overrides = SparseTopKMixtureOfExpertsConfig(capacity_factor=1.5)
        config = _mixture_config(top_k=1, num_experts=2)
        config.weighted_parameters_flag = False
        config.compute_expert_mixture_flag = False
        model = config.build(overrides)
        self.assertEqual(model.cfg.capacity_factor, 1.5)
        self.assertEqual(config.capacity_factor, 0.0)
        self.assertFalse(model.cfg.weighted_parameters_flag)
        self.assertFalse(model.compute_expert_mixture_flag)
        self.assertEqual(
            model.routing_initialization_mode,
            RoutingInitializationMode.DISABLED,
        )
        self.assertEqual(overrides.capacity_factor, 1.5)

    def test_capacity_limit_is_scoped_to_the_current_expert(self) -> None:
        capacity = ExpertCapacityHandler(_mixture_config(top_k=1, num_experts=2))
        capacity.capacity_factor = 1.0
        torch.manual_seed(13)
        kept, dropped = capacity.split(
            torch.tensor([0, 1, 2]), batch_size=2, training=True
        )
        self.assertEqual((kept.numel(), dropped.numel()), (1, 2))
        kept, dropped = capacity.split(torch.tensor([7]), batch_size=2, training=True)
        self.assertEqual(kept.tolist(), [7])
        self.assertEqual(dropped.numel(), 0)

    def test_reduce_uses_all_assignments_after_overflow_on_the_same_bank(self) -> None:
        config = _mixture_config(input_dim=1, output_dim=1, top_k=1, num_experts=2)
        config.capacity_factor = 0.5
        model = config.build().eval()
        _copy_expert_weights(model, (torch.tensor([[2.0]]), torch.tensor([[3.0]])))
        inputs = torch.arange(1, 5, dtype=torch.float32).unsqueeze(1).requires_grad_()
        probabilities = torch.ones(4)
        outputs, _, _ = model(inputs, probabilities, torch.ones(4, dtype=torch.long))
        torch.testing.assert_close(
            outputs.flatten(), torch.tensor([3.0, 0.0, 0.0, 0.0])
        )
        reduced, _, _ = model.forward_assignments(
            inputs, probabilities, torch.tensor([0, 0, 1, 1])
        )
        torch.testing.assert_close(
            reduced.flatten(), torch.tensor([2.0, 4.0, 9.0, 12.0])
        )
        reduced.sum().backward()
        torch.testing.assert_close(
            inputs.grad.flatten(), torch.tensor([2.0, 2.0, 3.0, 3.0])
        )

    def test_capacity_keeps_a_later_within_capacity_expert_aligned(self) -> None:
        config = _mixture_config(
            input_dim=1,
            output_dim=1,
            top_k=1,
            num_experts=3,
        )
        config.capacity_factor = 1.0
        model = config.build()
        _copy_expert_weights(
            model,
            (
                torch.tensor([[2.0]]),
                torch.tensor([[3.0]]),
                torch.tensor([[5.0]]),
            ),
        )
        torch.manual_seed(11)

        output, _skip_mask, loss = model(
            torch.tensor([[2.0], [5.0], [7.0]]),
            probabilities=torch.tensor([0.1, 0.9, 0.5]),
            indices=torch.tensor([0, 0, 1]),
        )

        torch.testing.assert_close(
            output,
            torch.tensor([[0.0], [9.0], [10.5]]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(loss.item(), 0.0)

    def test_capacity_shuffle_keeps_probabilities_aligned_after_restoring_order(
        self,
    ) -> None:
        config = _mixture_config(
            input_dim=1,
            output_dim=1,
            top_k=1,
            num_experts=2,
        )
        config.capacity_factor = 1.0
        model = config.build()
        _copy_expert_weights(model, (torch.tensor([[1.0]]), torch.tensor([[1.0]])))
        torch.manual_seed(11)

        output, _, _ = model(
            torch.tensor([[2.0], [5.0]]),
            probabilities=torch.tensor([0.1, 0.9]),
            indices=torch.tensor([0, 0]),
        )

        torch.testing.assert_close(
            output,
            torch.tensor([[0.0], [4.5]]),
            rtol=0,
            atol=0,
        )

    def test_capacity_empty_outputs_and_shuffle_preserve_meta_device(self) -> None:
        capacity = ExpertCapacityHandler(
            SparseTopKMixtureOfExpertsConfig(
                capacity_factor=0.0,
                num_experts=2,
                top_k=1,
                dropped_token_behavior=DroppedTokenOptions.ZEROS,
            )
        )
        meta_indices = torch.empty(0, dtype=torch.long, device="meta")
        kept, dropped = capacity.split(meta_indices, batch_size=0, training=False)
        self.assertEqual(kept.device.type, "meta")
        self.assertEqual(dropped.device.type, "meta")
        self.assertEqual(kept.dtype, torch.long)
        self.assertEqual(dropped.dtype, torch.long)

        capacity.capacity_factor = 1.0
        capacity.num_experts = 4
        torch.manual_seed(5)
        kept, dropped = capacity.split(
            torch.empty(2, dtype=torch.long, device="meta"),
            batch_size=4,
            training=True,
        )
        self.assertEqual(kept.device.type, "meta")
        self.assertEqual(dropped.device.type, "meta")

    def test_dense_and_reduce_rows_preserve_dtype_and_device_metadata(self) -> None:
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                bank = _mixture_config().build().expert_modules.double().to(device)
                probabilities = torch.ones(2, 2, dtype=torch.float64, device=device)
                samples = torch.ones(2, 2, dtype=torch.float64, device=device)
                dense, _ = bank(samples, probabilities)
                reduced, _ = bank.forward_assignments(dense, probabilities)
                for rows in (dense, reduced):
                    self.assertEqual(tuple(rows.shape), (4, 2))
                    self.assertEqual(rows.dtype, torch.float64)
                    self.assertEqual(rows.device.type, device)

    def test_expert_stack_and_owned_router_use_outer_input_dimension(self) -> None:
        config = _mixture_config()
        config.expert_model_config = _linear_stack(7, 9)
        model = config.build()
        for expert in model.expert_modules:
            self.assertEqual(expert.input_dim, 2)
            self.assertEqual(expert.output_dim, 2)
            self.assertEqual(expert[0].input_dim, 2)
            self.assertEqual(expert[0].output_dim, 2)

        owned_config = _mixture_config(top_k=1, num_experts=2)
        owned_config.routing_initialization_mode = RoutingInitializationMode.LAYER
        owned_config.sampler_config = _owned_sampler_config()
        owned = owned_config.build()
        self.assertIsNotNone(owned.sampler)
        self.assertIsNotNone(owned.sampler.router)
        self.assertEqual(owned.sampler.router.input_dim, 2)

    def test_model_preserves_input_loss_and_shared_router_uses_model_input_dim(
        self,
    ) -> None:
        model = _mixture_model_config().build()
        self.assertEqual(model.output_dim, 2)
        state = MixtureOfExpertsLayerState(
            hidden=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            probabilities=torch.ones(2),
            indices=torch.tensor([0, 1]),
            loss=torch.tensor(2.0),
        )

        result = model(state)

        self.assertEqual(result.loss.item(), 2.0)

        shared_config = _mixture_model_config()
        leaf = shared_config.stack_config.layer_config.layer_model_config
        leaf.routing_initialization_mode = RoutingInitializationMode.SHARED
        leaf.sampler_config = _owned_sampler_config()
        shared = shared_config.build()
        self.assertIsNotNone(shared.shared_sampler)
        self.assertIsNotNone(shared.shared_sampler.router)
        self.assertEqual(shared.shared_sampler.router.input_dim, 2)

    def test_nested_real_expert_auxiliary_losses_are_summed(self) -> None:
        outer_config = _mixture_config(top_k=1, num_experts=2)
        outer_config.expert_model_config = _halting_expert_stack()
        model = outer_config.build()
        model.eval()

        inputs = torch.tensor([[1.0, 2.0], [3.0, -1.0], [2.0, 0.5], [-2.0, 4.0]])
        indices = torch.tensor([0, 1, 0, 1])
        probabilities = torch.ones(4)
        expected_loss = inputs.new_zeros(())
        for expert_index, expert_stack in enumerate(model.expert_modules):
            expert_state = Layer.run_model_from_hidden(
                expert_stack,
                inputs[indices == expert_index],
            )
            self.assertIsNotNone(expert_state.loss)
            self.assertGreater(expert_state.loss.item(), 0.0)
            expected_loss = expected_loss + expert_state.loss

        _, _, loss = model(
            inputs,
            probabilities=probabilities,
            indices=indices,
        )

        torch.testing.assert_close(loss, expected_loss)
        self.assertGreater(loss.item(), 0.0)

    def test_exact_configuration_validation_errors(self) -> None:
        invalid_fields = {
            "expert_model_config": (
                "Configuration Error: 'expert_model_config' must be of type "
                "LayerStackConfig or RecurrentCompositionConfig, received type object"
            ),
            "weighting_position_option": (
                "weighting_position_option must be ExpertWeightingPositionOptions "
                "for SparseTopKMixtureOfExpertsConfig, got object"
            ),
            "routing_initialization_mode": (
                "routing_initialization_mode must be RoutingInitializationMode "
                "for SparseTopKMixtureOfExpertsConfig, got object"
            ),
            "dropped_token_behavior": (
                "Configuration Error: 'dropped_token_behavior' must be of type "
                "DroppedTokenOptions, received type object"
            ),
        }
        for field_name, expected_message in invalid_fields.items():
            with self.subTest(field=field_name):
                config = _mixture_config(top_k=1)
                setattr(config, field_name, object())
                self.assert_exact_error(TypeError, expected_message, config.build)

        for field_name in ("input_dim", "output_dim", "top_k", "num_experts"):
            with self.subTest(field=field_name):
                config = _mixture_config(top_k=1)
                setattr(config, field_name, 0)
                self.assert_exact_error(
                    ValueError,
                    f"Configuration Error: '{field_name}' must be a positive integer, "
                    "received 0.",
                    config.build,
                )

        config = _mixture_config(top_k=1)
        for width in (2, 3):
            config.top_k = width
            self.assert_exact_error(
                ValueError,
                "Configuration Error: 'top_k' must be less than 'num_experts' for "
                f"sparse MixtureOfExperts, received top_k={width}, num_experts=2.",
                config.build,
            )
        config.top_k = 1
        config.capacity_factor = -0.25
        self.assert_exact_error(
            ValueError,
            "Configuration Error: 'capacity_factor' must be >= 0.0, received -0.25",
            config.build,
        )
        config.capacity_factor = 0.5
        config.output_dim = 3
        self.assert_exact_error(
            ValueError,
            "Configuration Error: 'input_dim' must equal 'output_dim' when "
            "'capacity_factor' > 0.0, because dropped tokens pass through as "
            "identity and must match the expert output shape. Got "
            "input_dim=2, output_dim=3",
            config.build,
        )

    def test_exact_owned_routing_and_model_validation_errors(self) -> None:
        config = _mixture_config(top_k=1)
        config.routing_initialization_mode = RoutingInitializationMode.LAYER
        for invalid in (None, object()):
            config.sampler_config = invalid
            self.assert_exact_error(
                TypeError,
                "Configuration Error: 'sampler_config' must be of type SamplerConfig "
                f"when 'routing_initialization_mode' is LAYER, received type {type(invalid).__name__}",
                config.build,
            )

        wrapper = _mixture_model_config().build()
        wrapper.cfg = object()
        self.assert_exact_error(
            TypeError,
            "Configuration Error: `cfg` must be of type "
            "MixtureOfExpertsModelConfig, received type object",
            lambda: MixtureOfExpertsModelValidator.validate_cfg_type(wrapper),
        )
        wrapper.cfg = _mixture_model_config()
        wrapper.stack_config = object()
        self.assert_exact_error(
            TypeError,
            "Configuration Error: 'stack_config' must be of type LayerStackConfig, "
            "received type object",
            lambda: MixtureOfExpertsModelValidator.validate_stack_config_type(wrapper),
        )
        shared = _mixture_model_config()
        leaf = shared.stack_config.layer_config.layer_model_config
        leaf.routing_initialization_mode = RoutingInitializationMode.SHARED
        leaf.sampler_config = object()
        self.assert_exact_error(
            TypeError,
            "Shared token routing requires sampler_config to be a SamplerConfig.",
            shared.build,
        )

    def test_router_type_errors_for_layer_and_shared_ownership(self) -> None:
        config = _mixture_config(top_k=1)
        config.routing_initialization_mode = RoutingInitializationMode.LAYER
        config.sampler_config = _sampler_config()
        shared = _mixture_model_config()
        leaf = shared.stack_config.layer_config.layer_model_config
        leaf.routing_initialization_mode = RoutingInitializationMode.SHARED
        leaf.sampler_config = config.sampler_config
        for invalid in (None, object()):
            config.sampler_config.router_config = invalid
            self.assert_exact_error(
                TypeError,
                "Configuration Error: 'sampler_config.router_config' must be of type "
                "RouterConfig when 'routing_initialization_mode' is LAYER, received "
                f"type {type(invalid).__name__}",
                config.build,
            )
            self.assert_exact_error(
                TypeError,
                "Shared sampler_config.router_config must be a RouterConfig.",
                shared.build,
            )

    def test_exact_runtime_validation_errors_and_singleton_boundaries(self) -> None:
        model = _mixture_config(top_k=1, num_experts=2).build()
        self.assert_exact_error(
            TypeError,
            "Input Error: 'input_batch' must be a Tensor for MixtureOfExperts, "
            "received list.",
            lambda: model.VALIDATOR.validate_input_batch(model, []),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: MixtureOfExperts expects a 2D input tensor "
            "(batch_size, input_dim), received a 1D tensor with shape (2,).",
            lambda: model.VALIDATOR.validate_input_batch(model, torch.ones(2)),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: input feature dimension must match 'input_dim' for "
            "MixtureOfExperts, received input_dim=2 and input shape (3, 4).",
            lambda: model.VALIDATOR.validate_input_batch(model, torch.ones(3, 4)),
        )

        self.assert_exact_error(
            TypeError,
            "Input Error: 'probabilities' must be a Tensor for MixtureOfExperts, "
            "received list.",
            lambda: model.VALIDATOR.validate_probabilities(model, torch.ones(3, 2), []),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'probabilities' batch dimension must match input_batch, "
            "received probabilities shape (2,) and input_batch shape (3, 2).",
            lambda: model.VALIDATOR.validate_probabilities(
                model, torch.ones(3, 2), torch.ones(2)
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'probabilities' routing dimension must match top_k, "
            "received top_k=1 and probabilities shape (3, 2).",
            lambda: model.VALIDATOR.validate_probabilities(
                model, torch.ones(3, 2), torch.ones(3, 2)
            ),
        )
        model.VALIDATOR.validate_probabilities(
            model,
            torch.ones(3, 2),
            torch.ones(3, 1),
        )

        self.assert_exact_error(
            TypeError,
            "Input Error: 'indices' must contain integer expert ids for "
            "MixtureOfExperts, received dtype torch.float32.",
            lambda: model.VALIDATOR.validate_indices_dtype_and_range(
                model, torch.tensor([0.0])
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' values must be in [0, num_experts), received "
            "num_experts=2 and indices range [2, 2].",
            lambda: model.VALIDATOR.validate_indices_dtype_and_range(
                model, torch.tensor([2])
            ),
        )
        model.VALIDATOR.validate_indices_dtype_and_range(
            model,
            torch.empty(0, dtype=torch.long),
        )

        external_message = (
            "`probabilities` and `indices` must both be None when the "
            "MixtureOfExperts layer owns routing. Providing external routing "
            "inputs where they are not expected is not allowed."
        )
        self.assert_exact_error(
            ValueError,
            external_message,
            lambda: (
                model.VALIDATOR.validate_external_probabilities_are_not_given(
                    torch.ones(1), None
                )
            ),
        )
        self.assert_exact_error(
            ValueError,
            external_message,
            lambda: (
                model.VALIDATOR.validate_external_probabilities_are_not_given(
                    None, torch.zeros(1, dtype=torch.long)
                )
            ),
        )

        model.routing_initialization_mode = RoutingInitializationMode.LAYER
        self.assert_exact_error(
            ValueError,
            external_message,
            lambda: model.VALIDATOR.validate_external_routing_inputs(
                model, torch.ones(1), None
            ),
        )
        self.assert_exact_error(
            ValueError,
            external_message,
            lambda: model.VALIDATOR.validate_external_routing_inputs(
                model, None, torch.zeros(1, dtype=torch.long)
            ),
        )

        self.assert_exact_error(
            ValueError,
            "Expert weighting requires routing probabilities.",
            lambda: model.expert_modules.weighting.apply_after(torch.ones(1, 2), None),
        )

    def test_exact_indices_and_reduce_delegated_validation_errors(self) -> None:
        model = _mixture_config(top_k=1, num_experts=2).build()
        inputs = torch.ones(3, 2)
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must be a 1D or 2D tensor for "
            "MixtureOfExperts, received a 3D tensor with shape (3, 1, 1).",
            lambda: model.VALIDATOR.validate_indices(
                model, inputs, torch.zeros(3, 1, 1, dtype=torch.long)
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' batch dimension must match input_batch, "
            "received indices shape (2,) and input_batch shape (3, 2).",
            lambda: model.VALIDATOR.validate_indices(
                model, inputs, torch.zeros(2, dtype=torch.long)
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' routing dimension must match top_k, received "
            "top_k=1 and indices shape (3, 2).",
            lambda: model.VALIDATOR.validate_indices(
                model, inputs, torch.zeros(3, 2, dtype=torch.long)
            ),
        )

        reduced = _mixture_config(top_k=2, num_experts=3).build()
        reduced_inputs = torch.ones(4, 2)
        self.assert_exact_error(
            ValueError,
            "Input Error: 'probabilities' must be a 1D or 2D tensor for "
            "MixtureOfExperts, received a 3D tensor with shape (2, 2, 1).",
            lambda: reduced.forward_assignments(
                reduced_inputs,
                torch.ones(2, 2, 1),
                torch.tensor([[0, 1], [1, 2]]),
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'probabilities' routing dimension must match top_k, "
            "received top_k=2 and probabilities shape (4, 1).",
            lambda: reduced.forward_assignments(
                reduced_inputs,
                torch.ones(4, 1),
                torch.tensor([[0, 1], [1, 2]]),
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must be a 1D or 2D tensor for "
            "MixtureOfExperts, received a 3D tensor with shape (2, 2, 1).",
            lambda: reduced.forward_assignments(
                reduced_inputs,
                torch.ones(2, 2),
                torch.zeros(2, 2, 1, dtype=torch.long),
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' routing dimension must match top_k, received "
            "top_k=2 and indices shape (4, 1).",
            lambda: reduced.forward_assignments(
                reduced_inputs,
                torch.ones(2, 2),
                torch.zeros(4, 1, dtype=torch.long),
            ),
        )

    def test_unsupported_routing_modes_fail_before_sampler_and_experts(self) -> None:
        config = _mixture_config(top_k=1)
        config.routing_initialization_mode = RoutingInitializationMode.LAYER
        config.sampler_config = _owned_sampler_config(input_dim=2)
        model = config.build()
        executed = []
        for child in (model.sampler.router, *model.expert_modules):
            child.register_forward_pre_hook(
                lambda module, args: executed.append(module)
            )

        inputs = torch.ones(3, 2)
        with self.assertRaisesRegex(ValueError, "Causal prefix"):
            model(inputs, causal_prefix_flag=True)
        with self.assertRaisesRegex(ValueError, "require external routing"):
            model(inputs, preassigned=True)
        self.assertEqual(executed, [])

    def test_sparse_bank_requires_ids_for_preassigned_rows(self) -> None:
        bank = _mixture_config(top_k=1).build().expert_modules
        with self.assertRaisesRegex(ValueError, "requires expert indices"):
            bank.forward_assignments(torch.ones(3, 2), torch.ones(3))

    def test_output_weighting_leaves_expert_inputs_untouched(self) -> None:
        handler = ExpertWeightingHandler(_mixture_config())
        rows = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
        weights = torch.tensor([0.25, 0.75])
        self.assertIs(handler.apply_before(rows, weights), rows)
        torch.testing.assert_close(
            handler.apply_after(rows, weights), rows * weights[:, None]
        )

    def test_layer_owned_routing_rejects_each_single_external_input(self) -> None:
        model = _mixture_config(top_k=1, num_experts=2).build()
        model.routing_initialization_mode = RoutingInitializationMode.LAYER
        message = (
            "`probabilities` and `indices` must both be None when the "
            "MixtureOfExperts layer owns routing. Providing external routing "
            "inputs where they are not expected is not allowed."
        )
        self.assert_exact_error(
            ValueError,
            message,
            lambda: model.VALIDATOR.validate_external_routing_inputs(
                model, torch.ones(1), None
            ),
        )
        self.assert_exact_error(
            ValueError,
            message,
            lambda: model.VALIDATOR.validate_external_routing_inputs(
                model, None, torch.zeros(1, dtype=torch.long)
            ),
        )

    def test_exact_external_and_reduce_validation_errors(self) -> None:
        sparse = _mixture_config(top_k=1, num_experts=2).build()
        self.assert_exact_error(
            ValueError,
            "Missing input: 'probabilities' must be supplied when external routing "
            "is used by MixtureOfExperts.",
            lambda: sparse.VALIDATOR.validate_external_routing_inputs(
                sparse, None, torch.tensor([0])
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Missing input: 'indices' must be supplied when external sparse routing "
            "is used by MixtureOfExperts.",
            lambda: sparse.VALIDATOR.validate_external_routing_inputs(
                sparse, torch.ones(1), None
            ),
        )
        dense = _mixture_config().build()
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must be None for dense MixtureOfExperts routing.",
            lambda: dense.VALIDATOR.validate_external_routing_inputs(
                dense,
                torch.ones(1, 2),
                torch.tensor([[0, 1]]),
            ),
        )

        reduced = _mixture_config(top_k=2, num_experts=3).build()
        inputs = torch.ones(4, 2)
        self.assert_exact_error(
            ValueError,
            "Input Error: 'probabilities' must contain one routing weight per "
            "flattened reduce input sample, received probabilities shape (3, 2) "
            "and input_batch shape (4, 2).",
            lambda: reduced.forward_assignments(
                inputs,
                torch.ones(3, 2),
                torch.tensor([[0, 1], [1, 2]]),
            ),
        )
        self.assert_exact_error(
            ValueError,
            "Input Error: 'indices' must contain one expert id per flattened "
            "reduce input sample, received indices shape (3, 2) and input_batch "
            "shape (4, 2).",
            lambda: reduced.forward_assignments(
                inputs,
                torch.ones(2, 2),
                torch.tensor([[0, 1], [1, 2], [2, 0]]),
            ),
        )

        handler = ExpertWeightingHandler(_mixture_config(top_k=1, num_experts=2))
        self.assert_exact_error(
            ValueError,
            "Expert weighting requires routing probabilities.",
            lambda: handler.apply_after(torch.ones(1, 2), None),
        )


if __name__ == "__main__":
    unittest.main()
