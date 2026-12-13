import copy
import unittest

import pytest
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
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
    NormalizationOptions,
    RecurrentLayerConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.sampler import RouterConfig, SamplerConfig


def _linear_stack(input_dim: int = 2, output_dim: int = 2) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=max(input_dim, output_dim),
        output_dim=output_dim,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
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


def _sparse_mixture_config(
    *,
    top_k: int = 2,
    num_experts: int = 3,
    weighting_position: ExpertWeightingPositionOptions = (
        ExpertWeightingPositionOptions.AFTER_EXPERTS
    ),
    expert_model_config=None,
) -> SparseTopKMixtureOfExpertsConfig:
    return SparseTopKMixtureOfExpertsConfig(
        input_dim=2,
        output_dim=2,
        top_k=top_k,
        num_experts=num_experts,
        capacity_factor=0.0,
        dropped_token_behavior=DroppedTokenOptions.ZEROS,
        compute_expert_mixture_flag=True,
        weighted_parameters_flag=True,
        weighting_position_option=weighting_position,
        routing_initialization_mode=RoutingInitializationMode.DISABLED,
        sampler_config=None,
        expert_model_config=expert_model_config or _linear_stack(),
    )


def _dense_mixture_config(
    *, num_experts=2, weighting_position=ExpertWeightingPositionOptions.AFTER_EXPERTS
):
    return DenseMixtureOfExpertsConfig(
        input_dim=2,
        output_dim=2,
        num_experts=num_experts,
        compute_expert_mixture_flag=True,
        weighted_parameters_flag=True,
        weighting_position_option=weighting_position,
        routing_initialization_mode=RoutingInitializationMode.DISABLED,
        expert_model_config=_linear_stack(),
    )


def _recurrent_linear_expert() -> RecurrentLayerConfig:
    return RecurrentLayerConfig(
        recurrent_normalization=NormalizationOptions.LAYER_NORM,
        input_dim=2,
        output_dim=2,
        max_steps=2,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        block_config=LayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(bias_flag=True),
        ),
        gate_config=None,
        residual_config=None,
        halting_config=None,
        memory_config=None,
    )


def _sampler_config(*, top_k: int = 2, num_experts: int = 2) -> SamplerConfig:
    return SamplerConfig(
        top_k=top_k,
        threshold=0.0,
        filter_above_threshold=False,
        num_topk_samples=0,
        normalize_probabilities_flag=False,
        noisy_topk_flag=False,
        num_experts=num_experts,
        coefficient_of_variation_loss_weight=0.0,
        switch_loss_weight=0.0,
        zero_centred_loss_weight=0.0,
        mutual_information_loss_weight=0.0,
        router_config=RouterConfig(
            input_dim=2,
            num_experts=num_experts,
            noisy_topk_flag=False,
            model_config=_linear_stack(input_dim=2, output_dim=num_experts),
        ),
    )


def _routed_mixture_model_config(
    routing_mode: RoutingInitializationMode,
) -> MixtureOfExpertsModelConfig:
    sampler_config = _sampler_config()
    mixture_config = _dense_mixture_config()
    mixture_config.routing_initialization_mode = routing_mode
    mixture_config.sampler_config = sampler_config
    stack_config = LayerStackConfig(
        input_dim=2,
        hidden_dim=2,
        output_dim=2,
        num_layers=2,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=MixtureOfExpertsLayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=mixture_config,
        ),
    )
    return MixtureOfExpertsModelConfig(
        input_dim=2,
        output_dim=2,
        stack_config=stack_config,
    )


def _disabled_mixture_model_config() -> MixtureOfExpertsModelConfig:
    mixture_config = _dense_mixture_config()
    stack_config = LayerStackConfig(
        input_dim=2,
        hidden_dim=2,
        output_dim=2,
        num_layers=2,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=MixtureOfExpertsLayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=mixture_config,
        ),
    )
    return MixtureOfExpertsModelConfig(
        input_dim=2,
        output_dim=2,
        stack_config=stack_config,
    )


def _asymmetric_affines(dtype: torch.dtype):
    return (
        (
            torch.tensor([[1.5, -0.5], [0.25, 2.0]], dtype=dtype),
            torch.tensor([0.3, -0.2], dtype=dtype),
        ),
        (
            torch.tensor([[-1.0, 1.25], [2.5, 0.75]], dtype=dtype),
            torch.tensor([-0.4, 0.6], dtype=dtype),
        ),
        (
            torch.tensor([[0.5, 1.5], [-2.0, 0.25]], dtype=dtype),
            torch.tensor([0.8, -0.7], dtype=dtype),
        ),
    )


def _set_linear_expert_affines(model, affines) -> None:
    with torch.no_grad():
        for expert_stack, (weight, bias) in zip(
            model.expert_modules,
            affines,
            strict=True,
        ):
            linear = expert_stack[0].model
            linear.weight_params.copy_(weight)
            linear.bias_params.copy_(bias)


def _expected_sparse_affine_mixture(
    inputs: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    affines,
    weighting_position: ExpertWeightingPositionOptions,
) -> torch.Tensor:
    sample_outputs = []
    for sample, sample_probabilities, sample_indices in zip(
        inputs,
        probabilities,
        indices,
        strict=True,
    ):
        route_outputs = []
        for probability, expert_index in zip(
            sample_probabilities,
            sample_indices,
            strict=True,
        ):
            weight, bias = affines[int(expert_index)]
            if weighting_position == ExpertWeightingPositionOptions.BEFORE_EXPERTS:
                route_output = (probability * sample) @ weight + bias
            else:
                route_output = probability * (sample @ weight + bias)
            route_outputs.append(route_output)
        sample_outputs.append(torch.stack(route_outputs).sum(dim=0))
    return torch.stack(sample_outputs)


class ExpertNumericalContractTests(unittest.TestCase):
    def test_weighting_positions_match_biased_affine_equations_for_float_dtypes(
        self,
    ) -> None:
        for dtype in (torch.float32, torch.float64):
            for weighting_position in ExpertWeightingPositionOptions:
                with self.subTest(dtype=dtype, weighting_position=weighting_position):
                    model = _sparse_mixture_config(
                        weighting_position=weighting_position
                    ).build()
                    model.to(dtype=dtype)
                    affines = _asymmetric_affines(dtype)
                    _set_linear_expert_affines(model, affines)
                    inputs = torch.tensor(
                        [[1.2, -0.7], [-0.4, 2.1]],
                        dtype=dtype,
                    )
                    probabilities = torch.tensor(
                        [[0.2, 0.7], [0.6, 0.1]],
                        dtype=dtype,
                    )
                    indices = torch.tensor([[0, 1], [1, 0]])
                    expected = _expected_sparse_affine_mixture(
                        inputs,
                        probabilities,
                        indices,
                        affines,
                        weighting_position,
                    )

                    output, skip_mask, auxiliary_loss = model(
                        inputs,
                        probabilities=probabilities,
                        indices=indices,
                    )

                    torch.testing.assert_close(output, expected)
                    self.assertIsNone(skip_mask)
                    torch.testing.assert_close(auxiliary_loss, inputs.new_zeros(()))

    def test_probability_boundaries_have_exact_finite_affine_jacobians(
        self,
    ) -> None:
        dtype = torch.float64
        probabilities_template = torch.tensor(
            [0.0, 1e-12, 1.0],
            dtype=dtype,
        )
        inputs_template = torch.tensor(
            [[1.2, -0.7], [-0.4, 2.1], [0.8, 0.3]],
            dtype=dtype,
        )
        weight, bias = _asymmetric_affines(dtype)[0]

        for weighting_position in ExpertWeightingPositionOptions:
            with self.subTest(weighting_position=weighting_position):
                model = _dense_mixture_config(
                    num_experts=1,
                    weighting_position=weighting_position,
                ).build()
                model.to(dtype=dtype)
                _set_linear_expert_affines(model, ((weight, bias),))
                inputs = inputs_template.clone().requires_grad_()
                probabilities = probabilities_template.clone().requires_grad_()

                output, _skip_mask, auxiliary_loss = model(
                    inputs,
                    probabilities=probabilities,
                    indices=None,
                )
                if weighting_position == ExpertWeightingPositionOptions.BEFORE_EXPERTS:
                    expected_output = (
                        probabilities.detach().reshape(-1, 1) * inputs.detach()
                    ) @ weight + bias
                    expected_probability_gradient = (inputs.detach() @ weight).sum(
                        dim=-1
                    )
                    expected_bias_gradient = torch.full_like(
                        bias,
                        inputs.shape[0],
                    )
                else:
                    expected_output = probabilities.detach().reshape(-1, 1) * (
                        inputs.detach() @ weight + bias
                    )
                    expected_probability_gradient = (
                        inputs.detach() @ weight + bias
                    ).sum(dim=-1)
                    expected_bias_gradient = torch.full_like(
                        bias,
                        probabilities.detach().sum(),
                    )

                objective = output.sum() + auxiliary_loss
                objective.backward()
                expected_input_gradient = probabilities.detach().reshape(
                    -1, 1
                ) * weight.sum(dim=-1)
                weighted_inputs = (
                    probabilities.detach().reshape(-1, 1) * inputs.detach()
                )
                expected_weight_gradient = (
                    weighted_inputs.sum(dim=0).reshape(-1, 1).expand_as(weight)
                )
                linear = model.expert_modules[0][0].model

                torch.testing.assert_close(output, expected_output)
                torch.testing.assert_close(inputs.grad, expected_input_gradient)
                torch.testing.assert_close(
                    probabilities.grad,
                    expected_probability_gradient,
                )
                torch.testing.assert_close(
                    linear.weight_params.grad,
                    expected_weight_gradient,
                )
                torch.testing.assert_close(
                    linear.bias_params.grad,
                    expected_bias_gradient,
                )
                for value in (
                    output,
                    inputs.grad,
                    probabilities.grad,
                    linear.weight_params.grad,
                    linear.bias_params.grad,
                ):
                    self.assertTrue(torch.isfinite(value).all())

    def test_map_reduce_round_trip_matches_exact_asymmetric_affine_equation(
        self,
    ) -> None:
        dtype = torch.float64
        map_config = _sparse_mixture_config()
        map_config.weighted_parameters_flag = False
        map_config.compute_expert_mixture_flag = False
        map_model = map_config.build().to(dtype=dtype)
        reduce_model = _sparse_mixture_config().build().to(dtype=dtype)
        map_affines = _asymmetric_affines(dtype)
        reduce_affines = (
            (
                torch.tensor([[0.6, -1.1], [1.4, 0.2]], dtype=dtype),
                torch.tensor([-0.3, 0.5], dtype=dtype),
            ),
            (
                torch.tensor([[-0.8, 0.7], [0.35, 1.6]], dtype=dtype),
                torch.tensor([0.9, -0.4], dtype=dtype),
            ),
            (
                torch.tensor([[1.2, 0.45], [-0.65, 0.85]], dtype=dtype),
                torch.tensor([0.15, -0.75], dtype=dtype),
            ),
        )
        _set_linear_expert_affines(map_model, map_affines)
        _set_linear_expert_affines(reduce_model, reduce_affines)
        input_template = torch.tensor(
            [[1.2, -0.7], [-0.4, 2.1]],
            dtype=dtype,
        )
        probability_template = torch.tensor(
            [[0.2, 0.7], [0.6, 0.1]],
            dtype=dtype,
        )
        indices = torch.tensor([[0, 2], [1, 0]])

        expected_inputs = input_template.clone().requires_grad_()
        expected_probabilities = probability_template.clone().requires_grad_()
        expected_samples = []
        for sample, sample_probabilities, sample_indices in zip(
            expected_inputs,
            expected_probabilities,
            indices,
            strict=True,
        ):
            expected_routes = []
            for probability, expert_index_tensor in zip(
                sample_probabilities,
                sample_indices,
                strict=True,
            ):
                expert_index = int(expert_index_tensor)
                map_weight, map_bias = map_affines[expert_index]
                reduce_weight, reduce_bias = reduce_affines[expert_index]
                mapped_route = sample @ map_weight + map_bias
                reduced_route = mapped_route @ reduce_weight + reduce_bias
                expected_routes.append(probability * reduced_route)
            expected_samples.append(torch.stack(expected_routes).sum(dim=0))
        expected_output = torch.stack(expected_samples)
        expected_output.sum().backward()

        inputs = input_template.clone().requires_grad_()
        probabilities = probability_template.clone().requires_grad_()
        mapped, map_skip_mask, map_loss = map_model(
            inputs,
            probabilities=probabilities,
            indices=indices,
        )
        output, reduce_skip_mask, reduce_loss = reduce_model.forward_assignments(
            mapped,
            probabilities=probabilities,
            indices=indices,
        )
        (output.sum() + map_loss + reduce_loss).backward()

        torch.testing.assert_close(output, expected_output.detach())
        torch.testing.assert_close(inputs.grad, expected_inputs.grad)
        torch.testing.assert_close(
            probabilities.grad,
            expected_probabilities.grad,
        )
        self.assertIsNone(map_skip_mask)
        self.assertIsNone(reduce_skip_mask)
        self.assertEqual(mapped.shape, (4, 2))
        for model in (map_model, reduce_model):
            for expert_stack in model.expert_modules:
                linear = expert_stack[0].model
                for parameter in (linear.weight_params, linear.bias_params):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    @pytest.mark.training
    def test_weighted_sparse_routing_gradients_reach_only_selected_experts(
        self,
    ) -> None:
        dtype = torch.float64
        for weighting_position in ExpertWeightingPositionOptions:
            with self.subTest(weighting_position=weighting_position):
                model = _sparse_mixture_config(
                    top_k=1,
                    weighting_position=weighting_position,
                ).build()
                model.to(dtype=dtype)
                _set_linear_expert_affines(model, _asymmetric_affines(dtype))
                inputs = torch.tensor(
                    [[1.2, -0.7], [-0.4, 2.1], [0.8, 0.3]],
                    dtype=dtype,
                    requires_grad=True,
                )
                probabilities = torch.tensor(
                    [0.2, 0.6, 0.9],
                    dtype=dtype,
                    requires_grad=True,
                )
                indices = torch.tensor([0, 1, 0])

                output, _, auxiliary_loss = model(
                    inputs,
                    probabilities=probabilities,
                    indices=indices,
                )
                objective = (
                    output
                    * torch.tensor(
                        [[1.0, -0.5], [0.7, 1.3], [-1.1, 0.4]],
                        dtype=dtype,
                    )
                ).sum() + auxiliary_loss
                objective.backward()

                self.assertIsNotNone(inputs.grad)
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0.0)
                self.assertIsNotNone(probabilities.grad)
                self.assertTrue(torch.isfinite(probabilities.grad).all())
                self.assertGreater(probabilities.grad.abs().sum().item(), 0.0)

                for expert_index in (0, 1):
                    linear = model.expert_modules[expert_index][0].model
                    for parameter in (linear.weight_params, linear.bias_params):
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

                unselected_linear = model.expert_modules[2][0].model
                self.assertIsNone(unselected_linear.weight_params.grad)
                self.assertIsNone(unselected_linear.bias_params.grad)
                selected_weight_before_step = (
                    model.expert_modules[0][0].model.weight_params.detach().clone()
                )
                unselected_weight_before_step = (
                    unselected_linear.weight_params.detach().clone()
                )
                unselected_bias_before_step = (
                    unselected_linear.bias_params.detach().clone()
                )
                optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

                optimizer.step()

                self.assertFalse(
                    torch.equal(
                        model.expert_modules[0][0].model.weight_params,
                        selected_weight_before_step,
                    )
                )
                torch.testing.assert_close(
                    unselected_linear.weight_params,
                    unselected_weight_before_step,
                )
                torch.testing.assert_close(
                    unselected_linear.bias_params,
                    unselected_bias_before_step,
                )

    def test_batch_one_sparse_affine_forward_and_backward(self) -> None:
        dtype = torch.float64
        input_template = torch.tensor([[1.2, -0.7]], dtype=dtype)
        probability_template = torch.tensor([0.25], dtype=dtype)
        indices = torch.tensor([1])
        weight, bias = _asymmetric_affines(dtype)[1]

        for weighting_position in ExpertWeightingPositionOptions:
            with self.subTest(weighting_position=weighting_position):
                model = _sparse_mixture_config(
                    top_k=1,
                    num_experts=2,
                    weighting_position=weighting_position,
                ).build()
                model.to(dtype=dtype)
                _set_linear_expert_affines(
                    model,
                    _asymmetric_affines(dtype)[:2],
                )
                inputs = input_template.clone().requires_grad_()
                probabilities = probability_template.clone().requires_grad_()
                if weighting_position == ExpertWeightingPositionOptions.BEFORE_EXPERTS:
                    expected = (
                        probabilities.detach().reshape(-1, 1) * inputs.detach()
                    ) @ weight + bias
                else:
                    expected = probabilities.detach().reshape(-1, 1) * (
                        inputs.detach() @ weight + bias
                    )

                output, _skip_mask, auxiliary_loss = model(
                    inputs,
                    probabilities=probabilities,
                    indices=indices,
                )
                (output.sum() + auxiliary_loss).backward()

                self.assertEqual(output.shape, (1, 2))
                torch.testing.assert_close(output, expected)
                for gradient in (inputs.grad, probabilities.grad):
                    self.assertIsNotNone(gradient)
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0.0)
                selected_linear = model.expert_modules[1][0].model
                for parameter in (
                    selected_linear.weight_params,
                    selected_linear.bias_params,
                ):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_sparse_routing_accepts_non_contiguous_inputs_and_routing_tensors(
        self,
    ) -> None:
        dtype = torch.float64
        model = _sparse_mixture_config().build().to(dtype=dtype)
        affines = _asymmetric_affines(dtype)
        _set_linear_expert_affines(model, affines)
        input_storage = torch.tensor(
            [[1.2, 99.0, -0.7, 99.0], [-0.4, 99.0, 2.1, 99.0]],
            dtype=dtype,
            requires_grad=True,
        )
        probability_storage = torch.tensor(
            [[0.2, 99.0, 0.7, 99.0], [0.6, 99.0, 0.1, 99.0]],
            dtype=dtype,
            requires_grad=True,
        )
        index_storage = torch.tensor([[0, 9, 1, 9], [1, 9, 0, 9]])
        inputs = input_storage[:, ::2]
        probabilities = probability_storage[:, ::2]
        indices = index_storage[:, ::2]
        inputs.retain_grad()
        probabilities.retain_grad()
        self.assertFalse(inputs.is_contiguous())
        self.assertFalse(probabilities.is_contiguous())
        self.assertFalse(indices.is_contiguous())
        expected = _expected_sparse_affine_mixture(
            inputs.detach(),
            probabilities.detach(),
            indices,
            affines,
            ExpertWeightingPositionOptions.AFTER_EXPERTS,
        )

        output, _, auxiliary_loss = model(
            inputs,
            probabilities=probabilities,
            indices=indices,
        )
        torch.testing.assert_close(output, expected)
        (output.square().sum() + auxiliary_loss).backward()

        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertGreater(inputs.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(probabilities.grad)
        self.assertTrue(torch.isfinite(probabilities.grad).all())
        self.assertGreater(probabilities.grad.abs().sum().item(), 0.0)

    def test_safe_large_and_small_scales_keep_outputs_and_gradients_finite(
        self,
    ) -> None:
        dtype = torch.float64
        scale_cases = (
            ("large_inputs", 1e12, 1e-6),
            ("small_inputs", 1e-12, 1e6),
        )
        base_inputs = torch.tensor(
            [[1.0, -2.0], [0.5, 3.0]],
            dtype=dtype,
        )
        base_weights = (
            torch.tensor([[1.0, -0.25], [0.5, 0.75]], dtype=dtype),
            torch.tensor([[-0.4, 0.9], [1.1, 0.3]], dtype=dtype),
        )

        for case_name, input_scale, weight_scale in scale_cases:
            for weighting_position in ExpertWeightingPositionOptions:
                with self.subTest(
                    case_name=case_name,
                    weighting_position=weighting_position,
                ):
                    model = _dense_mixture_config(
                        num_experts=2,
                        weighting_position=weighting_position,
                    ).build()
                    model.to(dtype=dtype)
                    affines = tuple(
                        (
                            weight_scale * weight,
                            torch.zeros(2, dtype=dtype),
                        )
                        for weight in base_weights
                    )
                    _set_linear_expert_affines(model, affines)
                    inputs = (input_scale * base_inputs).requires_grad_()
                    probabilities = torch.tensor(
                        [[0.2, 0.7], [0.6, 0.1]],
                        dtype=dtype,
                        requires_grad=True,
                    )

                    output, _, auxiliary_loss = model(
                        inputs,
                        probabilities=probabilities,
                        indices=None,
                    )
                    objective = output.sum() + auxiliary_loss
                    objective.backward()

                    self.assertTrue(torch.isfinite(output).all())
                    self.assertTrue(torch.isfinite(objective))
                    for gradient in (inputs.grad, probabilities.grad):
                        self.assertIsNotNone(gradient)
                        self.assertTrue(torch.isfinite(gradient).all())
                        self.assertGreater(gradient.abs().sum().item(), 0.0)
                    for expert_stack in model.expert_modules:
                        linear = expert_stack[0].model
                        for parameter in (linear.weight_params, linear.bias_params):
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                            self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_sparse_weighted_mixture_passes_float64_gradcheck(self) -> None:
        dtype = torch.float64
        indices = torch.tensor([[0, 1], [1, 0]])
        for weighting_position in ExpertWeightingPositionOptions:
            with self.subTest(weighting_position=weighting_position):
                model = _sparse_mixture_config(
                    weighting_position=weighting_position
                ).build()
                model.to(dtype=dtype).eval()
                _set_linear_expert_affines(model, _asymmetric_affines(dtype))
                inputs = torch.tensor(
                    [[0.35, -0.2], [0.75, 0.4]],
                    dtype=dtype,
                    requires_grad=True,
                )
                probabilities = torch.tensor(
                    [[0.3, 0.55], [0.65, 0.15]],
                    dtype=dtype,
                    requires_grad=True,
                )

                def routed_output(
                    test_inputs: torch.Tensor,
                    test_probabilities: torch.Tensor,
                    test_model=model,
                ) -> torch.Tensor:
                    return test_model(
                        test_inputs,
                        probabilities=test_probabilities,
                        indices=indices,
                    )[0]

                self.assertTrue(
                    torch.autograd.gradcheck(
                        routed_output,
                        (inputs, probabilities),
                        eps=1e-6,
                        atol=1e-5,
                        rtol=1e-3,
                    )
                )

    def test_recurrent_linear_experts_match_two_step_equation_and_backpropagate(
        self,
    ) -> None:
        dtype = torch.float64
        model = _sparse_mixture_config(
            top_k=1,
            num_experts=2,
            expert_model_config=_recurrent_linear_expert(),
        ).build()
        model.to(dtype=dtype)
        affines = _asymmetric_affines(dtype)[:2]
        with torch.no_grad():
            for recurrent_expert, (weight, bias) in zip(
                model.expert_modules,
                affines,
                strict=True,
            ):
                linear = recurrent_expert.block_model.model
                linear.weight_params.copy_(weight)
                linear.bias_params.copy_(bias)

        inputs = torch.tensor(
            [[0.4, -0.6], [1.2, 0.3], [-0.8, 0.5]],
            dtype=dtype,
            requires_grad=True,
        )
        probabilities = torch.tensor(
            [0.25, 0.7, 0.4],
            dtype=dtype,
            requires_grad=True,
        )
        indices = torch.tensor([0, 1, 0])
        expected_rows = []
        for sample, probability, expert_index in zip(
            inputs.detach(),
            probabilities.detach(),
            indices,
            strict=True,
        ):
            weight, bias = affines[int(expert_index)]
            first_step = sample @ weight + bias
            second_step = first_step @ weight + bias
            expected_rows.append(probability * second_step)
        expected = torch.stack(expected_rows)

        output, _, auxiliary_loss = model(
            inputs,
            probabilities=probabilities,
            indices=indices,
        )
        torch.testing.assert_close(output, expected)
        (output.square().sum() + auxiliary_loss).backward()

        for gradient in (inputs.grad, probabilities.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.0)
        for recurrent_expert in model.expert_modules:
            linear = recurrent_expert.block_model.model
            for parameter in (linear.weight_params, linear.bias_params):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0.0)

    def test_layer_owned_and_shared_linear_routers_receive_gradients(self) -> None:
        dtype = torch.float64
        for routing_mode in (
            RoutingInitializationMode.LAYER,
            RoutingInitializationMode.SHARED,
        ):
            with self.subTest(routing_mode=routing_mode):
                model = _routed_mixture_model_config(routing_mode).build()
                model.to(dtype=dtype)
                affines = _asymmetric_affines(dtype)[:2]
                for expert_layer in model.expert_stack:
                    _set_linear_expert_affines(expert_layer.model, affines)

                if routing_mode == RoutingInitializationMode.SHARED:
                    routers = [model.shared_sampler.router]
                else:
                    routers = [
                        expert_layer.model.sampler.router
                        for expert_layer in model.expert_stack
                    ]
                with torch.no_grad():
                    for router_index, router in enumerate(routers):
                        router_linear = router.model[0].model
                        router_linear.weight_params.copy_(
                            torch.tensor(
                                [[0.6, -0.3], [-0.4, 0.8]],
                                dtype=dtype,
                            )
                            + 0.1 * router_index
                        )
                        router_linear.bias_params.copy_(
                            torch.tensor([0.2, -0.1], dtype=dtype)
                        )

                inputs = torch.tensor(
                    [[0.5, -1.0], [1.5, 0.25], [-0.75, 0.6]],
                    dtype=dtype,
                    requires_grad=True,
                )
                result = model(LayerState(hidden=inputs))
                objective = result.hidden.square().mean() + result.loss
                objective.backward()

                self.assertTrue(torch.isfinite(result.hidden).all())
                self.assertTrue(torch.isfinite(objective))
                self.assertIsNotNone(inputs.grad)
                self.assertTrue(torch.isfinite(inputs.grad).all())
                self.assertGreater(inputs.grad.abs().sum().item(), 0.0)
                for router in routers:
                    router_gradients = [
                        parameter.grad for parameter in router.parameters()
                    ]
                    self.assertTrue(router_gradients)
                    self.assertTrue(
                        all(gradient is not None for gradient in router_gradients)
                    )
                    self.assertTrue(
                        all(
                            torch.isfinite(gradient).all()
                            for gradient in router_gradients
                        )
                    )
                    self.assertGreater(
                        sum(
                            gradient.abs().sum().item() for gradient in router_gradients
                        ),
                        0.0,
                    )

    @pytest.mark.training
    def test_model_and_momentum_optimizer_restore_exact_next_step(self) -> None:
        dtype = torch.float64
        config = _disabled_mixture_model_config()
        source = config.build().to(dtype=dtype)
        affines = _asymmetric_affines(dtype)[:2]
        for expert_layer in source.expert_stack:
            _set_linear_expert_affines(expert_layer.model, affines)
        source_optimizer = torch.optim.SGD(
            source.parameters(),
            lr=0.03,
            momentum=0.9,
        )
        probabilities = torch.tensor(
            [[0.2, 0.7], [0.6, 0.1], [0.35, 0.55]],
            dtype=dtype,
        )

        def take_step(model, optimizer, inputs, target):
            optimizer.zero_grad(set_to_none=True)
            result = model(
                MixtureOfExpertsLayerState(
                    hidden=inputs,
                    probabilities=probabilities,
                    indices=None,
                )
            )
            objective = (result.hidden - target).square().mean() + result.loss
            objective.backward()
            optimizer.step()
            return result.hidden.detach().clone(), objective.detach().clone()

        warmup_inputs = torch.tensor(
            [[0.5, -1.0], [1.5, 0.25], [-0.75, 0.6]],
            dtype=dtype,
        )
        warmup_target = torch.tensor(
            [[0.2, -0.4], [0.8, 0.1], [-0.3, 0.5]],
            dtype=dtype,
        )
        take_step(source, source_optimizer, warmup_inputs, warmup_target)
        checkpoint = copy.deepcopy(source.state_dict())
        optimizer_checkpoint = copy.deepcopy(source_optimizer.state_dict())

        restored = config.build().to(dtype=dtype)
        load_result = restored.load_state_dict(checkpoint, strict=True)
        self.assertEqual(load_result.missing_keys, [])
        self.assertEqual(load_result.unexpected_keys, [])
        restored_optimizer = torch.optim.SGD(
            restored.parameters(),
            lr=0.03,
            momentum=0.9,
        )
        restored_optimizer.load_state_dict(optimizer_checkpoint)

        next_inputs = torch.tensor(
            [[-0.25, 0.9], [0.4, -1.2], [1.1, 0.35]],
            dtype=dtype,
        )
        next_target = torch.tensor(
            [[0.1, 0.3], [-0.6, 0.2], [0.7, -0.5]],
            dtype=dtype,
        )
        source_output, source_objective = take_step(
            source,
            source_optimizer,
            next_inputs,
            next_target,
        )
        restored_output, restored_objective = take_step(
            restored,
            restored_optimizer,
            next_inputs,
            next_target,
        )

        torch.testing.assert_close(source_output, restored_output, rtol=0, atol=0)
        torch.testing.assert_close(
            source_objective,
            restored_objective,
            rtol=0,
            atol=0,
        )
        for source_parameter, restored_parameter in zip(
            source.parameters(),
            restored.parameters(),
            strict=True,
        ):
            torch.testing.assert_close(
                source_parameter,
                restored_parameter,
                rtol=0,
                atol=0,
            )
            source_momentum = source_optimizer.state[source_parameter][
                "momentum_buffer"
            ]
            restored_momentum = restored_optimizer.state[restored_parameter][
                "momentum_buffer"
            ]
            torch.testing.assert_close(
                source_momentum,
                restored_momentum,
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
