from __future__ import annotations

import copy
import pickle
import unittest
from dataclasses import replace
from math import exp

import pytest
import torch
from torch import Tensor, nn

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    AdditiveDynamicBiasConfig,
    AffineTransformDynamicBiasConfig,
    BankExpansionFactorOptions,
    BroadcastSumDynamicWeightConfig,
    DecayConfig,
    DynamicBiasConfig,
    ExponentialDecayConfig,
    GeneratorDynamicBiasConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    MultiplicativeDecayConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    SoftWeightedBankDynamicWeightConfig,
    WeightedBankDynamicBiasConfig,
)
from emperor.augmentations.adaptive_parameters._decay.variants.exponential import (
    ExponentialDecay,
)
from emperor.augmentations.adaptive_parameters._decay.variants.linear import LinearDecay
from emperor.augmentations.adaptive_parameters._decay.variants.multiplicative import (
    MultiplicativeDecay,
)
from emperor.augmentations.adaptive_parameters._linear_adapter import (
    AdaptiveLinearLayer,
)
from emperor.augmentations.adaptive_parameters._normalization.config import (
    WeightNormalizationConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.augmentations.adaptive_parameters._weights.base import (
    DynamicWeightAbstract,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    LayerState,
)
from emperor.linears import LinearLayerConfig
from support.adaptive_grouping import grouping_value


def linear_stack_config(input_dim: int, output_dim: int) -> LayerStackConfig:
    return LayerStackConfig(
        input_dim=input_dim,
        hidden_dim=max(input_dim, output_dim),
        output_dim=output_dim,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=LayerConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            residual_config=None,
            dropout_probability=0.0,
            gate_config=None,
            halting_config=None,
            memory_config=None,
            layer_model_config=LinearLayerConfig(
                input_dim=input_dim,
                output_dim=output_dim,
                bias_flag=True,
            ),
        ),
    )


def single_weight_config(
    schedule: type[DecayConfig] | None,
    *,
    rate: float,
    warmup_batches: int,
) -> OuterProductDynamicWeightConfig:
    return OuterProductDynamicWeightConfig(
        share_generator_flag=True,
        input_dim=2,
        output_dim=2,
        generator_depth=1,
        decay_config=(schedule(rate, warmup_batches) if schedule is not None else None),
        model_config=linear_stack_config(2, 2),
    )


def weight_configs() -> tuple:
    common = {
        "input_dim": 2,
        "output_dim": 3,
        "generator_depth": 1,
        "decay_config": MultiplicativeDecayConfig(0.25, 1),
        "model_config": linear_stack_config(2, 3),
    }
    square_common = {
        **common,
        "output_dim": 2,
        "model_config": linear_stack_config(2, 2),
    }
    return (
        BroadcastSumDynamicWeightConfig(
            share_generator_flag=False,
            **common,
            normalization_config=WeightNormalizationConfig(
                normalization_learnable_scale_flag=False,
                normalization_option=WeightNormalizationOptions.SOFTSIGN,
                normalization_position_option=WeightNormalizationPositionOptions.DISABLED,
            ),
        ),
        OuterProductDynamicWeightConfig(
            share_generator_flag=True,
            **square_common,
        ),
        OuterProductDynamicWeightConfig(
            share_generator_flag=False,
            **common,
        ),
        LowRankDynamicWeightConfig(
            share_generator_flag=False,
            **common,
        ),
        HypernetworkDynamicWeightConfig(
            **common,
        ),
        LayeredWeightedBankDynamicWeightConfig(
            **common,
            bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
        ),
        SoftWeightedBankDynamicWeightConfig(
            **common,
            bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
        ),
    )


def bias_config(
    config_type: type[DynamicBiasConfig],
    schedule: type[DecayConfig] | None,
    *,
    rate: float,
    warmup_batches: int = 0,
) -> DynamicBiasConfig:
    common = {
        "input_dim": 2,
        "output_dim": 3,
        "decay_config": (schedule(rate, warmup_batches) if schedule is not None else None),
        "model_config": linear_stack_config(2, 3),
    }
    if config_type is WeightedBankDynamicBiasConfig:
        return config_type(
            **common,
            bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_TWO,
        )
    if config_type in (AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig):
        return config_type(**common, gate_activation=ActivationOptions.DISABLED)
    return config_type(**common)


def all_bias_config_types() -> tuple[type[DynamicBiasConfig], ...]:
    return (
        AdditiveDynamicBiasConfig,
        AffineTransformDynamicBiasConfig,
        MultiplicativeDynamicBiasConfig,
        GeneratorDynamicBiasConfig,
        WeightedBankDynamicBiasConfig,
    )


class ConstantGenerator(nn.Module):
    def __init__(self, output: Tensor):
        super().__init__()
        self.register_buffer("output", output)

    def forward(self, input_value: Tensor | LayerState) -> Tensor | LayerState:
        input_tensor = (
            input_value.hidden if isinstance(input_value, LayerState) else input_value
        )
        if input_tensor.size(0) != self.output.size(0):
            raise ValueError(
                f"Expected batch size {self.output.size(0)}, "
                f"received {input_tensor.size(0)}."
            )
        if isinstance(input_value, LayerState):
            input_value.hidden = self.output
            return input_value
        return self.output


class FailingGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, _input_value) -> Tensor:
        self.calls += 1
        raise RuntimeError("generator failed")


@pytest.mark.parametrize(
    ("config_type", "module_type", "step_one_factor"),
    [
        (ExponentialDecayConfig, ExponentialDecay, exp(-0.25)),
        (LinearDecayConfig, LinearDecay, 0.75),
        (MultiplicativeDecayConfig, MultiplicativeDecay, 0.75),
    ],
)
def test_decay_leaf_configs_build_standalone_modules(
    config_type, module_type, step_one_factor
):
    config = config_type(decay_rate=0.25, decay_warmup_batches=1)
    restored_config = pickle.loads(pickle.dumps(config))
    module = restored_config.build().double()
    parameters = torch.tensor([2.0, -4.0], dtype=torch.float64)

    assert config.registry_owner() is type(module) is module_type
    assert module.cfg is restored_config
    assert module(parameters) is parameters
    torch.testing.assert_close(module(parameters), parameters)
    module.eval()
    torch.testing.assert_close(module(parameters), parameters * step_one_factor)
    assert module.warmup_step.item() == module.decay_step.item() == 1


@pytest.mark.parametrize("owner_kind", ["weight", "bias"])
def test_omitted_decay_has_no_module_or_buffers(owner_kind):
    if owner_kind == "weight":
        cfg = single_weight_config(None, rate=0.0, warmup_batches=0)
    else:
        cfg = bias_config(AdditiveDynamicBiasConfig, None, rate=0.0)
    model = pickle.loads(pickle.dumps(cfg)).build()
    assert model._decay_policy is None
    assert "_decay_policy" not in dict(model.named_modules())
    assert not any("_decay_policy" in key for key in model.state_dict())
    assert not any("_decay_policy" in key for key, _ in model.named_buffers())

    state = model.state_dict()
    state["_decay_policy.decay_step"] = torch.zeros(1)
    state["_decay_policy.warmup_step"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_state_dict(state, strict=True)


def test_active_owner_config_and_state_round_trip():
    cfg = single_weight_config(LinearDecayConfig, rate=0.25, warmup_batches=1)
    source = cfg.build()
    source._decay_policy.warmup_step.fill_(1)
    source._decay_policy.decay_step.fill_(2)
    current_cfg = pickle.loads(pickle.dumps(cfg))
    restored = current_cfg.build()
    restored.load_state_dict(source.state_dict(), strict=True)

    assert type(restored._decay_policy) is LinearDecay
    assert restored._decay_policy.cfg is current_cfg.decay_config
    assert tuple(restored.state_dict()) == tuple(source.state_dict())
    weights, inputs = torch.ones(2, 2), torch.ones(1, 2)
    torch.testing.assert_close(restored(weights, inputs), source(weights, inputs))
    assert restored._decay_policy.warmup_step.item() == 1
    assert restored._decay_policy.decay_step.item() == 3


def test_flat_decay_fields_are_rejected():
    with pytest.raises(TypeError, match="decay_schedule"):
        OuterProductDynamicWeightConfig(decay_schedule="LINEAR")


class AdaptiveParameterDecayTests(unittest.TestCase):
    def test_all_leaves_register_decay_buffers_in_the_policy_submodule(self) -> None:
        from support.adaptive_generation import (
            bias_mixture_config,
            modulated_config,
            weight_mixture_config,
        )

        models = [config.build() for config in weight_configs()]
        models.extend(
            bias_config(
                config_type,
                MultiplicativeDecayConfig,
                rate=0.25,
                warmup_batches=1,
            ).build()
            for config_type in all_bias_config_types()
        )
        models.extend(
            replace(
                config_factory(),
                decay_config=MultiplicativeDecayConfig(0.25, 1),
            ).build()
            for config_factory in (
                weight_mixture_config,
                bias_mixture_config,
                modulated_config,
            )
        )

        for model in models:
            with self.subTest(model_type=type(model).__name__):
                self.assertTupleEqual(
                    tuple(model._decay_policy._buffers),
                    ("decay_step", "warmup_step"),
                )
                self.assertTupleEqual(tuple(model._decay_policy.decay_step.shape), (1,))
                self.assertTupleEqual(
                    tuple(model._decay_policy.warmup_step.shape), (1,)
                )
                self.assertEqual(model._decay_policy.decay_step.dtype, torch.float32)
                self.assertEqual(model._decay_policy.warmup_step.dtype, torch.float32)
                self.assertEqual(model._decay_policy.decay_step.item(), 0.0)
                self.assertEqual(model._decay_policy.warmup_step.item(), 0.0)
                for name in ("decay_step", "warmup_step"):
                    self.assertFalse(hasattr(model, name))
                    self.assertIn(f"_decay_policy.{name}", model.state_dict())
                    self.assertNotIn(
                        f"_decay_policy.{name}", dict(model.named_parameters())
                    )
                self.assertIsInstance(model._decay_policy, MultiplicativeDecay)
                self.assertIsInstance(model._decay_policy, nn.Module)
                self.assertIs(model._decay_policy.cfg, model.cfg.decay_config)
                for legacy_attribute in (
                    "decay_rate",
                    "decay_warmup_batches",
                ):
                    self.assertFalse(hasattr(model, legacy_attribute))
                self.assertIs(model.get_submodule("_decay_policy"), model._decay_policy)
                model.eval()
                self.assertFalse(model._decay_policy.training)
                model.train()
                self.assertTrue(model._decay_policy.training)

                model.double()
                self.assertEqual(model._decay_policy.decay_step.dtype, torch.float64)
                self.assertEqual(model._decay_policy.warmup_step.dtype, torch.float64)

        nested = AdaptiveLinearLayer(
            AdaptiveLinearLayerConfig(
                input_dim=2,
                output_dim=3,
                bias_flag=True,
                adaptive_augmentation_config=(
                    AdaptiveParameterAugmentationConfig(
                        bias_config=bias_config(
                            AdditiveDynamicBiasConfig,
                            MultiplicativeDecayConfig,
                            rate=0.25,
                            warmup_batches=1,
                        ),
                        grouping_config=None,
                    )
                ),
            )
        )
        nested_decay_keys = tuple(
            key
            for key in nested.state_dict()
            if key.endswith(("decay_step", "warmup_step"))
        )
        self.assertTupleEqual(
            nested_decay_keys,
            (
                "adaptive_behaviour.bias_model._decay_policy.decay_step",
                "adaptive_behaviour.bias_model._decay_policy.warmup_step",
            ),
        )

    def test_decay_uses_assigned_policy_buffers_and_current_training_mode(self) -> None:
        configs = (
            single_weight_config(
                MultiplicativeDecayConfig,
                rate=0.25,
                warmup_batches=2,
            ),
            bias_config(
                AdditiveDynamicBiasConfig,
                MultiplicativeDecayConfig,
                rate=0.25,
                warmup_batches=2,
            ),
        )
        for cfg in configs:
            with self.subTest(config_type=type(cfg).__name__):
                model = cfg.build().double()
                policy = model._decay_policy
                state = copy.deepcopy(model.state_dict())
                state["_decay_policy.warmup_step"].fill_(1)
                state["_decay_policy.decay_step"].fill_(3)
                previous_decay_step = policy.decay_step
                previous_warmup_step = policy.warmup_step
                model.load_state_dict(state, strict=True, assign=True)
                self.assertIsNot(policy.decay_step, previous_decay_step)
                self.assertIsNot(policy.warmup_step, previous_warmup_step)
                if isinstance(model, DynamicWeightAbstract):
                    apply_decay = model._maybe_apply_weight_decay
                else:
                    apply_decay = model._maybe_apply_bias_decay
                parameters = torch.tensor(
                    [2.0, -4.0], dtype=torch.float64, requires_grad=True
                )
                observed_outputs = []
                handle = policy.register_forward_hook(
                    lambda _module, _inputs, output, observations=observed_outputs: (
                        observations.append(output)
                    )
                )
                try:
                    model.eval()
                    self.assertIs(apply_decay(parameters), parameters)
                    self.assertEqual(policy.warmup_step.item(), 1)
                    model.train()
                    self.assertIs(apply_decay(parameters), parameters)
                    self.assertEqual(policy.warmup_step.item(), 2)
                    self.assertEqual(policy.decay_step.item(), 3)

                    output = apply_decay(parameters)
                    torch.testing.assert_close(output, parameters * 0.75**3)
                    output.sum().backward()
                    torch.testing.assert_close(
                        parameters.grad, torch.full_like(parameters, 0.75**3)
                    )
                    self.assertEqual(policy.decay_step.item(), 4)
                    model.eval()
                    torch.testing.assert_close(
                        apply_decay(parameters), parameters * 0.75**4
                    )
                    self.assertEqual(policy.decay_step.item(), 4)
                    self.assertEqual(policy.warmup_step.item(), 2)
                    self.assertEqual(len(observed_outputs), 4)
                    self.assertIs(observed_outputs[2], output)
                    self.assertEqual(previous_decay_step.item(), 0)
                    self.assertEqual(previous_warmup_step.item(), 0)
                finally:
                    handle.remove()

    def test_weight_and_additive_bias_share_exact_forward_decay_traces(self) -> None:
        schedules = (
            ExponentialDecayConfig,
            LinearDecayConfig,
            MultiplicativeDecayConfig,
        )
        dtypes = (torch.float32, torch.float64)
        rate = 0.25

        for schedule in schedules:
            for dtype in dtypes:
                with self.subTest(schedule=schedule, dtype=dtype):
                    weight = single_weight_config(
                        schedule,
                        rate=rate,
                        warmup_batches=1,
                    ).build()
                    bias = bias_config(
                        AdditiveDynamicBiasConfig,
                        schedule,
                        rate=rate,
                        warmup_batches=1,
                    ).build()
                    weight.model = ConstantGenerator(
                        torch.zeros(2, 1, 2),
                    )
                    bias.model = ConstantGenerator(torch.zeros(2, 3))
                    weight.to(dtype=dtype)
                    bias.to(dtype=dtype)

                    weight_params = torch.tensor(
                        [[1.0, -2.0], [3.0, -4.0]],
                        dtype=dtype,
                    )
                    bias_params = torch.tensor(
                        [1.0, -2.0, 3.0],
                        dtype=dtype,
                    )
                    inputs = torch.zeros(2, 2, dtype=dtype)
                    training_factors = (
                        1.0,
                        1.0,
                        self._factor(schedule, rate, step=1),
                    )

                    random_state = torch.random.get_rng_state()
                    for factor in training_factors:
                        weight_output = weight(weight_params, inputs)
                        bias_output = bias(bias_params, inputs)
                        torch.testing.assert_close(
                            weight_output,
                            weight_params.mul(factor).expand(2, -1, -1),
                        )
                        torch.testing.assert_close(
                            bias_output,
                            bias_params.mul(factor).expand(2, -1),
                        )
                        self.assertTrue(
                            torch.equal(
                                weight._decay_policy.decay_step,
                                bias._decay_policy.decay_step,
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                weight._decay_policy.warmup_step,
                                bias._decay_policy.warmup_step,
                            )
                        )
                    self.assertTrue(
                        torch.equal(torch.random.get_rng_state(), random_state)
                    )

                    weight.eval()
                    bias.eval()
                    frozen_decay_step = weight._decay_policy.decay_step.clone()
                    evaluation_factor = self._factor(schedule, rate, step=2)
                    differentiable_weight = weight_params.clone().requires_grad_()
                    differentiable_bias = bias_params.clone().requires_grad_()
                    evaluation_weight = weight(differentiable_weight, inputs)
                    evaluation_bias = bias(differentiable_bias, inputs)
                    (evaluation_weight.sum() + evaluation_bias.sum()).backward()

                    torch.testing.assert_close(
                        evaluation_weight,
                        weight_params.mul(evaluation_factor).expand(2, -1, -1),
                    )
                    torch.testing.assert_close(
                        evaluation_bias,
                        bias_params.mul(evaluation_factor).expand(2, -1),
                    )
                    torch.testing.assert_close(
                        differentiable_weight.grad,
                        torch.full_like(
                            differentiable_weight,
                            2.0 * evaluation_factor,
                        ),
                    )
                    torch.testing.assert_close(
                        differentiable_bias.grad,
                        torch.full_like(
                            differentiable_bias,
                            2.0 * evaluation_factor,
                        ),
                    )
                    self.assertTrue(
                        torch.equal(weight._decay_policy.decay_step, frozen_decay_step)
                    )
                    self.assertTrue(
                        torch.equal(bias._decay_policy.decay_step, frozen_decay_step)
                    )

    def test_decay_config_overrides_resolve_before_policy_initialization(self) -> None:
        weight = single_weight_config(
            ExponentialDecayConfig,
            rate=0.1,
            warmup_batches=4,
        ).build(
            OuterProductDynamicWeightConfig(
                decay_config=LinearDecayConfig(0.2, 2),
            )
        )
        bias = bias_config(
            AdditiveDynamicBiasConfig,
            ExponentialDecayConfig,
            rate=0.1,
            warmup_batches=4,
        ).build(
            AdditiveDynamicBiasConfig(
                gate_activation=ActivationOptions.DISABLED,
                decay_config=LinearDecayConfig(0.2, 2),
            )
        )

        for model in (weight, bias):
            with self.subTest(model_type=type(model).__name__):
                self.assertIsInstance(model._decay_policy, LinearDecay)
                self.assertEqual(model._decay_policy.decay_rate, 0.2)
                self.assertEqual(model._decay_policy.decay_warmup_batches, 2)
                self.assertEqual(model._decay_policy.decay_step.item(), 0.0)
                self.assertEqual(model._decay_policy.warmup_step.item(), 0.0)

    def test_non_additive_bias_leaves_keep_active_decay_as_a_no_op(self) -> None:
        non_additive_config_types = all_bias_config_types()[1:]
        inputs = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
        bias_params = torch.tensor([2.0, -4.0, 1.0])

        for config_type in non_additive_config_types:
            with self.subTest(config_type=config_type.__name__):
                active = bias_config(
                    config_type,
                    MultiplicativeDecayConfig,
                    rate=0.5,
                ).build()
                disabled = bias_config(
                    config_type,
                    None,
                    rate=0.0,
                ).build()
                incompatible = disabled.load_state_dict(
                    {key: value for key, value in active.state_dict().items() if not key.startswith("_decay_policy.")},
                    strict=True,
                )
                self.assertEqual(incompatible.missing_keys, [])
                self.assertEqual(incompatible.unexpected_keys, [])
                self.assertIsNone(disabled._decay_policy)

                for _ in range(2):
                    torch.testing.assert_close(
                        active(bias_params, inputs),
                        disabled(bias_params, inputs),
                    )
                self.assertEqual(active._decay_policy.decay_step.item(), 0.0)
                self.assertEqual(active._decay_policy.warmup_step.item(), 0.0)

    def test_decay_order_is_preserved_when_generators_fail(self) -> None:
        weight = single_weight_config(
            MultiplicativeDecayConfig,
            rate=0.25,
            warmup_batches=0,
        ).build()
        failing_weight_generator = FailingGenerator()
        weight.model = failing_weight_generator

        with self.assertRaisesRegex(RuntimeError, "^generator failed$"):
            weight(torch.ones(2, 2), torch.ones(1, 2))
        self.assertEqual(failing_weight_generator.calls, 1)
        self.assertEqual(weight._decay_policy.decay_step.item(), 0.0)

        bias = bias_config(
            AdditiveDynamicBiasConfig,
            MultiplicativeDecayConfig,
            rate=0.25,
        ).build()
        failing_bias_generator = FailingGenerator()
        bias.model = failing_bias_generator
        with self.assertRaisesRegex(RuntimeError, "^generator failed$"):
            bias(torch.ones(3), torch.ones(1, 2))
        self.assertEqual(failing_bias_generator.calls, 1)
        self.assertEqual(bias._decay_policy.decay_step.item(), 1.0)

    @pytest.mark.training
    def test_active_additive_bias_model_and_adam_state_continue_after_restore(
        self,
    ) -> None:
        config = bias_config(
            AdditiveDynamicBiasConfig,
            MultiplicativeDecayConfig,
            rate=0.25,
            warmup_batches=1,
        )
        torch.manual_seed(37)
        source = config.build().double()
        source_optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
        bias_params = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
        first_input = torch.tensor(
            [[1.0, 2.0], [-0.5, 3.0]],
            dtype=torch.float64,
        )

        self._training_step(source, source_optimizer, bias_params, first_input)
        model_state = copy.deepcopy(source.state_dict())
        optimizer_state = copy.deepcopy(source_optimizer.state_dict())

        torch.manual_seed(101)
        restored = config.build().double()
        incompatible = restored.load_state_dict(model_state, strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.01)
        restored_optimizer.load_state_dict(optimizer_state)
        self.assertTupleEqual(
            tuple(source.state_dict()),
            tuple(restored.state_dict()),
        )
        self.assertTupleEqual(
            tuple(dict(source.named_parameters())),
            tuple(dict(restored.named_parameters())),
        )

        continuation_input = torch.tensor(
            [[0.25, -2.0], [3.0, 1.5]],
            dtype=torch.float64,
        )
        source_output = self._training_step(
            source,
            source_optimizer,
            bias_params,
            continuation_input,
        )
        restored_output = self._training_step(
            restored,
            restored_optimizer,
            bias_params,
            continuation_input,
        )
        torch.testing.assert_close(restored_output, source_output)
        for name, source_value in source.state_dict().items():
            torch.testing.assert_close(
                restored.state_dict()[name],
                source_value,
            )
        self.assertEqual(
            source_optimizer.state_dict()["param_groups"],
            restored_optimizer.state_dict()["param_groups"],
        )
        for source_values, restored_values in zip(
            source_optimizer.state_dict()["state"].values(),
            restored_optimizer.state_dict()["state"].values(),
            strict=True,
        ):
            self.assertEqual(source_values.keys(), restored_values.keys())
            for key, source_value in source_values.items():
                restored_value = restored_values[key]
                if torch.is_tensor(source_value):
                    torch.testing.assert_close(restored_value, source_value)
                else:
                    self.assertEqual(restored_value, source_value)

    def test_grouped_forward_advances_decay_once_per_top_level_call(self) -> None:
        linear = AdaptiveLinearLayer(
            AdaptiveLinearLayerConfig(
                input_dim=2,
                output_dim=3,
                bias_flag=True,
                adaptive_augmentation_config=(
                    AdaptiveParameterAugmentationConfig(
                        bias_config=bias_config(
                            AdditiveDynamicBiasConfig,
                            MultiplicativeDecayConfig,
                            rate=0.25,
                        ),
                        grouping_config=grouping_value(
                            AdaptiveParameterGroupingScopeOptions.ROWS,
                            2,
                            input_order="BATCH_FIRST",
                        ),
                    )
                ),
            )
        )
        inputs = torch.tensor([[1.0, -2.0], [0.5, 3.0], [-1.0, 4.0], [2.0, -0.5]])

        linear(inputs)
        self.assertEqual(
            linear.adaptive_behaviour.bias_model._decay_policy.decay_step.item(),
            1.0,
        )
        linear(inputs)
        self.assertEqual(
            linear.adaptive_behaviour.bias_model._decay_policy.decay_step.item(),
            2.0,
        )

    @staticmethod
    def _factor(
        schedule: type[DecayConfig] | None,
        rate: float,
        *,
        step: int,
    ) -> float:
        if schedule == ExponentialDecayConfig:
            return float(torch.exp(torch.tensor(-rate * step)))
        if schedule == LinearDecayConfig:
            return max(1.0 - rate * step, 0.0)
        if schedule == MultiplicativeDecayConfig:
            return (1.0 - rate) ** step
        raise AssertionError(f"Unsupported schedule in test: {schedule!r}.")

    @staticmethod
    def _training_step(
        model,
        optimizer,
        bias_params: Tensor,
        inputs: Tensor,
    ) -> Tensor:
        optimizer.zero_grad()
        output = model(bias_params, inputs)
        output.square().mean().backward()
        optimizer.step()
        return output.detach()


if __name__ == "__main__":
    unittest.main()
