# ruff: noqa: E501

import importlib
import os
import runpy
import sys
import unittest
from unittest.mock import patch

import models.parametric.parametric_generator.dataset_options as dataset_options

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import pytest
import torch

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    RoutingInitializationMode,
    SparseTopKMixtureOfExpertsConfig,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
)
from emperor.linears import LinearLayerConfig
from emperor.parametric import (
    AdaptiveRouterOptions,
    ClipParameterOptions,
    GeneratorBiasMixtureConfig,
    GeneratorWeightsMixtureConfig,
    ParametricLayerConfig,
    ParametricLayerHandlerConfig,
)
from models.catalog import model_package
from models.parametric.parametric_generator.config_builder import (
    ParametricGeneratorConfigBuilder,
)
from models.parametric.parametric_generator.experiment_config import ExperimentConfig
from models.parametric.parametric_generator.model import Model
from models.parametric.parametric_generator.presets import (
    Experiment,
    ExperimentPreset,
)
from models.parametric.parametric_generator.runtime_options import (
    ParametricGeneratorStackOptions,
    ParametricMixtureOptions,
    ParametricRouterOptions,
    ParametricSamplerOptions,
    ParametricStackOptions,
    RuntimeOptions,
)
from tests.model_packages.training_test_utils import (
    RandomImageClassificationDataModule,
    tiny_cpu_trainer,
)


def _build_config(**runtime_defaults):
    runtime = model_package("parametric/parametric_generator").bind_runtime_defaults(
        runtime_defaults
    )
    return ParametricGeneratorConfigBuilder(runtime=runtime).build()


def _build_typed_config(**construction_values):
    return ParametricGeneratorConfigBuilder(
        runtime=RuntimeOptions(construction_values)
    ).build()


class TestParametricGeneratorModel(unittest.TestCase):
    def test_dense_generator_derives_the_parent_assignment_width(self):
        config = _build_config(
            generator_expert_option=DenseMixtureOfExpertsConfig,
            adaptive_mixture_num_experts=3,
            adaptive_mixture_top_k=1,
            hidden_dim=8,
        )
        stack = config.experiment_config.model_config
        parametric = stack.layer_config.layer_model_config
        weights = parametric.weight_mixture_config
        generator = weights.generator_config
        self.assertIsInstance(generator, DenseMixtureOfExpertsConfig)
        self.assertEqual(generator.routing_width, 3)
        self.assertEqual(weights.top_k, 3)
        self.assertEqual(parametric.sampler_config.top_k, 3)
        result = Model(config)(torch.randn(2, config.input_dim))
        logits = result[0] if isinstance(result, tuple) else result
        self.assertTrue(torch.isfinite(logits).all())

    def test_full_width_cannot_silently_change_a_sparse_generator_to_dense(self):
        with self.assertRaisesRegex(ValueError, "Sparse generator"):
            _build_config(
                generator_expert_option=SparseTopKMixtureOfExpertsConfig,
                adaptive_mixture_top_k=2,
                adaptive_mixture_num_experts=2,
            )

    def test_public_imports_remain_available(self):
        for module_name in (
            "models.parametric.parametric_generator.config",
            "models.parametric.parametric_generator.presets",
            "models.parametric.parametric_generator.model",
            "models.parametric.parametric_generator.config_builder",
            "models.parametric.parametric_generator.experiment_config",
        ):
            with self.subTest(module_name=module_name):
                module = importlib.import_module(module_name)

                self.assertEqual(module.__name__, module_name)

    def test_experiment_public_model_id_remains_catalog_id(self):
        experiment = Experiment(
            model_package=model_package("parametric/parametric_generator")
        )
        self.assertEqual(
            experiment.model_package.identity.catalog_key,
            "parametric/parametric_generator",
        )

    def test_module_entrypoint_resolves_cli_without_training(self):
        with (
            patch.object(sys, "argv", ["parametric_generator", "--preset", "preset"]),
            patch(
                "models.package_cli.execute_runs",
                return_value=(),
            ) as execute_runs,
            self.assertRaises(SystemExit) as exit_context,
        ):
            runpy.run_module(
                "models.parametric.parametric_generator.__main__",
                run_name="__main__",
            )

        self.assertEqual(exit_context.exception.code, 0)
        execute_runs.assert_called_once()
        package, plan = execute_runs.call_args.args

        self.assertEqual(package.catalog_key, "parametric/parametric_generator")
        self.assertEqual(plan.presets, ("preset",))
        self.assertIsNone(plan.search)
        self.assertEqual(dict(plan.overrides), {})
        self.assertEqual(
            plan.datasets,
            (
                dataset_options.DATASET_OPTIONS_BY_TASK[
                    dataset_options.DEFAULT_EXPERIMENT_TASK
                ][0].__name__,
            ),
        )

    def test_modern_preset_contract_is_exposed(self):
        presets = model_package("parametric/parametric_generator").presets

        self.assertEqual(
            {
                preset: presets.overrides_for_preset(preset)
                for preset in ExperimentPreset
            },
            {
                ExperimentPreset.PRESET: {},
                ExperimentPreset.CONFIG: {},
            },
        )
        self.assertEqual(
            presets.locked_fields(ExperimentPreset.PRESET),
            {},
        )

    def test_empty_overrides_generate_empty_locks(self):
        presets = model_package("parametric/parametric_generator").presets

        for preset in ExperimentPreset:
            with self.subTest(preset=preset.name):
                self.assertEqual(presets.locks_for_preset(preset), {})
                self.assertEqual(presets.locked_fields(preset), {})

    def test_builder_returns_boundary_style_experiment_config(self):
        cfg = _build_config(
            input_dim=8,
            hidden_dim=4,
            output_dim=3,
        )

        self.assertIsInstance(cfg.experiment_config, ExperimentConfig)
        self.assertIsNotNone(cfg.experiment_config.input_model_config)
        self.assertIsNotNone(cfg.experiment_config.model_config)
        self.assertIsNotNone(cfg.experiment_config.output_model_config)
        self.assertIsInstance(cfg.experiment_config.input_model_config, LayerConfig)
        self.assertIsInstance(cfg.experiment_config.model_config, LayerStackConfig)
        self.assertIsInstance(cfg.experiment_config.output_model_config, LayerConfig)

        model = Model(cfg)
        self.assertEqual(model.input_model.input_dim, 8)
        self.assertEqual(model.input_model.output_dim, 4)
        self.assertEqual(model.model.input_dim, 4)
        self.assertEqual(model.model.hidden_dim, 4)
        self.assertEqual(model.model.output_dim, 4)
        self.assertEqual(model.output_model.input_dim, 4)
        self.assertEqual(model.output_model.output_dim, 3)

    def test_option_group_build_matches_flat_kwargs(self):
        stack_options = ParametricStackOptions(
            hidden_dim=7,
            num_layers=2,
            activation=ActivationOptions.MISH,
            residual_connection_option=None,
            dropout_probability=0.15,
        )
        mixture_options = ParametricMixtureOptions(
            generator_expert_option=SparseTopKMixtureOfExpertsConfig,
            top_k=2,
            num_experts=4,
            weighted_parameters_flag=True,
            clip_parameter_option=ClipParameterOptions.AFTER,
            clip_range=0.7,
        )
        sampler_options = ParametricSamplerOptions(
            threshold=0.2,
            filter_above_threshold=True,
            num_topk_samples=3,
            normalize_probabilities_flag=False,
            noisy_topk_flag=True,
            coefficient_of_variation_loss_weight=0.01,
            switch_loss_weight=0.02,
            zero_centred_loss_weight=0.03,
            mutual_information_loss_weight=0.04,
        )
        router_options = ParametricRouterOptions(
            activation=stack_options.activation,
        )
        generator_stack_options = ParametricGeneratorStackOptions(
            hidden_dim=11,
            num_layers=3,
            activation=ActivationOptions.GELU,
            dropout_probability=0.05,
        )

        flat_cfg = _build_config(
            batch_size=3,
            learning_rate=0.02,
            input_dim=8,
            hidden_dim=stack_options.hidden_dim,
            output_dim=5,
            stack_num_layers=stack_options.num_layers,
            stack_activation=stack_options.activation,
            stack_residual_connection_option=(stack_options.residual_connection_option),
            stack_dropout_probability=stack_options.dropout_probability,
            adaptive_mixture_top_k=mixture_options.top_k,
            adaptive_mixture_num_experts=mixture_options.num_experts,
            adaptive_mixture_weighted_parameters_flag=(
                mixture_options.weighted_parameters_flag
            ),
            adaptive_mixture_clip_parameter_option=(
                mixture_options.clip_parameter_option
            ),
            adaptive_mixture_clip_range=mixture_options.clip_range,
            sampler_threshold=sampler_options.threshold,
            sampler_filter_above_threshold=(sampler_options.filter_above_threshold),
            sampler_num_topk_samples=sampler_options.num_topk_samples,
            sampler_normalize_probabilities_flag=(
                sampler_options.normalize_probabilities_flag
            ),
            sampler_noisy_topk_flag=sampler_options.noisy_topk_flag,
            sampler_coefficient_of_variation_loss_weight=(
                sampler_options.coefficient_of_variation_loss_weight
            ),
            sampler_switch_loss_weight=sampler_options.switch_loss_weight,
            sampler_zero_centred_loss_weight=(sampler_options.zero_centred_loss_weight),
            sampler_mutual_information_loss_weight=(
                sampler_options.mutual_information_loss_weight
            ),
            generator_stack_hidden_dim=generator_stack_options.hidden_dim,
            generator_stack_num_layers=generator_stack_options.num_layers,
            generator_stack_activation=generator_stack_options.activation,
            generator_stack_dropout_probability=(
                generator_stack_options.dropout_probability
            ),
        )
        grouped_cfg = _build_typed_config(
            batch_size=3,
            learning_rate=0.02,
            input_dim=8,
            output_dim=5,
            stack_options=stack_options,
            mixture_options=mixture_options,
            sampler_options=sampler_options,
            router_options=router_options,
            generator_stack_options=generator_stack_options,
        )

        self.assertEqual(flat_cfg, grouped_cfg)

    def test_router_and_sampler_defaults_match_expected_structure(self):
        cfg = _build_config(
            input_dim=8,
            hidden_dim=9,
            output_dim=3,
        )
        parametric_config = (
            cfg.experiment_config.model_config.layer_config.layer_model_config
        )
        router_config = parametric_config.router_config
        router_stack = router_config.model_config
        router_layer = router_stack.layer_config
        router_linear = router_layer.layer_model_config
        sampler_config = parametric_config.sampler_config

        self.assertEqual(router_config.input_dim, 9)
        self.assertEqual(router_config.num_experts, 2)
        self.assertFalse(router_config.noisy_topk_flag)
        self.assertEqual(router_stack.input_dim, 9)
        self.assertEqual(router_stack.hidden_dim, 9)
        self.assertEqual(router_stack.output_dim, 2)
        self.assertEqual(router_stack.num_layers, 1)
        self.assertEqual(
            router_stack.last_layer_bias_option,
            LastLayerBiasOptions.DEFAULT,
        )
        self.assertFalse(router_stack.apply_output_postprocessing_flag)
        self.assertEqual(router_layer.activation, ActivationOptions.GELU)
        self.assertIsNone(router_layer.residual_config)
        self.assertEqual(router_layer.dropout_probability, 0.0)
        self.assertEqual(
            router_layer.layer_norm_position,
            LayerNormPositionOptions.DISABLED,
        )
        self.assertEqual(router_linear.input_dim, 9)
        self.assertEqual(router_linear.output_dim, 2)
        self.assertTrue(router_linear.bias_flag)
        self.assertEqual(sampler_config.top_k, 1)
        self.assertEqual(sampler_config.threshold, 0.0)
        self.assertFalse(sampler_config.filter_above_threshold)
        self.assertEqual(sampler_config.num_topk_samples, 0)
        self.assertFalse(sampler_config.normalize_probabilities_flag)
        self.assertFalse(sampler_config.noisy_topk_flag)
        self.assertEqual(sampler_config.num_experts, 2)
        self.assertEqual(sampler_config.coefficient_of_variation_loss_weight, 0.0)
        self.assertEqual(sampler_config.switch_loss_weight, 0.0)
        self.assertEqual(sampler_config.zero_centred_loss_weight, 0.0)
        self.assertEqual(sampler_config.mutual_information_loss_weight, 0.0)
        self.assertIsNone(sampler_config.router_config)

    def test_preset_builds_current_parametric_config(self):
        hidden_dim = 5
        cfg = model_package("parametric/parametric_generator").presets._preset(
            input_dim=8,
            hidden_dim=hidden_dim,
            output_dim=3,
        )
        stack_config = cfg.experiment_config.model_config
        handler_config = stack_config.layer_config
        layer_model_config = handler_config.layer_model_config

        self.assertIsInstance(
            cfg.experiment_config.input_model_config.layer_model_config,
            LinearLayerConfig,
        )
        self.assertIsInstance(
            cfg.experiment_config.output_model_config.layer_model_config,
            LinearLayerConfig,
        )
        self.assertIsInstance(handler_config, ParametricLayerHandlerConfig)
        self.assertIsInstance(layer_model_config, ParametricLayerConfig)
        self.assertIsInstance(
            layer_model_config.weight_mixture_config,
            GeneratorWeightsMixtureConfig,
        )
        self.assertIsNone(layer_model_config.bias_mixture_config)
        self.assertEqual(
            layer_model_config.routing_initialization_mode,
            AdaptiveRouterOptions.SHARED_ROUTER,
        )
        self.assertEqual(stack_config.input_dim, hidden_dim)
        self.assertEqual(stack_config.hidden_dim, hidden_dim)
        self.assertEqual(stack_config.output_dim, hidden_dim)
        self.assertTrue(stack_config.apply_output_postprocessing_flag)
        self.assertEqual(layer_model_config.input_dim, hidden_dim)
        self.assertEqual(layer_model_config.output_dim, hidden_dim)
        self.assertEqual(layer_model_config.weight_mixture_config.input_dim, hidden_dim)
        self.assertEqual(
            layer_model_config.weight_mixture_config.output_dim,
            hidden_dim,
        )

    def test_generator_weight_and_bias_configs_use_matching_moe_configs(self):
        cfg = model_package("parametric/parametric_generator").presets._preset(
            input_dim=8,
            hidden_dim=5,
            output_dim=3,
            adaptive_mixture_top_k=1,
            adaptive_mixture_num_experts=2,
            adaptive_bias_option=GeneratorBiasMixtureConfig,
        )
        parametric_config = (
            cfg.experiment_config.model_config.layer_config.layer_model_config
        )
        mixture_configs = [
            parametric_config.weight_mixture_config,
            parametric_config.bias_mixture_config,
        ]

        for mixture_config in mixture_configs:
            with self.subTest(mixture=type(mixture_config).__name__):
                generator_config = mixture_config.generator_config
                self.assertIsInstance(
                    generator_config, SparseTopKMixtureOfExpertsConfig
                )
                self.assertEqual(mixture_config.input_dim, cfg.hidden_dim)
                self.assertEqual(mixture_config.output_dim, cfg.hidden_dim)
                self.assertEqual(generator_config.input_dim, cfg.hidden_dim)
                self.assertEqual(generator_config.output_dim, cfg.hidden_dim)
                self.assertEqual(
                    generator_config.expert_model_config.input_dim,
                    cfg.hidden_dim,
                )
                self.assertEqual(
                    generator_config.expert_model_config.output_dim,
                    cfg.hidden_dim,
                )
                self.assertEqual(generator_config.top_k, mixture_config.top_k)
                self.assertEqual(
                    generator_config.num_experts,
                    mixture_config.num_experts,
                )
                self.assertEqual(
                    generator_config.routing_initialization_mode,
                    RoutingInitializationMode.DISABLED,
                )

    def test_forward_one_batch_per_dataset(self):
        batch_size = 2
        presets = model_package("parametric/parametric_generator").presets

        for dataset in dataset_options.DATASET_OPTIONS_BY_TASK[
            dataset_options.DEFAULT_EXPERIMENT_TASK
        ]:
            with self.subTest(dataset=dataset.__name__):
                cfg = presets.get_config(ExperimentPreset.PRESET, dataset)[0]
                model = Model(cfg)
                model.eval()
                X = self._fake_batch(dataset, batch_size)

                with torch.no_grad():
                    logits, auxiliary_loss = model(X)

                self.assertEqual(logits.shape, (batch_size, dataset.num_classes))
                self.assertEqual(auxiliary_loss.shape, torch.Size([]))

    @pytest.mark.training
    def test_all_presets_train_one_epoch(self):
        presets = model_package("parametric/parametric_generator").presets
        dataset = dataset_options.DATASET_OPTIONS_BY_TASK[
            dataset_options.DEFAULT_EXPERIMENT_TASK
        ][0]

        for preset in ExperimentPreset:
            with self.subTest(preset=preset.name):
                cfg = presets.get_config(preset, dataset)[0]
                model = Model(cfg)
                datamodule = RandomImageClassificationDataModule(dataset)

                tiny_cpu_trainer().fit(model, datamodule=datamodule)

    def test_model_step_accepts_tuple_output(self):
        batch_size = 2
        cfg = model_package("parametric/parametric_generator").presets._preset(
            input_dim=8, hidden_dim=4, output_dim=3
        )
        model = Model(cfg)
        X = torch.randn(batch_size, 1, 2, 4)
        y = torch.tensor([0, 2])

        output = model._model_step((X, y))

        self.assertEqual(output.total_loss.shape, torch.Size([]))
        self.assertEqual(output.logits.shape, (batch_size, 3))
        self.assertEqual(output.labels.shape, (batch_size,))

    def _fake_batch(self, dataset: type, batch_size: int) -> torch.Tensor:
        return torch.randn(
            batch_size,
            dataset.num_channels,
            dataset.default_height,
            dataset.default_width,
        )


if __name__ == "__main__":
    unittest.main()
