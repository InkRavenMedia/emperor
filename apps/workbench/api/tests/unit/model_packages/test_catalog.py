from __future__ import annotations

import os
import unittest

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from emperor_workbench.inspection import InspectionFailure
from tests.support.inspection import (
    discover_models,
    inspect_model,
    list_model_datasets,
    list_model_monitors,
    list_model_presets,
)
from tests.support.model_packages import model_identity_resolver


class InspectorDiscoveryTests(unittest.TestCase):
    def test_model_discovery_lists_expected_packages(self) -> None:
        models = set(discover_models())
        self.assertGreaterEqual(
            models,
            {
                "bert/linear",
                "bert/linear_adaptive",
                "bert/expert_linear",
                "bert/expert_linear_adaptive",
                "experts/linear",
                "experts/linear_adaptive",
                "gpt/linear",
                "gpt/linear_adaptive",
                "gpt/expert_linear",
                "gpt/expert_linear_adaptive",
                "linears/linear",
                "linears/linear_adaptive",
                "mlp_mixer/linear",
                "mlp_mixer/linear_adaptive",
                "mlp_mixer/expert_linear",
                "mlp_mixer/expert_linear_adaptive",
                "parametric/parametric_generator",
                "parametric/parametric_matrix",
                "parametric/parametric_vector",
                "transformer/linear",
                "transformer/linear_adaptive",
                "transformer/expert_linear",
                "transformer/expert_linear_adaptive",
                "vit/linear",
                "vit/linear_adaptive",
                "vit/expert_linear",
                "vit/expert_linear_adaptive",
            },
        )

    def test_removed_vit_cluster_model_is_rejected(self) -> None:
        retired_model = "vit/expert_linear_adaptive_cluster"
        self.assertIsNone(model_identity_resolver()(retired_model))
        with self.assertRaisesRegex(InspectionFailure, "Unknown model"):
            list_model_presets(retired_model)

    def test_preset_discovery_for_linear(self) -> None:
        presets = list_model_presets("linears/linear")
        preset_names = {preset["name"] for preset in presets}
        self.assertIn("baseline", preset_names)
        self.assertIn("recurrent-gating-halting", preset_names)

    def test_flat_model_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(InspectionFailure, "Invalid model name"):
            list_model_presets("linear")

    def test_removed_neuron_model_ids_are_rejected(self) -> None:
        for model in (
            "linear",
            "linear_adaptive",
            "expert_linear",
            "expert_linear_adaptive",
        ):
            retired_id = f"neuron/{model}"
            with self.subTest(model=retired_id):
                self.assertIsNone(model_identity_resolver()(retired_id))
                with self.assertRaisesRegex(InspectionFailure, "Unknown model"):
                    list_model_presets(retired_id)

    def test_dataset_discovery_for_linear(self) -> None:
        payload = list_model_datasets("linears/linear")
        self.assertEqual(payload["defaultExperimentTask"], "image-classification")
        self.assertEqual(
            [group["experimentTask"] for group in payload["datasetGroups"]],
            [
                "image-classification",
                "mixed-image-classification",
                "masked-image-pretraining",
            ],
        )
        self.assertEqual(
            [dataset["name"] for dataset in payload["datasetGroups"][2]["datasets"]],
            [
                "MixedImageClassification",
                "Mnist",
                "FashionMNIST",
                "Cifar10",
                "Cifar100",
                "JointImageClassificationWithSVHN",
                "JointImageClassification",
            ],
        )
        reconstructed = {
            dataset["name"]: dataset["outputDim"]
            for dataset in payload["datasetGroups"][2]["datasets"]
        }
        self.assertEqual(reconstructed["Mnist"], 784)
        self.assertEqual(reconstructed["MixedImageClassification"], 3 * 32 * 32)

        group = payload["datasetGroups"][0]
        self.assertEqual(group["experimentTask"], "image-classification")
        datasets = group["datasets"]
        dataset_by_name = {dataset["name"]: dataset for dataset in datasets}

        self.assertIn("Mnist", dataset_by_name)
        self.assertEqual(dataset_by_name["Mnist"]["inputDim"], 784)
        self.assertEqual(dataset_by_name["Mnist"]["outputDim"], 10)
        self.assertIn("Cifar10", dataset_by_name)

    def test_dataset_discovery_for_mlp_mixer_image_classification(self) -> None:
        for backend in (
            "linear",
            "linear_adaptive",
            "expert_linear",
            "expert_linear_adaptive",
        ):
            with self.subTest(backend=backend):
                payload = list_model_datasets(f"mlp_mixer/{backend}")
                self.assertEqual(
                    payload["defaultExperimentTask"],
                    "image-classification",
                )
                self.assertEqual(
                    [
                        dataset["name"]
                        for dataset in payload["datasetGroups"][0]["datasets"]
                    ],
                    ["Mnist", "FashionMNIST", "Cifar10", "Cifar100"],
                )

    def test_dataset_discovery_for_gpt_uses_causal_language_modeling(self) -> None:
        payload = list_model_datasets("gpt/linear")

        self.assertEqual(
            payload["defaultExperimentTask"],
            "causal-language-modeling",
        )
        self.assertEqual(len(payload["datasetGroups"]), 1)
        group = payload["datasetGroups"][0]
        self.assertEqual(group["experimentTask"], "causal-language-modeling")
        self.assertEqual(
            [dataset["name"] for dataset in group["datasets"]],
            [
                "WikiText2",
                "PennTreebank",
                "WikiText103",
                "OpenWebText",
                "WikiText103Hierarchical",
            ],
        )

    def test_vit_discovers_replacement_and_inspects_historical_mixed_task(self) -> None:
        package = "vit/expert_linear_adaptive"
        task = "mixed-image-classification"
        payload = list_model_datasets(package)
        group = next(
            group
            for group in payload["datasetGroups"]
            if group["experimentTask"] == task
        )
        self.assertTrue(group["historical"])
        replacement = next(
            group
            for group in payload["datasetGroups"]
            if group["experimentTask"] == "image-classification-reconstruction"
        )
        self.assertFalse(replacement.get("historical", False))
        self.assertEqual(
            [
                (dataset["name"], dataset["outputDim"])
                for dataset in replacement["datasets"]
            ],
            [("MixedImagePretrainingExtended", 1140)],
        )
        self.assertEqual(
            [
                (dataset["name"], dataset["inputDim"], dataset["outputDim"])
                for dataset in group["datasets"]
            ],
            [
                ("MixedImageClassification", 3 * 32 * 32, 105),
                ("MixedImageClassificationExtended", 3 * 32 * 32, 1_007),
            ],
        )
        inspected = inspect_model(
            package,
            "baseline",
            experiment_task=task,
            overrides={"output_weight_mixture_num_experts": 12},
        )
        (projection,) = [
            node
            for node in inspected["nodes"]
            if node["typeName"] == "MatrixWeightsMixture"
            and node["path"].startswith("encoder.output.")
        ]
        self.assertEqual(projection["details"]["outputDim"], 105)

    def test_vit_inspects_joint_objectives_with_independent_head_banks(self) -> None:
        task = "image-classification-reconstruction"
        dataset = "MixedImagePretrainingExtended"
        for variant in (
            "linear",
            "linear_adaptive",
            "expert_linear",
            "expert_linear_adaptive",
        ):
            package = f"vit/{variant}"
            with self.subTest(package=package):
                group = next(
                    item
                    for item in list_model_datasets(package)["datasetGroups"]
                    if item["experimentTask"] == task
                )
                self.assertFalse(group.get("historical", False))
                self.assertEqual(
                    [item["name"] for item in group["datasets"]], [dataset]
                )
                result = inspect_model(
                    package,
                    "baseline",
                    experiment_task=task,
                    dataset=dataset,
                    overrides={
                        "hidden_dim": 8,
                        "stack_num_layers": 1,
                        "image_patch_size": 5,
                        "image_patch_stride": 3,
                        "objective": "BOTH",
                        "classifier_head_option": "ADAPTIVE_LINEAR",
                        "classifier_head_bank_size": 12,
                        "reconstruction_head_option": "ADAPTIVE_LINEAR",
                        "reconstruction_head_bank_size": 64,
                    },
                )
                banks = {
                    node["path"].split(".")[1]: (
                        node["details"]["outputDim"],
                        node["details"]["numExperts"],
                    )
                    for node in result["nodes"]
                    if node["typeName"] == "MatrixWeightsMixture"
                    and node["path"].startswith(
                        ("network.classifier.", "network.decoder.")
                    )
                }
                self.assertEqual(banks, {"classifier": (1140, 12), "decoder": (75, 64)})

    def test_transformer_discovery_exposes_translation_directions_and_dims(
        self,
    ) -> None:
        for model in (
            "transformer/linear",
            "transformer/linear_adaptive",
            "transformer/expert_linear",
            "transformer/expert_linear_adaptive",
        ):
            with self.subTest(model=model):
                payload = list_model_datasets(model)
                self.assertEqual(
                    payload["defaultExperimentTask"],
                    "text-translation",
                )
                self.assertEqual(len(payload["datasetGroups"]), 1)
                group = payload["datasetGroups"][0]
                self.assertEqual(group["experimentTask"], "text-translation")
                datasets = group["datasets"]
                self.assertEqual(
                    [dataset["name"] for dataset in datasets],
                    ["Multi30kDeEn", "Multi30kEnDe"],
                )
                self.assertTrue(
                    all(dataset["inputDim"] == 8192 for dataset in datasets)
                )
                self.assertTrue(
                    all(dataset["outputDim"] == 8192 for dataset in datasets)
                )

    def test_monitor_discovery_for_model_packages(self) -> None:
        linear_monitors = list_model_monitors("linears/linear")
        linear_monitor_by_name = {
            monitor["name"]: monitor for monitor in linear_monitors
        }
        adaptive_monitor_by_name = {
            monitor["name"]: monitor
            for monitor in list_model_monitors("experts/linear_adaptive")
        }
        attention_monitor_by_name = {
            monitor["name"]: monitor for monitor in list_model_monitors("bert/linear")
        }
        parametric_monitor_by_name = {
            monitor["name"]: monitor
            for monitor in list_model_monitors("parametric/parametric_matrix")
        }
        mixer_monitor_names = {
            monitor["name"]
            for monitor in list_model_monitors("mlp_mixer/expert_linear_adaptive")
        }

        self.assertEqual(
            [monitor["name"] for monitor in linear_monitors],
            [
                "linear",
                "recurrent-layer",
                "layer-controller",
                "halting",
                "memory",
                "sampler",
                "neuron_cluster",
            ],
        )
        for monitor in linear_monitors:
            self.assertFalse(monitor["defaultEnabled"])
        self.assertEqual(linear_monitor_by_name["linear"]["kinds"], ["scalar"])
        self.assertEqual(
            linear_monitor_by_name["recurrent-layer"]["kinds"],
            ["scalar", "histogram", "image"],
        )
        self.assertEqual(
            linear_monitor_by_name["layer-controller"]["kinds"],
            ["scalar"],
        )
        self.assertEqual(
            linear_monitor_by_name["halting"]["kinds"],
            ["scalar", "histogram", "image"],
        )
        self.assertEqual(
            linear_monitor_by_name["memory"]["kinds"],
            ["scalar"],
        )
        self.assertEqual(
            set(adaptive_monitor_by_name),
            {
                "linear",
                "adaptive",
                "sampler",
                "weight-bank",
                "recurrent-layer",
                "layer-controller",
                "memory",
                "neuron_cluster",
            },
        )
        self.assertIn("image", adaptive_monitor_by_name["sampler"]["kinds"])
        self.assertEqual(
            set(attention_monitor_by_name),
            {
                "attention",
                "recurrent-layer",
                "layer-controller",
                "memory",
                "neuron_cluster",
            },
        )
        self.assertFalse(attention_monitor_by_name["attention"]["defaultEnabled"])
        self.assertIn("image", attention_monitor_by_name["attention"]["kinds"])
        self.assertEqual(
            set(parametric_monitor_by_name),
            {"parametric", "layer-controller", "neuron_cluster"},
        )
        self.assertFalse(parametric_monitor_by_name["parametric"]["defaultEnabled"])
        self.assertIn("histogram", parametric_monitor_by_name["parametric"]["kinds"])
        self.assertEqual(
            mixer_monitor_names,
            {
                "mixer",
                "layer-controller",
                "sampler",
                "adaptive",
                "weight-bank",
                "neuron_cluster",
            },
        )

    def test_one_preset_in_every_model_package_is_inspectable(self) -> None:
        for model in discover_models():
            with self.subTest(model=model):
                preset = list_model_presets(model)[0]["name"]
                result = inspect_model(model, preset)
                self.assertGreater(len(result["nodes"]), 0)
                self.assertGreater(len(result["edges"]), 0)

    def test_vit_three_neuron_chain_exposes_each_encoder_in_the_graph(self) -> None:
        result = inspect_model("vit/expert_linear_adaptive", "three-neuron-chain")
        paths = {node["path"] for node in result["nodes"]}
        for x in range(1, 4):
            nucleus = f"transformer.cluster.neuron_{x}_1_1.nucleus"
            self.assertIn(nucleus, paths)
            self.assertIn(f"{nucleus}.model", paths)

    def test_linear_cluster_override_exposes_each_neuron_in_the_graph(self) -> None:
        result = inspect_model(
            "linears/linear",
            "baseline",
            overrides={"cluster_flag": True, "cluster_x_axis_total_neurons": 2},
        )
        paths = {node["path"] for node in result["nodes"]}
        for x in (1, 2):
            self.assertTrue(
                any(path.endswith(f"neuron_{x}_1_1.nucleus") for path in paths)
            )


if __name__ == "__main__":
    unittest.main()
