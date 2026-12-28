from __future__ import annotations

import os
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from model_runtime.inspection import (
    InspectionResult,
    configuration_schema,
    search_space_schema,
)
from models.catalog import discover_model_packages

from emperor_workbench.api.v1.inspection._mapping import inspection_response
from emperor_workbench.api.v1.model_packages._mapping import (
    config_schema_response,
    search_space_response,
)
from emperor_workbench.api.v1.model_packages._routes import (
    _config_schema as http_config_schema,
)
from emperor_workbench.api.v1.model_packages._routes import (
    _search_space as http_search_space,
)
from emperor_workbench.inspection import (
    InProcessInspectionExecutor,
    InspectionFailure,
    InspectionService,
)
from emperor_workbench.model_packages import (
    ModelPackageCatalog,
    ModelPackageFailure,
    SelectedModelPackage,
)
from emperor_workbench.project_adapter import (
    ModelPackageReference,
    ProjectAdapterClient,
    ProjectAdapterFailure,
)
from tests.support.model_packages import project_adapter_client


def _metadata_payload() -> dict[str, object]:
    return {
        "default_experiment_task": "image-classification",
        "presets": [
            {
                "name": "baseline",
                "label": "BASELINE",
                "description": "Baseline preset.",
            }
        ],
        "dataset_groups": [
            {
                "experiment_task": "image-classification",
                "label": "Image classification",
                "datasets": [
                    {
                        "name": "Mnist",
                        "label": "MNIST",
                        "input_dim": 784,
                        "output_dim": 10,
                    }
                ],
            }
        ],
        "monitors": [
            {
                "name": "activation",
                "label": "Activation",
                "description": "Activation statistics.",
                "kinds": ["scalar"],
                "defaultEnabled": False,
            }
        ],
        "runtime_defaults": {
            "HIDDEN_DIM": 128,
            "NESTED": {
                "axes": [
                    1,
                    {
                        "enabled": True,
                    },
                ]
            },
        },
    }


def _selected_with_metadata(payload: object) -> SelectedModelPackage:
    client = Mock(spec=ProjectAdapterClient)
    client._package_metadata.return_value = payload
    return SelectedModelPackage(ModelPackageReference("linears", "linear", client))


class InspectionAdapterEquivalenceTests(unittest.TestCase):
    def test_terminal_balancing_options_require_an_active_terminal(self) -> None:
        selector = "CLUSTER_TERMINAL_BALANCING_OPTION"
        selection = "CLUSTER_TERMINAL_SELECTION_OPTION"
        router = "CLUSTER_TERMINAL_ROUTER_OPTION"
        gain = "CLUSTER_TERMINAL_BALANCING_GAIN"
        entry = "CLUSTER_ENTRY_TOP_K"
        for key in ("vit/linear", "linears/linear", "gpt/linear"):
            with self.subTest(model=key):
                selected = self.catalog().select(key)
                schema = config_schema_response(selected.configuration("baseline"))
                space = search_space_response(selected.search_space("baseline"))
                fields = {field.key: field for field in schema.fields}
                axes = {axis.key: axis for axis in space.axes}
                if key == "gpt/linear":
                    self.assertFalse(
                        {selector, gain, selection, router, entry} & fields.keys()
                    )
                    self.assertNotIn(selector, axes)
                    self.assertNotIn(selection, axes)
                    self.assertNotIn(router, axes)
                    continue
                self.assertEqual(fields[router].label, "Terminal router")
                self.assertCountEqual(fields[router].choices, ["BRANCH", "CENTROID"])
                self.assertEqual(axes[router].values, fields[router].choices)
                self.assertEqual(
                    fields["CLUSTER_TERMINAL_CENTROID_GAIN"].label, "Centroid gain"
                )
                self.assertEqual(fields[selection].label, "Terminal selection")
                self.assertEqual(fields[selection].choices, ["PRICE"])
                self.assertEqual(axes[selection].values, fields[selection].choices)
                self.assertNotIn("CLUSTER_TERMINAL_TRANSPORT_PROBABILITY", fields)
                option = fields[selector]
                self.assertEqual(option.label, "Terminal balancing")
                self.assertEqual(option.section, "Routing")
                self.assertEqual(option.flag, "--cluster-terminal-balancing-option")
                self.assertIn("SIGN", option.choices)
                self.assertEqual(axes[selector].values, option.choices)
                self.assertEqual(axes[selector].label, option.label)
                for field in (
                    option,
                    fields[gain],
                    fields[selection],
                    fields[router],
                    fields[entry],
                    fields["CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG"],
                    fields["CLUSTER_ENTRY_ROUTER_MODEL_CONFIG"],
                    fields["CLUSTER_TERMINAL_ROUTER_HIDDEN_DIM"],
                ):
                    self.assertTrue(field.nullable)
                    self.assertIsNone(field.default)
                    conditions = {c.key: c.values for c in field.applicableWhen}
                    self.assertEqual(conditions["CLUSTER_FLAG"], [True])
                    if key.startswith("vit/"):
                        self.assertEqual(
                            conditions["CLUSTER_ROUTING_MODE"], ["LEARNED"]
                        )
                    else:
                        self.assertNotIn("CLUSTER_ROUTING_MODE", conditions)
                    if field.key == gain:
                        self.assertIn("SIGN", conditions[selector])

    def test_terminal_transport_is_limited_to_language_packages(self) -> None:
        selector = "CLUSTER_TERMINAL_SELECTION_OPTION"
        transport = {
            "CLUSTER_TERMINAL_TRANSPORT_PROBABILITY": "0",
            "CLUSTER_TERMINAL_TRANSPORT_TEMPERATURE": "0.5",
            "CLUSTER_TERMINAL_TRANSPORT_SOFTMAX": "false",
        }
        cases = (
            ("bert/linear", "PennTreebankBertPretraining", "bert-pretraining"),
            ("transformer/linear", "Multi30kDeEn", "text-translation"),
        )
        for key, dataset, task in cases:
            with self.subTest(model=key):
                selected = self.catalog().select(key)
                schema = config_schema_response(selected.configuration("baseline"))
                space = search_space_response(selected.search_space("baseline"))
                fields = {field.key: field for field in schema.fields}
                axes = {axis.key: axis for axis in space.axes}
                self.assertEqual(fields[selector].choices, ["PRICE", "SINKHORN"])
                self.assertEqual(axes[selector].values, fields[selector].choices)
                for name in transport:
                    conditions = {c.key: c.values for c in fields[name].applicableWhen}
                    self.assertEqual(conditions[selector], ["SINKHORN"])
                    self.assertTrue(fields[name].label.startswith("Transport "))
                result = InspectionService(InProcessInspectionExecutor()).inspect(
                    selected,
                    preset="baseline",
                    overrides={
                        "CLUSTER_FLAG": "true",
                        "CLUSTER_ROUTING_MODE": "LEARNED",
                        "CLUSTER_TERMINAL_TOP_K": "2",
                        selector: "SINKHORN",
                        **transport,
                    },
                    dataset=dataset,
                    experiment_task=task,
                )
                clusters = [n for n in result.nodes if n.type_name == "NeuronCluster"]
                self.assertTrue(clusters)
                for cluster in clusters:
                    self.assertEqual(
                        cluster.details["terminal_selection"], "SinkhornSelection"
                    )

    def test_terminal_inspection_keeps_entry_selection_independent(self) -> None:
        selected = self.catalog().select("linears/linear")
        inspector = InspectionService(InProcessInspectionExecutor())
        route = {
            "CLUSTER_FLAG": "true",
            "CLUSTER_X_AXIS_TOTAL_NEURONS": "3",
            "CLUSTER_ENTRY_TOP_K": "1",
            "CLUSTER_TERMINAL_TOP_K": "3",
        }
        cases = (
            (
                "terminal_balance",
                "SignBalance",
                {
                    "CLUSTER_TERMINAL_BALANCING_OPTION": "SIGN",
                    "CLUSTER_TERMINAL_BALANCING_GAIN": "0",
                },
            ),
            (
                "terminal_selection",
                "PriceSelection",
                {
                    "CLUSTER_TERMINAL_SELECTION_OPTION": "PRICE",
                    "CLUSTER_TERMINAL_PRICE_ITERATIONS": "3",
                },
            ),
            (
                "terminal_router",
                "BranchRouter",
                {"CLUSTER_TERMINAL_ROUTER_OPTION": "BRANCH"},
            ),
            (
                "terminal_router",
                "CentroidRouter",
                {
                    "CLUSTER_TERMINAL_ROUTER_OPTION": "CENTROID",
                    "CLUSTER_TERMINAL_CENTROID_GAIN": "0",
                    "CLUSTER_TERMINAL_CENTROID_RETENTION": "0.95",
                },
            ),
        )
        for field, kind, settings in cases:
            with self.subTest(kind=kind):
                result = inspector.inspect(
                    selected,
                    preset="baseline",
                    overrides={**route, **settings},
                    dataset="Mnist",
                )
                (cluster,) = (n for n in result.nodes if n.type_name == "NeuronCluster")
                self.assertEqual(cluster.details[field], kind)
                self.assertEqual(cluster.details["terminal_top_k"], 3)
                self.assertEqual(cluster.details["entry_top_k"], 1)
                policies = [n for n in result.nodes if n.type_name == kind]
                self.assertEqual(len(policies), 3)
                if kind != "BranchRouter":
                    for policy in policies:
                        self.assertEqual(policy.parameter_count, 0)
                else:
                    self.assertTrue(
                        any(n.type_name == "ArrivalAnchors" for n in result.nodes)
                    )

    def test_terminal_inspection_rejects_penalties_and_stale_settings(self) -> None:
        selected = self.catalog().select("vit/linear")
        inspector = InspectionService(InProcessInspectionExecutor())
        route = {
            "CLUSTER_FLAG": "true",
            "CLUSTER_ROUTING_MODE": "LEARNED",
            "CLUSTER_TERMINAL_BALANCING_OPTION": "SIGN",
        }
        invalid = (
            {"CLUSTER_TERMINAL_SAMPLER_SWITCH_LOSS_WEIGHT": "0.02"},
            {"CLUSTER_ROUTING_BALANCE_LOSS_WEIGHT": "0.02"},
            {"CLUSTER_TERMINAL_BALANCING_GAIN": "-1"},
            {"CLUSTER_ROUTING_MODE": "SEQUENTIAL"},
            {"CLUSTER_TERMINAL_PRICE_ITERATIONS": "3"},
            {"CLUSTER_TERMINAL_SELECTION_OPTION": "SINKHORN"},
            {"CLUSTER_TERMINAL_SELECTION_OPTION": "PRICE"},
            {"CLUSTER_TERMINAL_ROUTER_OPTION": "BRANCH"},
            {"CLUSTER_TERMINAL_CENTROID_GAIN": "0"},
            {"CLUSTER_TERMINAL_DERIVATIVE_GAIN": "0"},
            {
                "CLUSTER_TERMINAL_BALANCING_OPTION": "EXACT",
                "CLUSTER_TERMINAL_SAMPLER_NORMALIZE_PROBABILITIES_FLAG": "true",
            },
        )
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(InspectionFailure):
                inspector.inspect(
                    selected,
                    preset="baseline",
                    overrides={**route, **settings},
                    dataset="Mnist",
                )

    def test_feedback_selector_and_search_use_the_same_enum(self) -> None:
        for key in ("vit/expert_linear_adaptive", "linears/linear", "gpt/linear"):
            with self.subTest(model=key):
                selected = self.catalog().select(key)
                schema = config_schema_response(selected.configuration("baseline"))
                space = search_space_response(selected.search_space("baseline"))
                fields = {field.key: field for field in schema.fields}
                axes = {axis.key: axis for axis in space.axes}
                if key == "gpt/linear":
                    self.assertNotIn("FEEDBACK_OPTION", fields)
                    self.assertNotIn("FEEDBACK_OPTION", axes)
                    self.assertNotIn("UPDATE_OPTION", fields)
                    self.assertNotIn("UPDATE_OPTION", axes)
                    continue
                update = fields["UPDATE_OPTION"]
                self.assertEqual(update.label, "Neuron update")
                self.assertEqual(update.flag, "--update-option")
                self.assertEqual(update.choices, ["BATCH", "PER_VISIT"])
                self.assertEqual(axes[update.key].values, update.choices)
                self.assertEqual(axes[update.key].label, update.label)
                self.assertEqual(update.applicableWhen[0].key, "FEEDBACK_OPTION")
                optimizer = fields["LOCAL_LEARNING_OPTIMIZER_OPTION"]
                self.assertEqual(optimizer.applicableWhen[0].key, update.key)
                self.assertEqual(optimizer.applicableWhen[0].values, ["PER_VISIT"])
                selector = fields["FEEDBACK_OPTION"]
                self.assertEqual(selector.label, "Neuron feedback")
                self.assertEqual(selector.flag, "--feedback-option")
                self.assertEqual(selector.type, "enum")
                self.assertEqual(selector.default, "DISABLED")
                self.assertEqual(
                    selector.choices,
                    ["DISABLED", "RECONSTRUCTION", "MEMORY", "SYNTHETIC", "ALL"],
                )
                self.assertEqual(axes[selector.key].values, selector.choices)
                self.assertEqual(axes[selector.key].label, selector.label)
                controllers = {
                    condition.key: condition.values
                    for condition in selector.applicableWhen
                }
                self.assertEqual(controllers["CLUSTER_FLAG"], [True])
                if key.startswith("vit/"):
                    self.assertEqual(controllers["CLUSTER_ROUTING_MODE"], ["LEARNED"])
                else:
                    self.assertNotIn("CLUSTER_ROUTING_MODE", controllers)

    def test_vit_predictor_and_reader_controls_are_independent(self) -> None:
        selected = self.catalog().select("vit/expert_linear_adaptive")
        fields = {
            f.key: f
            for f in config_schema_response(selected.configuration("baseline")).fields
        }
        owner = fields["CLUSTER_HALTING_OWNER"]
        self.assertEqual(owner.default, "CLUSTER")
        self.assertIn("WINNING_NEURON", owner.choices)
        for role in (
            "RECURRENT_HALTING",
            "CLUSTER_HALTING",
            "RESIDUAL_QUERY",
            "CLUSTER_RESIDUAL_QUERY",
        ):
            selector = fields[f"{role}_MODEL_OPTION"]
            self.assertIn("ADAPTIVE_LINEAR", selector.choices)
            self.assertIn("LINEAR_STACK", selector.choices)
            custom = fields[f"{role}_MODEL_CONFIG"]
            self.assertEqual(custom.type, "json")
            self.assertTrue(custom.hasFlatControls)
            for key in (
                "STACK_NUM_LAYERS",
                "ADAPTIVE_GENERATOR_STACK_NUM_LAYERS",
                "WEIGHT_MIXTURE_NUM_EXPERTS",
            ):
                field = fields[f"{role}_{key}"]
                self.assertEqual(field.type, "int")
                self.assertEqual(field.flag, "--" + field.key.lower().replace("_", "-"))
            matrix = fields[f"{role}_WEIGHT_MIXTURE_NUM_EXPERTS"]
            conditions = {rule.key: rule.values for rule in matrix.applicableWhen}
            self.assertEqual(conditions[selector.key], ["ADAPTIVE_LINEAR"])
            self.assertEqual(
                conditions[f"{role}_WEIGHT_OPTION"], ["MatrixWeightsMixtureConfig"]
            )

    def test_image_compression_restoration_controls_keep_generator_json_visible(
        self,
    ) -> None:
        for model in ("vit/linear", "mlp_mixer/expert_linear_adaptive"):
            selected = self.catalog().select(model)
            schema = config_schema_response(selected.configuration("baseline"))
            fields = {field.key: field for field in schema.fields}
            for owner in ("CLUSTER_NUCLEUS", "RECURRENT", "STACK", "LAYER"):
                with self.subTest(model=model, owner=owner):
                    prefix = f"{owner}_COMPRESSION"
                    selector = fields[f"{prefix}_RESTORATION_OPTION"]
                    self.assertEqual(selector.type, "enum")
                    self.assertEqual(
                        selector.choices, ["DECOMPRESS", "PRESERVE_AND_APPEND"]
                    )
                    self.assertIn("PRESERVE_AND_APPEND", selector.description)
                    gate = fields[f"{prefix}_GENERATOR_GATE_FLAG"]
                    self.assertEqual(gate.type, "bool")
                    self.assertIn("0.01", gate.description)
                    conditions = {c.key: c.values for c in gate.applicableWhen}
                    self.assertEqual(conditions[selector.key], ["PRESERVE_AND_APPEND"])
                    template = fields[f"{prefix}_CONFIG"]
                    self.assertEqual(template.type, "json")
                    self.assertFalse(template.hasFlatControls)
                    self.assertIn("generator_model_config", template.description)
                    self.assertIn("method_config", template.description)
                    decoder = fields[f"{prefix}_DECODER_OPTION"]
                    self.assertEqual(
                        decoder.choices, ["CROSS_ATTENTION", "TOKEN_FUSER"]
                    )
                    self.assertIn("native", decoder.description)

    def test_compression_decoder_is_visible_in_the_inspection_graph(self) -> None:
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            self.catalog().select("vit/linear"),
            preset="baseline",
            dataset="Mnist",
            overrides={
                "IMAGE_PATCH_SIZE": "14",
                "STACK_COMPRESSION_OPTION": "SUPER_TOKEN",
                "STACK_COMPRESSION_SLOTS": "3",
                "STACK_COMPRESSION_DECODER_OPTION": "TOKEN_FUSER",
            },
        )
        nodes = {node.path: node for node in inspection_response(result).nodes}
        details = nodes["transformer.compressor"].details
        self.assertEqual(details["compressionMethod"], "SUPER_TOKEN")
        self.assertEqual(details["decoderOption"], "TOKEN_FUSER")
        self.assertEqual(details["restorationOption"], "DECOMPRESS")
        self.assertEqual(details["patchGrid"], [2, 2])
        self.assertIn("transformer.compressor.decoder", nodes)

    def test_image_compression_graph_exposes_the_preserved_prefix(self) -> None:
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            self.catalog().select("vit/linear"),
            preset="baseline",
            dataset="Mnist",
            overrides={
                "IMAGE_PATCH_SIZE": "14",
                "STACK_COMPRESSION_OPTION": "TOKEN_MIXER",
                "STACK_COMPRESSION_SLOTS": "2",
                "STACK_COMPRESSION_RESTORATION_OPTION": "PRESERVE_AND_APPEND",
            },
        )
        nodes = {node.path: node for node in inspection_response(result).nodes}
        details = nodes["transformer.compressor"].details
        self.assertEqual(details["restorationOption"], "PRESERVE_AND_APPEND")
        self.assertEqual(details["preservedPositions"], 2)
        self.assertEqual(details["generatedPositions"], 3)
        self.assertFalse(details["generatorGate"])
        self.assertIn("transformer.compressor.generator_model", nodes)
        self.assertNotIn("transformer.compressor.decompression_model", nodes)

    def test_masked_word_mixer_exposes_flat_controls_and_text_dataset(self) -> None:
        selected = self.catalog().select("mlp_mixer/expert_linear_adaptive")
        response = config_schema_response(selected.configuration("baseline"))
        fields = {field.key: field for field in response.fields}
        expected = {
            "HIERARCHICAL_MASKED_WORD_FLAG": "bool",
            "HIERARCHICAL_BYTE_EMBEDDING_DIM": "int",
            "HIERARCHICAL_BYTE_ENCODER_NUM_LAYERS": "int",
            "TOKEN_MIXER_EXPERT_OPTION": "class",
            "EXPERT_OPTION": "class",
            "TOKEN_MIXER_STACK_HIDDEN_DIM": "int",
            "TOKEN_MIXER_NUM_LAYERS": "int",
            "TOKEN_MIXER_SOURCE_MEMORY_CHUNK_SIZE": "int",
            "TOKEN_MIXER_SOURCE_MEMORY_MODEL_OPTION": "enum",
            "TOKEN_MIXER_SOURCE_MEMORY_MODEL_BIAS_FLAG": "bool",
            "RECURRENT_MIN_STEPS": "int",
            "RECURRENT_PONDER_COST_WEIGHT": "float",
        }
        for key, kind in expected.items():
            with self.subTest(key=key):
                self.assertEqual(fields[key].type, kind)
                self.assertEqual(fields[key].flag, "--" + key.lower().replace("_", "-"))
        sections = {
            "HIERARCHICAL_MASKED_WORD_FLAG": ["Hierarchical Masked-Word Options"],
            "TOKEN_MIXER_STACK_HIDDEN_DIM": [
                "Mlp Mixer Options",
                "Token Mixer Stack Options",
            ],
            "TOKEN_MIXER_SOURCE_MEMORY_CHUNK_SIZE": [
                "Token Mixer Source Memory Options"
            ],
            "TOKEN_MIXER_SOURCE_MEMORY_MODEL_OPTION": [
                "Token Mixer Source Memory Options"
            ],
            "RECURRENT_MIN_STEPS": [
                "Recurrent Layer Options",
                "Recurrent Halting Options",
            ],
        }
        for key, section_path in sections.items():
            with self.subTest(key=key):
                self.assertEqual(fields[key].sectionPath, section_path)
        self.assertEqual(
            fields["TOKEN_MIXER_SOURCE_MEMORY_MODEL_OPTION"].choices,
            ["LINEAR", "LINEAR_STACK", "RECURRENT_LINEAR"],
        )
        self.assertTrue(
            fields["TOKEN_MIXER_SOURCE_MEMORY_MODEL_CONFIG"].hasFlatControls
        )
        self.assertTrue(
            any(
                group.experiment_task == "bert-pretraining"
                and any(
                    dataset.name == "WikiText103BertHierarchical"
                    for dataset in group.datasets
                )
                for group in selected.metadata().dataset_groups
            )
        )

    def test_json_fields_have_flat_workbench_controls(self) -> None:
        for package in discover_model_packages():
            response = config_schema_response(configuration_schema(package))
            search_axes = search_space_schema(package).axes
            self.assertFalse(
                any(axis.value_type == "json" for axis in search_axes),
                f"{package.catalog_key} must expose flat search axes.",
            )
            for field in response.fields:
                if field.type == "json":
                    with self.subTest(model=package.catalog_key, field=field.key):
                        self.assertTrue(
                            field.hasFlatControls,
                            "Expose flat controls before adding a JSON field.",
                        )

    def test_json_editor_is_preserved_when_flat_controls_are_unavailable(self) -> None:
        package = next(
            package
            for package in discover_model_packages()
            if package.catalog_key == "bert/linear"
        )
        schema = configuration_schema(package)
        response = config_schema_response(
            replace(
                schema,
                fields=tuple(
                    field
                    for field in schema.fields
                    if field.key != "ATTN_SOURCE_MEMORY_MODEL_OPTION"
                ),
            )
        )
        structured_field = next(
            field
            for field in response.fields
            if field.key == "ATTN_SOURCE_MEMORY_MODEL_CONFIG"
        )
        self.assertFalse(structured_field.hasFlatControls)

    def catalog(self) -> ModelPackageCatalog:
        return ModelPackageCatalog(project_adapter_client())

    def test_inspection_service_returns_transport_neutral_result(self) -> None:
        selected = self.catalog().select("linears/linear")
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            selected,
            preset="baseline",
            overrides={},
            dataset="Mnist",
        )

        self.assertIsInstance(result, InspectionResult)

    def test_broken_package_failures_map_to_model_package_failure(self) -> None:
        client = Mock(spec=ProjectAdapterClient)
        client.command = ("broken-adapter",)
        failure = ProjectAdapterFailure(
            "Failed to import model package 'broken/missing': missing module"
        )
        client.configuration.side_effect = failure
        client._package_metadata.side_effect = failure
        selected = SelectedModelPackage(
            ModelPackageReference("broken", "missing", client)
        )

        for call in (selected.configuration, selected.metadata):
            with self.subTest(call=call):
                with self.assertRaises(ModelPackageFailure) as raised:
                    call()
                self.assertIn(
                    "Failed to import model package 'broken/missing'",
                    raised.exception.detail,
                )

    def test_graph_projection_preserves_the_semantic_nodes_and_edges(self) -> None:
        cases = (
            ("linears/linear", "baseline", "Mnist", "image-classification"),
            (
                "linears/linear_adaptive",
                "full-stack",
                "Cifar10",
                "image-classification",
            ),
            (
                "bert/linear",
                "baseline",
                "PennTreebankBertPretraining",
                "bert-pretraining",
            ),
            (
                "gpt/linear",
                "baseline",
                "WikiText2",
                "causal-language-modeling",
            ),
            (
                "transformer/linear",
                "baseline",
                "Multi30kDeEn",
                "text-translation",
            ),
        )
        for model_id, preset, dataset, experiment_task in cases:
            with self.subTest(model=model_id):
                result = InspectionService(InProcessInspectionExecutor()).inspect(
                    self.catalog().select(model_id),
                    preset=preset,
                    overrides={},
                    dataset=dataset,
                    experiment_task=experiment_task,
                )
                response = inspection_response(result)
                self.assertEqual(response.preset, result.preset)
                self.assertEqual(response.parameterCount, result.parameter_count)
                self.assertEqual(
                    response.parameterSizeBytes, result.parameter_size_bytes
                )
                self.assertEqual(
                    [(node.id, node.typeName, node.path) for node in response.nodes],
                    [(node.id, node.type_name, node.path) for node in result.nodes],
                )
                self.assertEqual(
                    [(edge.id, edge.source, edge.target) for edge in response.edges],
                    [(edge.id, edge.source, edge.target) for edge in result.edges],
                )

    def test_schema_and_search_preserve_field_order_and_preset_locks(self) -> None:
        cases = (
            ("linears/linear", "baseline", None),
            ("linears/linear", "gating", None),
            ("linears/linear_adaptive", "full-stack", None),
            (
                "linears/linear_adaptive",
                "baseline",
                ["full-stack", "dual-weight-gating"],
            ),
        )
        for model_id, preset, presets in cases:
            with self.subTest(model=model_id, preset=preset, presets=presets):
                selected = self.catalog().select(model_id)
                configuration = selected.configuration(preset)
                fields = config_schema_response(configuration).fields
                self.assertEqual(
                    [field.key for field in fields],
                    [field.key for field in configuration.fields],
                )
                self.assertTrue(all(field.sectionIdPath for field in fields))
                space = selected.search_space(preset, presets)
                response = search_space_response(space)
                self.assertEqual(response.preset, space.preset)
                for axis, projected in zip(space.axes, response.axes, strict=True):
                    self.assertEqual(projected.configKey, axis.key)
                    self.assertEqual(projected.searchKey, axis.search_key)
                    self.assertEqual(projected.values, list(axis.values))
                    self.assertEqual(projected.locked, axis.locked)
                    self.assertEqual(
                        projected.lockedByPresets, list(axis.locked_by_presets)
                    )

    def test_configuration_section_metadata_survives_heading_renames(self) -> None:
        schema = (
            self.catalog().select("linears/linear_adaptive").configuration("baseline")
        )
        original = config_schema_response(schema)
        renamed = config_schema_response(
            replace(
                schema,
                fields=tuple(
                    replace(
                        field,
                        section_path=tuple(
                            f"Renamed {title}" for title in field.section_path
                        ),
                    )
                    for field in schema.fields
                ),
            )
        )

        for before, after in zip(original.fields, renamed.fields, strict=True):
            self.assertEqual(len(before.sectionIdPath), len(before.sectionPath))
            self.assertEqual(after.sectionIdPath, before.sectionIdPath)
            self.assertEqual(
                after.sectionControlFieldKey, before.sectionControlFieldKey
            )
            self.assertNotEqual(after.sectionPath, before.sectionPath)
        fields = {field.key: field for field in renamed.fields}
        self.assertEqual(
            fields["STACK_GATE_FLAG"].sectionControlFieldKey, "stack_gate_flag"
        )
        self.assertEqual(
            fields["GATE_STACK_INDEPENDENT_FLAG"].sectionControlFieldKey,
            "gate_stack_independent_flag",
        )

    def test_model_package_metadata_is_frozen_and_semantic(self) -> None:
        selected = self.catalog().select("linears/linear")
        metadata = selected.metadata()

        self.assertTrue(metadata.presets)
        self.assertTrue(metadata.dataset_groups)
        self.assertTrue(metadata.monitors)
        self.assertEqual(
            metadata.default_experiment_task,
            "image-classification",
        )
        with self.assertRaises(FrozenInstanceError):
            metadata.default_experiment_task = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            metadata.runtime_defaults["HIDDEN_DIM"] = 64  # type: ignore[index]

    def test_model_package_runtime_defaults_are_recursively_immutable(self) -> None:
        payload = _metadata_payload()
        metadata = _selected_with_metadata(payload).metadata()
        nested = metadata.runtime_defaults["NESTED"]
        axes = nested["axes"]
        enabled = axes[1]

        with self.assertRaises(TypeError):
            nested["axes"] = ()  # type: ignore[index]
        with self.assertRaises(AttributeError):
            axes.append(2)
        with self.assertRaises(TypeError):
            enabled["enabled"] = False  # type: ignore[index]

        payload_defaults = payload["runtime_defaults"]
        assert isinstance(payload_defaults, dict)
        payload_nested = payload_defaults["NESTED"]
        assert isinstance(payload_nested, dict)
        payload_axes = payload_nested["axes"]
        assert isinstance(payload_axes, list)
        payload_enabled = payload_axes[1]
        assert isinstance(payload_enabled, dict)
        payload_enabled["enabled"] = False
        self.assertTrue(metadata.runtime_defaults["NESTED"]["axes"][1]["enabled"])

    def test_malformed_model_package_metadata_maps_to_domain_failure(self) -> None:
        cases: list[tuple[str, object]] = []

        payload = _metadata_payload()
        payload["presets"] = ["not-an-object"]
        cases.append(("preset entry", payload))

        payload = _metadata_payload()
        presets = payload["presets"]
        assert isinstance(presets, list)
        preset = presets[0]
        assert isinstance(preset, dict)
        preset["name"] = 123
        cases.append(("preset name", payload))

        payload = _metadata_payload()
        groups = payload["dataset_groups"]
        assert isinstance(groups, list)
        group = groups[0]
        assert isinstance(group, dict)
        datasets = group["datasets"]
        assert isinstance(datasets, list)
        dataset = datasets[0]
        assert isinstance(dataset, dict)
        dataset["input_dim"] = True
        cases.append(("dataset dimension", payload))

        payload = _metadata_payload()
        monitors = payload["monitors"]
        assert isinstance(monitors, list)
        monitor = monitors[0]
        assert isinstance(monitor, dict)
        monitor["defaultEnabled"] = "false"
        cases.append(("monitor default", payload))

        payload = _metadata_payload()
        del payload["default_experiment_task"]
        cases.append(("missing task", payload))

        payload = _metadata_payload()
        runtime_defaults = payload["runtime_defaults"]
        assert isinstance(runtime_defaults, dict)
        runtime_defaults["INVALID"] = object()
        cases.append(("runtime default", payload))

        for name, malformed in cases:
            with self.subTest(name=name):
                with self.assertRaises(ModelPackageFailure) as raised:
                    _selected_with_metadata(malformed).metadata()
                self.assertIn(
                    "invalid Model Package metadata",
                    raised.exception.detail,
                )

    def test_malformed_model_package_mapping_results_map_to_domain_failure(
        self,
    ) -> None:
        client = Mock(spec=ProjectAdapterClient)
        selected = SelectedModelPackage(
            ModelPackageReference("linears", "linear", client)
        )

        for name, call in (
            ("preset locks", lambda: selected.preset_locks("baseline")),
            (
                "serialized overrides",
                lambda: selected.serialize_overrides({"HIDDEN_DIM": 64}),
            ),
        ):
            for malformed in (None, [], [("HIDDEN_DIM", 64)], {1: 64}):
                with self.subTest(name=name, malformed=malformed):
                    client.call.return_value = malformed
                    with self.assertRaises(ModelPackageFailure) as raised:
                        call()
                    self.assertIn(
                        f"invalid {name}",
                        raised.exception.detail,
                    )

    def test_http_helpers_consume_the_model_packages_interface(self) -> None:
        catalog = self.catalog()
        configuration = http_config_schema(
            catalog,
            "linears",
            "linear",
            "baseline",
        )
        search = http_search_space(
            catalog,
            "linears",
            "linear",
            "baseline",
            None,
        )

        self.assertEqual(
            configuration,
            catalog.select("linears/linear").configuration("baseline"),
        )
        self.assertEqual(
            search,
            catalog.select("linears/linear").search_space("baseline", None),
        )


if __name__ == "__main__":
    unittest.main()
