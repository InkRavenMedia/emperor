from __future__ import annotations

import json
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from threading import Barrier
from typing import Any
from unittest.mock import patch

from emperor_workbench.config_snapshots import (
    ConfigSnapshotFailure,
    ConfigSnapshotRecord,
    ConfigSnapshotService,
)
from emperor_workbench.config_snapshots._filesystem_store import (
    FileSystemConfigSnapshotStore,
)
from emperor_workbench.config_snapshots._memory_store import (
    InMemoryConfigSnapshotStore,
)
from emperor_workbench.config_snapshots._store import ConfigSnapshotStore
from emperor_workbench.inspection import InProcessInspectionExecutor, InspectionService
from emperor_workbench.model_packages import ModelPackageCatalog, ModelPackageFailure
from tests.support import API_ROOT
from tests.support.model_packages import project_adapter_client


def _service(store: ConfigSnapshotStore) -> ConfigSnapshotService:
    return ConfigSnapshotService(
        store,
        model_packages=ModelPackageCatalog(project_adapter_client()),
    )


class _SynchronizedListStore:
    """Force current shallow list/check/save mutations into the same race."""

    def __init__(self, store: ConfigSnapshotStore) -> None:
        self._store = store
        self._barrier: Barrier | None = None

    def arm(self) -> None:
        self._barrier = Barrier(2)

    def list(self, model: str):  # type: ignore[no-untyped-def]
        snapshots = self._store.list(model)
        barrier = self._barrier
        if barrier is not None:
            barrier.wait(timeout=10)
        return snapshots

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def _capture_mutation(mutation):  # type: ignore[no-untyped-def]
    try:
        return mutation()
    except ConfigSnapshotFailure as exc:
        return exc


class ConfigSnapshotServiceAdaptiveValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = InMemoryConfigSnapshotStore()
        self.service = _service(self.store)

    def test_public_interface_returns_frozen_semantic_records(self) -> None:
        import emperor_workbench.config_snapshots as config_snapshots

        self.assertEqual(
            config_snapshots.__all__,
            [
                "ConfigSnapshotDeletion",
                "ConfigSnapshotFailure",
                "ConfigSnapshotRecord",
                "ConfigSnapshotService",
            ],
        )
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="semantic record",
            overrides={"HIDDEN_DIM": "128"},
        )

        self.assertIsInstance(snapshot, ConfigSnapshotRecord)
        self.assertEqual(
            self.service.list_snapshots("linears/linear"),
            (snapshot,),
        )
        with self.assertRaises(FrozenInstanceError):
            snapshot.name = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            snapshot.overrides["HIDDEN_DIM"] = "64"  # type: ignore[index]

    def test_compression_snapshot_keeps_independent_stack_and_layer_choices(
        self,
    ) -> None:
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Compressed hidden layers",
            overrides={
                "STACK_COMPRESSION_OPTION": "TOKEN_MIXER",
                "STACK_COMPRESSION_SLOTS": "16",
                "LAYER_COMPRESSION_OPTION": "SOFT_SLOT",
                "LAYER_COMPRESSION_SLOTS": "8",
            },
        )
        (saved,) = self.service.list_snapshots("linears/linear")
        self.assertEqual(saved, snapshot)
        self.assertEqual(saved.overrides["STACK_COMPRESSION_OPTION"], "TOKEN_MIXER")
        self.assertEqual(saved.overrides["LAYER_COMPRESSION_OPTION"], "SOFT_SLOT")

    def test_typed_compression_and_decoder_snapshot_reopens_for_inspection(
        self,
    ) -> None:
        template = {
            "type": "CompressionConfig",
            "max_slots": 5,
            "option": "CompressionOptions.SOFT_CLUSTER",
            "method_config": {"type": "SoftClusterConfig", "temperature": 0.8},
            "decoder_config": {
                "type": "TokenFuserDecoderConfig",
                "mix_slots_flag": True,
            },
        }
        snapshot = self.service.create_snapshot(
            model="vit/linear",
            preset="baseline",
            name="Cluster then fuse",
            overrides={"STACK_COMPRESSION_CONFIG": json.dumps(template)},
        )
        (reopened,) = self.service.list_snapshots(snapshot.model)
        settings = self.service.canonical_overrides(reopened)
        self.assertEqual(json.loads(settings["STACK_COMPRESSION_CONFIG"]), template)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=settings, dataset="Mnist"
        )
        nodes = {node.path: node for node in result.nodes}
        details = nodes["transformer.compressor"].details
        self.assertEqual(details["compression_method"], "SOFT_CLUSTER")
        self.assertEqual(details["decoder_option"], "TOKEN_FUSER")
        self.assertIn("transformer.compressor.decoder.scorer", nodes)

    def test_concrete_compression_snapshot_reopens_with_native_recovery(self) -> None:
        template = {
            "type": "LocalPoolCompressionConfig",
            "max_slots": 10,
            "group_size": 5,
            "interpolation_flag": True,
        }
        snapshot = self.service.create_snapshot(
            model="vit/linear",
            preset="baseline",
            name="Pool five positions per slot",
            overrides={"STACK_COMPRESSION_CONFIG": json.dumps(template)},
        )
        (reopened,) = self.service.list_snapshots(snapshot.model)
        settings = self.service.canonical_overrides(reopened)
        self.assertEqual(json.loads(settings["STACK_COMPRESSION_CONFIG"]), template)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=settings, dataset="Mnist"
        )
        node = next(n for n in result.nodes if n.path == "transformer.compressor")
        self.assertEqual(node.details["compression_method"], "LOCAL_POOL")
        self.assertEqual(node.details["decoder_option"], "NATIVE")

    def test_append_snapshot_reopens_with_its_custom_generator_and_gate(self) -> None:
        template = {
            "type": "CompressionConfig",
            "max_slots": 2,
            "generator_model_config": {"type": "LinearLayerConfig", "bias_flag": False},
        }
        snapshot = self.service.create_snapshot(
            model="vit/linear",
            preset="baseline",
            name="Generate the remaining image positions",
            overrides={
                "STACK_COMPRESSION_CONFIG": json.dumps(template),
                "STACK_COMPRESSION_RESTORATION_OPTION": "PRESERVE_AND_APPEND",
                "STACK_COMPRESSION_GENERATOR_GATE_FLAG": "true",
            },
        )
        (reopened,) = self.service.list_snapshots(snapshot.model)
        settings = self.service.canonical_overrides(reopened)
        self.assertEqual(json.loads(settings["STACK_COMPRESSION_CONFIG"]), template)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=settings, dataset="Mnist"
        )
        nodes = {node.path: node for node in result.nodes}
        details = nodes["transformer.compressor"].details
        self.assertEqual(details["compression_method"], "SOFT_SLOT")
        self.assertEqual(details["restoration_option"], "PRESERVE_AND_APPEND")
        self.assertTrue(details["generator_gate"])
        generator = nodes["transformer.compressor.generator_model"]
        # The MNIST preset has 49 patches and one class position.
        self.assertEqual(generator.details["weight_shape"], "2 x 48")
        self.assertNotIn("bias_shape", generator.details)

    def test_create_rejects_adaptive_flag_without_matching_option(self) -> None:
        with self.assertRaisesRegex(
            ConfigSnapshotFailure,
            re.escape(
                "Invalid config snapshot overrides: models.linears.linear_adaptive: "
                "runtime key 'weight_option' must be set when "
                "'weight_option_flag' is True"
            ),
        ):
            self.service.create_snapshot(
                model="linears/linear_adaptive",
                preset="baseline",
                name="flag only",
                overrides={"WEIGHT_OPTION_FLAG": "true"},
            )

    def test_snapshot_rejects_duplicate_feedback_settings(self) -> None:
        with self.assertRaisesRegex(ConfigSnapshotFailure, "FEEDBACK_OPTION"):
            self.service.create_snapshot(
                model="linears/linear",
                preset="baseline",
                name="Conflicting feedback",
                overrides={
                    "cluster_flag": "true",
                    "FEEDBACK_OPTION": "ALL",
                    "feedback_option": "MEMORY",
                },
            )

    def test_snapshot_rejects_unavailable_feedback_fields(self) -> None:
        for model, key in (
            ("linears/linear", "local_learning_unavailable_flag"),
            ("gpt/linear", "FEEDBACK_OPTION"),
            ("gpt/linear", "UPDATE_OPTION"),
        ):
            with self.subTest(model=model, key=key):
                with self.assertRaisesRegex(ConfigSnapshotFailure, key):
                    self.service.create_snapshot(
                        model=model,
                        preset="baseline",
                        name="Unsupported feedback",
                        overrides={"batch_size": "8", key: "true"},
                    )

    def test_adaptive_terminal_snapshot_preserves_nested_choices(self) -> None:
        generator = {
            "type": "LayerStackConfig",
            "num_layers": 1,
            "hidden_dim": 8,
            "apply_output_postprocessing_flag": False,
            "last_layer_bias_option": "LastLayerBiasOptions.DEFAULT",
            "layer_config": {
                "type": "LayerConfig",
                "activation": "ActivationOptions.DISABLED",
                "dropout_probability": 0.0,
                "layer_norm_position": "LayerNormPositionOptions.DISABLED",
                "layer_model_config": {"type": "LinearLayerConfig", "bias_flag": True},
            },
        }
        projection = {
            "type": "AdaptiveLinearLayerConfig",
            "bias_flag": True,
            "adaptive_augmentation_config": {
                "type": "AdaptiveParameterAugmentationConfig",
                "model_config": generator,
                "bias_config": {"type": "GeneratorDynamicBiasConfig"},
                "weight_config": {
                    "type": "OuterProductDynamicWeightConfig",
                    "generator_depth": 2,
                    "share_generator_flag": False,
                    "normalization_config": {
                        "type": "WeightNormalizationConfig",
                        "normalization_option": "WeightNormalizationOptions.SOFTSIGN",
                        "normalization_position_option": (
                            "WeightNormalizationPositionOptions.AFTER_OUTER_PRODUCT"
                        ),
                        "normalization_learnable_scale_flag": False,
                    },
                },
            },
        }
        terminal = {
            **generator,
            "layer_config": {
                **generator["layer_config"],
                "layer_model_config": projection,
            },
        }
        entry = {
            "type": "AdaptiveLinearLayerConfig",
            "bias_flag": True,
            "adaptive_augmentation_config": {
                "type": "AdaptiveParameterAugmentationConfig",
                "bias_config": {
                    "type": "AdditiveDynamicBiasConfig",
                    "gate_activation": "ActivationOptions.DISABLED",
                    "model_config": generator,
                },
            },
        }
        entry_router = "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG"
        router = "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG"
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Adaptive Terminal",
            overrides={
                "HIDDEN_DIM": "8",
                "CLUSTER_FLAG": "true",
                "CLUSTER_ENTRY_TOP_K": "1",
                "CLUSTER_TERMINAL_TOP_K": "3",
                "CLUSTER_TERMINAL_BALANCING_OPTION": "SIGN",
                router: json.dumps(terminal),
                entry_router: json.dumps(entry),
            },
        )
        (reopened,) = self.service.list_snapshots(snapshot.model)
        settings = self.service.canonical_overrides(reopened)
        self.assertEqual(json.loads(settings[router]), terminal)
        self.assertEqual(json.loads(settings[entry_router]), entry)
        self.assertEqual(settings["CLUSTER_TERMINAL_BALANCING_OPTION"], "SIGN")
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=settings, dataset="Mnist"
        )
        kinds = {node.type_name for node in result.nodes}
        self.assertIn("OuterProductDynamicWeight", kinds)
        self.assertIn("GeneratorDynamicBias", kinds)
        self.assertIn("AdditiveDynamicBias", kinds)
        self.assertIn("SignBalance", kinds)
        branch = dict(settings)
        del branch["CLUSTER_TERMINAL_BALANCING_OPTION"]
        branch["CLUSTER_TERMINAL_ROUTER_OPTION"] = "BRANCH"
        branch[router] = json.dumps(projection)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=branch, dataset="Mnist"
        )
        kinds = {node.type_name for node in result.nodes}
        self.assertIn("BranchRouter", kinds)
        self.assertIn("OuterProductDynamicWeight", kinds)
        self.assertIn("GeneratorDynamicBias", kinds)
        self.assertNotIn("SignBalance", kinds)
        with self.assertRaises(ConfigSnapshotFailure):
            self.service.update_snapshot(
                snapshot.id,
                overrides={**branch, "CLUSTER_TERMINAL_ROUTER_OPTION": "CENTROID"},
            )
        self.assertEqual(self.store.get(snapshot.id), snapshot)
        invalid = json.dumps(terminal).replace("SOFTSIGN", "UNKNOWN")
        with self.assertRaises(ConfigSnapshotFailure):
            self.service.update_snapshot(
                snapshot.id, overrides={**settings, router: invalid}
            )
        self.assertEqual(self.store.get(snapshot.id), snapshot)

    def test_stopping_snapshot_rejects_stale_and_duplicate_keys(self) -> None:
        settings = {"CLUSTER_FLAG": "true", "CLUSTER_STOPPING_OPTION": "RAVEN"}
        for index, overrides in enumerate(
            (
                {**settings, "CLUSTER_STOPPING_BAD_KEY": "1"},
                {**settings, "cluster_stopping_option": "CATE"},
                {
                    "CLUSTER_FLAG": "true",
                    "CLUSTER_HALTING_FLAG": "true",
                    "CLUSTER_HALTING_OPTION": "AdaptiveComputationTimeConfig",
                    "CLUSTER_HALTING_PONDER_COST_WEIGHT": "1",
                },
            )
        ):
            with self.subTest(settings=overrides):
                with self.assertRaises(ConfigSnapshotFailure):
                    self.service.create_snapshot(
                        model="linears/linear",
                        preset="baseline",
                        name=f"Invalid settings {index}",
                        overrides=overrides,
                    )

    def test_reconstruction_stopping_snapshot_uses_masked_task(self) -> None:
        overrides = {
            "CLUSTER_FLAG": "true",
            "CLUSTER_STOPPING_OPTION": "CONTINUOUS_STABILITY",
            "CLUSTER_STOPPING_DISTANCE_THRESHOLD": "0.05",
        }
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Patch stability",
            overrides=overrides,
        )
        self.assertEqual(self.service.canonical_overrides(snapshot), overrides)

    def test_stopping_snapshot_preserves_zero(self) -> None:
        overrides = {
            "CLUSTER_FLAG": "true",
            "CLUSTER_STOPPING_OPTION": "CONFIDENCE_STABILITY",
            "CLUSTER_STOPPING_ENTROPY_THRESHOLD": "0",
        }
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Confidence and stability",
            overrides=overrides,
        )
        (reopened,) = self.service.list_snapshots(snapshot.model)
        settings = self.service.canonical_overrides(reopened)
        self.assertEqual(float(settings["CLUSTER_STOPPING_ENTROPY_THRESHOLD"]), 0.0)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        result = InspectionService(InProcessInspectionExecutor()).inspect(
            package, preset="baseline", overrides=settings, dataset="Mnist"
        )
        cluster = next(n for n in result.nodes if n.type_name == "NeuronCluster")
        self.assertEqual(cluster.details["stopping"], "ConfidenceStability")
        with self.assertRaises(ConfigSnapshotFailure):
            self.service.update_snapshot(
                snapshot.id, overrides={**settings, "CLUSTER_HALTING_FLAG": "true"}
            )
        self.assertEqual(self.store.get(snapshot.id), snapshot)

    def test_terminal_snapshot_rejects_a_stale_gain(self) -> None:
        route = {
            "CLUSTER_FLAG": "true",
            "CLUSTER_TERMINAL_TOP_K": "3",
            "CLUSTER_ENTRY_TOP_K": "1",
            "CLUSTER_TERMINAL_BALANCING_GAIN": "0.002",
        }
        settings = {**route, "CLUSTER_TERMINAL_BALANCING_OPTION": "SIGN"}
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Terminal balancing",
            overrides=settings,
        )
        self.assertEqual(snapshot.overrides, settings)
        with self.assertRaises(ConfigSnapshotFailure):
            self.service.update_snapshot(snapshot.id, overrides=route)
        self.assertEqual(self.store.get(snapshot.id), snapshot)

    def test_visit_update_snapshot_round_trip_and_stale_settings(self) -> None:
        overrides = {
            "CLUSTER_FLAG": "true",
            "FEEDBACK_OPTION": "SYNTHETIC",
            "UPDATE_OPTION": "PER_VISIT",
            "LOCAL_LEARNING_OPTIMIZER_OPTION": "ADAMW",
            "LOCAL_LEARNING_WEIGHT_DECAY": "0",
        }
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="Visit settings",
            overrides=overrides,
        )
        self.assertEqual(snapshot.overrides, overrides)
        for stale in (
            {"UPDATE_OPTION": "BATCH"},
            {"FEEDBACK_OPTION": "DISABLED"},
            {"update_option": "PER_VISIT"},
        ):
            with self.subTest(stale=stale), self.assertRaises(ConfigSnapshotFailure):
                self.service.update_snapshot(
                    snapshot.id, overrides={**overrides, **stale}
                )
        self.assertEqual(self.store.get(snapshot.id), snapshot)

    def test_update_rejects_adaptive_flag_without_matching_option(self) -> None:
        snapshot = self.service.create_snapshot(
            model="linears/linear_adaptive",
            preset="baseline",
            name="wider stack",
            overrides={"HIDDEN_DIM": "384"},
        )

        with self.assertRaisesRegex(
            ConfigSnapshotFailure,
            re.escape(
                "Invalid config snapshot overrides: models.linears.linear_adaptive: "
                "runtime key 'weight_option' must be set when "
                "'weight_option_flag' is True"
            ),
        ):
            self.service.update_snapshot(
                snapshot.id,
                overrides={"WEIGHT_OPTION_FLAG": "true"},
            )

        stored = self.store.get(snapshot.id)
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored.overrides, {"HIDDEN_DIM": "384"})

    def test_create_accepts_adaptive_flag_with_matching_option(self) -> None:
        snapshot = self.service.create_snapshot(
            model="linears/linear_adaptive",
            preset="baseline",
            name="single weight",
            overrides={
                "WEIGHT_OPTION_FLAG": "true",
                "WEIGHT_OPTION": "OuterProductDynamicWeightConfig",
                "WEIGHT_SHARE_GENERATOR_FLAG": "true",
            },
        )

        self.assertEqual(
            dict(snapshot.overrides),
            {
                "WEIGHT_OPTION_FLAG": "true",
                "WEIGHT_OPTION": "OuterProductDynamicWeightConfig",
                "WEIGHT_SHARE_GENERATOR_FLAG": "true",
            },
        )
        self.assertEqual(
            self.service.semantic_revision(snapshot),
            "02b4985c99d58484894d2029be3ff571918cb66545fedc8288176d6028fdec85",
        )

    def test_snapshot_preserves_gate_intent_and_rejects_owned_edits(self) -> None:
        def save(overrides: dict[str, str], name: str) -> ConfigSnapshotRecord:
            return self.service.create_snapshot(
                model="linears/linear",
                preset="baseline",
                name=name,
                overrides=overrides,
            )

        gate = {
            "STACK_GATE_FLAG": "true",
            "GATE_COMPOSITION_OPTION": "SwiGLUGateConfig",
        }
        self.assertEqual(self.service.canonical_overrides(save(gate, "swiglu")), gate)
        for key, value in (
            ("GATE_ACTIVATION", ""),
            ("GATE_ACTIVATION", "SIGMOID"),
            ("GATE_OPTION", "MULTIPLIER"),
            ("STACK_ACTIVATION", "DISABLED"),
        ):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ConfigSnapshotFailure):
                    save({**gate, key: value}, "invalid")
        controller = {
            **gate,
            "GATE_STACK_INDEPENDENT_FLAG": "true",
            "GATE_STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG": "true",
            "GATE_STACK_ACTIVATION": "TANH",
        }
        self.assertEqual(
            self.service.canonical_overrides(save(controller, "custom controller")),
            controller,
        )
        explicit = {"GATE_ACTIVATION": "SIGMOID", "GATE_COMPOSITION_OPTION": ""}
        self.assertEqual(
            self.service.canonical_overrides(save(explicit, "legacy")), explicit
        )

    def test_snapshot_preserves_explicit_scoped_normalization_null(self) -> None:
        overrides = {
            "WEIGHT_OPTION_FLAG": "true",
            "WEIGHT_OPTION": "OuterProductDynamicWeightConfig",
            "WEIGHT_NORMALIZATION_OPTION": "SOFTSIGN",
            "OUTPUT_LAYER_WEIGHT_OPTION": "OuterProductDynamicWeightConfig",
            "OUTPUT_LAYER_WEIGHT_NORMALIZATION_OPTION": "",
        }
        snapshot = self.service.create_snapshot(
            model="linears/linear_adaptive",
            preset="baseline",
            name="unnormalized output",
            overrides=overrides,
        )
        self.assertEqual(self.service.canonical_overrides(snapshot), overrides)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        parsed = package.parse_overrides(snapshot.overrides).values
        self.assertIn("output_layer_weight_normalization_option", parsed)
        self.assertIsNone(parsed["output_layer_weight_normalization_option"])

    def test_disabled_weight_normalization_method_is_rejected(self) -> None:
        overrides = {"WEIGHT_NORMALIZATION_OPTION": "DISABLED"}
        with self.assertRaisesRegex(
            ConfigSnapshotFailure, "WEIGHT_NORMALIZATION_OPTION"
        ):
            self.service.create_snapshot(
                model="linears/linear_adaptive",
                preset="baseline",
                name="invalid normalization",
                overrides=overrides,
            )
        snapshot = ConfigSnapshotRecord(
            id="old-normalization",
            model="linears/linear_adaptive",
            preset="baseline",
            name="invalid saved normalization",
            overrides=overrides,
        )
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        with self.assertRaisesRegex(ModelPackageFailure, "WEIGHT_NORMALIZATION_OPTION"):
            package.parse_overrides(self.service.canonical_overrides(snapshot))

    def test_existing_weight_snapshot_choices_keep_their_sharing_mode(self) -> None:
        cases = (
            ({"weight-option": "SingleModelDynamicWeightConfig"}, "true"),
            ({"weight-option": "DualModelDynamicWeightConfig"}, "false"),
            (
                {
                    "weight-option": "SingleModelDynamicWeightConfig",
                    "weight-share-generator-flag": "false",
                },
                "false",
            ),
        )
        for overrides, sharing in cases:
            with self.subTest(overrides=overrides):
                snapshot = ConfigSnapshotRecord(
                    id="old",
                    model="linears/linear_adaptive",
                    preset="baseline",
                    name="old weight snapshot",
                    overrides={"weight-option-flag": "true", **overrides},
                )
                self.assertEqual(
                    self.service.canonical_overrides(snapshot),
                    {
                        "WEIGHT_OPTION_FLAG": "true",
                        "WEIGHT_OPTION": "OuterProductDynamicWeightConfig",
                        "WEIGHT_SHARE_GENERATOR_FLAG": sharing,
                    },
                )

    def test_existing_weight_factor_sources_project_to_one_override(self) -> None:
        cases = (
            (
                {
                    "weight-input-factor-source": "SHARED_PARAMETER",
                    "weight-output-factor-source": "SHARED_PARAMETER",
                },
                {"WEIGHT_FACTOR_SOURCE": "SHARED_PARAMETER"},
            ),
            (
                {"weight-input-factor-source": "GENERATED"},
                {"WEIGHT_FACTOR_SOURCE": "GENERATED"},
            ),
            (
                {
                    "output-layer-weight-input-factor-source": "GENERATED",
                    "output-layer-weight-output-factor-source": "GENERATED",
                },
                {"OUTPUT_LAYER_WEIGHT_FACTOR_SOURCE": "GENERATED"},
            ),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                snapshot = ConfigSnapshotRecord(
                    id="old-factors",
                    model="linears/linear_adaptive",
                    preset="baseline",
                    name="old factor snapshot",
                    overrides=overrides,
                )
                self.assertEqual(self.service.canonical_overrides(snapshot), expected)

    def test_mixed_legacy_factor_sources_remain_unusable(self) -> None:
        overrides = {
            "WEIGHT_OPTION_FLAG": "true",
            "WEIGHT_OPTION": "DiagonallyModulatedLowRankDynamicWeightConfig",
            "WEIGHT_INPUT_FACTOR_SOURCE": "GENERATED",
            "WEIGHT_OUTPUT_FACTOR_SOURCE": "SHARED_PARAMETER",
        }
        detail = "Remove the per-factor overrides and set WEIGHT_FACTOR_SOURCE"
        with self.assertRaisesRegex(ConfigSnapshotFailure, detail):
            self.service.create_snapshot(
                model="linears/linear_adaptive",
                preset="baseline",
                name="mixed legacy factors",
                overrides=overrides,
            )
        snapshot = ConfigSnapshotRecord(
            id="old-mixed-factors",
            model="linears/linear_adaptive",
            preset="baseline",
            name="mixed legacy factors",
            overrides=overrides,
        )
        projected = self.service.canonical_overrides(snapshot)
        self.assertEqual(projected, overrides)
        package = ModelPackageCatalog(project_adapter_client()).select(snapshot.model)
        with self.assertRaisesRegex(ModelPackageFailure, detail):
            package.parse_overrides(projected)
        with self.assertRaisesRegex(ModelPackageFailure, detail):
            package.parse_overrides({**projected, "WEIGHT_FACTOR_SOURCE": "GENERATED"})
        with self.assertRaisesRegex(
            ModelPackageFailure,
            "set OUTPUT_LAYER_WEIGHT_FACTOR_SOURCE",
        ):
            package.parse_overrides(
                {"OUTPUT_LAYER_WEIGHT_INPUT_FACTOR_SOURCE": "GENERATED"}
            )

    def test_real_schema_create_and_update_freeze_canonical_serialization(
        self,
    ) -> None:
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="canonical values",
            overrides={
                "hidden-dim": "128.0",
                "stack-bias-flag": "FALSE",
                "stack_dropout_probability": "0.250",
            },
        )

        self.assertEqual(
            dict(snapshot.overrides),
            {
                "HIDDEN_DIM": "128",
                "STACK_DROPOUT_PROBABILITY": "0.25",
                "STACK_BIAS_FLAG": "false",
            },
        )
        self.assertEqual(
            self.service.semantic_revision(snapshot),
            "1242bb1b4cc19b429c0393ff4fb0301d1e9052e3478a3251a4d0a3b7dde09cf7",
        )

        updated = self.service.update_snapshot(
            snapshot.id,
            overrides={
                "hidden_dim": "64.0",
                "memory_stack_hidden_dim": "48",
            },
        )
        self.assertEqual(
            dict(updated.overrides),
            {"HIDDEN_DIM": "64", "MEMORY_STACK_HIDDEN_DIM": "48"},
        )

    def test_real_schema_snapshot_preserves_residual_stack_overrides(self) -> None:
        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="residual coefficient stack",
            overrides={
                "stack_residual_connection_option": "WeightedResidualConfig",
                "stack_residual_model_flag": "true",
                "residual_stack_independent_flag": "true",
                "residual_stack_hidden_dim": "48",
                "residual_stack_num_layers": "3",
            },
        )

        self.assertEqual(
            dict(snapshot.overrides),
            {
                "RESIDUAL_STACK_HIDDEN_DIM": "48",
                "RESIDUAL_STACK_INDEPENDENT_FLAG": "true",
                "RESIDUAL_STACK_NUM_LAYERS": "3",
                "STACK_RESIDUAL_CONNECTION_OPTION": "WeightedResidualConfig",
                "STACK_RESIDUAL_MODEL_FLAG": "true",
            },
        )

    def test_snapshot_persists_canonical_adapter_serialization(self) -> None:
        with patch(
            "emperor_workbench.model_packages.SelectedModelPackage.serialize_overrides",
            return_value={"STACK_RESIDUAL_CONNECTION_OPTION": "WeightedResidualConfig"},
        ) as serialize_overrides:
            snapshot = self.service.create_snapshot(
                model="linears/linear",
                preset="baseline",
                name="canonical residual spelling",
                overrides={
                    "stack_residual_connection_option": "AdditiveResidualConfig",
                },
            )

        serialize_overrides.assert_called_once_with(
            {"STACK_RESIDUAL_CONNECTION_OPTION": "AdditiveResidualConfig"}
        )
        self.assertEqual(
            dict(snapshot.overrides),
            {
                "STACK_RESIDUAL_CONNECTION_OPTION": "WeightedResidualConfig",
            },
        )

    def test_real_schema_rejects_preset_locked_create_without_persisting(self) -> None:
        with self.assertRaisesRegex(
            ConfigSnapshotFailure,
            "preset-locked fields",
        ):
            self.service.create_snapshot(
                model="linears/linear",
                preset="gating",
                name="disable locked gate",
                overrides={"stack_gate_flag": "false"},
            )

        self.assertEqual(self.store.list("linears/linear"), [])

    def test_failed_real_construction_does_not_persist_create(self) -> None:
        with self.assertRaisesRegex(
            ConfigSnapshotFailure,
            "runtime key 'weight_option' must be set",
        ):
            self.service.create_snapshot(
                model="linears/linear_adaptive",
                preset="baseline",
                name="invalid adaptive config",
                overrides={"weight_option_flag": "true"},
            )

        self.assertEqual(self.store.list("linears/linear_adaptive"), [])

    def test_mutations_do_not_depend_on_http_schema_serialization(self) -> None:
        capability_root = API_ROOT / "src" / "emperor_workbench" / "config_snapshots"
        transport_imports = [
            source.name
            for source in capability_root.glob("*.py")
            if "emperor_workbench.api" in source.read_text(encoding="utf-8")
        ]
        self.assertEqual(transport_imports, [])

        snapshot = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="semantic schema",
            overrides={"learning_rate": "0.01"},
        )
        updated = self.service.update_snapshot(
            snapshot.id,
            overrides={"learning_rate": "0.02"},
        )

        self.assertEqual(dict(updated.overrides), {"LEARNING_RATE": "0.02"})

    def test_explicit_resource_id_reconciles_an_idempotent_create(self) -> None:
        first = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="first",
            overrides={"learning_rate": "0.01"},
            snapshot_id="stable-resource-id",
        )
        replay = self.service.create_snapshot(
            model="linears/linear",
            preset="baseline",
            name="ignored replay payload",
            overrides={"learning_rate": "0.02"},
            snapshot_id="stable-resource-id",
        )

        self.assertIs(replay, first)
        self.assertEqual(self.service.list_all_snapshots(), (first,))


class ConfigSnapshotServiceAtomicMutationTests(unittest.TestCase):
    def _stores(
        self,
        filesystem_root: Path,
    ) -> list[tuple[str, ConfigSnapshotStore]]:
        return [
            ("memory", InMemoryConfigSnapshotStore()),
            ("filesystem", FileSystemConfigSnapshotStore(filesystem_root)),
        ]

    def test_failed_combined_update_preserves_the_complete_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for adapter, store in self._stores(Path(tmp)):
                with self.subTest(adapter=adapter):
                    service = _service(store)
                    snapshot = service.create_snapshot(
                        model="linears/linear",
                        preset="baseline",
                        name="original",
                        overrides={"learning_rate": "0.01"},
                    )

                    with self.assertRaisesRegex(
                        ConfigSnapshotFailure,
                        "non-default",
                    ):
                        service.update_snapshot(
                            snapshot.id,
                            name="must not leak",
                            overrides={"learning_rate": "0.001"},
                        )

                    stored = store.get(snapshot.id)
                    self.assertIsNotNone(stored)
                    assert stored is not None
                    self.assertEqual(stored.name, "original")
                    self.assertEqual(stored.overrides, {"LEARNING_RATE": "0.01"})

    def test_concurrent_creates_preserve_name_and_runtime_defaults_uniqueness(
        self,
    ) -> None:
        cases = (
            (
                "runtime-defaults",
                (
                    ("first", {"learning_rate": "0.01"}),
                    ("second", {"learning_rate": "0.01"}),
                ),
            ),
            (
                "name",
                (
                    ("Same Name", {"learning_rate": "0.01"}),
                    (" same name ", {"learning_rate": "0.02"}),
                ),
            ),
        )
        for case, candidates in cases:
            with tempfile.TemporaryDirectory() as tmp:
                for adapter, raw_store in self._stores(Path(tmp)):
                    with self.subTest(case=case, adapter=adapter):
                        store = _SynchronizedListStore(raw_store)
                        store.arm()
                        service = _service(store)  # type: ignore[arg-type]

                        def create(
                            candidate: tuple[str, dict[str, str]],
                            service: ConfigSnapshotService = service,
                        ):
                            name, overrides = candidate
                            return _capture_mutation(
                                lambda: service.create_snapshot(
                                    model="linears/linear",
                                    preset="baseline",
                                    name=name,
                                    overrides=overrides,
                                )
                            )

                        with ThreadPoolExecutor(max_workers=2) as executor:
                            outcomes = list(executor.map(create, candidates))

                        self.assertEqual(
                            sum(
                                isinstance(outcome, ConfigSnapshotRecord)
                                for outcome in outcomes
                            ),
                            1,
                        )
                        self.assertEqual(
                            sum(
                                isinstance(outcome, ConfigSnapshotFailure)
                                for outcome in outcomes
                            ),
                            1,
                        )
                        self.assertEqual(len(raw_store.list_all()), 1)

    def test_concurrent_updates_preserve_runtime_defaults_uniqueness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for adapter, raw_store in self._stores(Path(tmp)):
                with self.subTest(adapter=adapter):
                    store = _SynchronizedListStore(raw_store)
                    service = _service(store)  # type: ignore[arg-type]
                    first = service.create_snapshot(
                        model="linears/linear",
                        preset="baseline",
                        name="first",
                        overrides={"learning_rate": "0.01"},
                    )
                    second = service.create_snapshot(
                        model="linears/linear",
                        preset="baseline",
                        name="second",
                        overrides={"learning_rate": "0.02"},
                    )
                    store.arm()

                    def update(
                        snapshot_id: str,
                        service: ConfigSnapshotService = service,
                    ):
                        return _capture_mutation(
                            lambda: service.update_snapshot(
                                snapshot_id,
                                overrides={"hidden_dim": "256"},
                            )
                        )

                    with ThreadPoolExecutor(max_workers=2) as executor:
                        outcomes = list(executor.map(update, (first.id, second.id)))

                    self.assertEqual(
                        sum(
                            isinstance(outcome, ConfigSnapshotRecord)
                            for outcome in outcomes
                        ),
                        1,
                    )
                    self.assertEqual(
                        sum(
                            isinstance(outcome, ConfigSnapshotFailure)
                            for outcome in outcomes
                        ),
                        1,
                    )


if __name__ == "__main__":
    unittest.main()
