from __future__ import annotations

import os
import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import asdict, astuple, fields, replace
from enum import Enum
from inspect import getfile, signature
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import model_runtime.inspection.overrides as override_module
from emperor.layers import (
    AdditiveResidualConfig,
    HierarchicalReasoningModelRecurrentConfig,
    LayerNormPositionOptions,
    RecurrentLayerConfig,
    ResidualConfig,
    TinyRecursiveModelRecurrentConfig,
    WeightedResidualConfig,
)
from model_runtime.inspection import (
    ConfigurationSchema,
    InspectionError,
    InspectionRequest,
    ParsedOverrides,
    SearchSpace,
    canonicalize_overrides,
    config_field_description,
    configuration_schema,
    parse_overrides,
    reject_locked_overrides,
    search_space_schema,
    serialize_overrides,
    supported_config_keys,
    validate_configuration,
)
from model_runtime.inspection.materialization import (
    materialize_configuration,
    materialize_inspection,
)
from model_runtime.inspection.preflight import preflight_inspection_configuration
from model_runtime.inspection.runtime_defaults import runtime_defaults_spec
from model_runtime.inspection.schema import _configuration_field_applicability
from model_runtime.packages import (
    ModelIdentity,
    ModelMetadata,
    ModelPackage,
    RuntimeDefaultsError,
    configuration_field_metadata,
)
from models.bert.linear import config as bert_linear_config
from models.catalog import model_package
from models.transformer.linear import config as transformer_linear_config
from support.metadata_fixture import config as metadata_fixture_config


class _BrokenPackageAdapter:
    @staticmethod
    def _missing(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'models.__inspection_missing__'")

    load_metadata = _missing
    load_runtime_options_type = _missing
    bind_runtime_defaults = _missing
    load_preset_type = _missing
    load_presets = _missing
    build_configuration = _missing
    build_model = _missing
    build_experiment = _missing


class _SchemaReplacingMetadata:
    def __init__(self, source_spec: Any, config_module: ModuleType) -> None:
        self._source_spec = source_spec
        self._config_module = config_module

    def compile_runtime_defaults_spec(
        self,
        package: ModelPackage,
        _inspection_limits: object,
    ) -> Any:
        return replace(
            self._source_spec,
            package=package,
            _config_module=self._config_module,
        )


class _SchemaReplacingAdapter:
    def __init__(self, delegate: Any, metadata: _SchemaReplacingMetadata) -> None:
        self._delegate = delegate
        self._metadata = metadata

    def load_metadata(self) -> Any:
        return self._metadata

    def build_configuration(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("construction must not run before typed admission")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def _broken_package() -> ModelPackage:
    return ModelPackage(
        ModelIdentity("broken", "missing"),
        _BrokenPackageAdapter(),
    )


def _fresh_package(catalog_key: str) -> ModelPackage:
    catalog_package = model_package(catalog_key)
    assert catalog_package is not None
    return ModelPackage(
        catalog_package.identity,
        catalog_package._adapter,
        catalog_package.inspection_construction_limits,
    )


class InspectionSchemaInterfaceTests(unittest.TestCase):
    def test_parsed_overrides_documents_transient_non_authoritative_provenance(
        self,
    ) -> None:
        contract = Path(getfile(ParsedOverrides)).with_name("PARSED_OVERRIDES.md")
        if contract.exists():
            documentation = contract.read_text(encoding="utf-8")
            self.assertEqual(
                documentation.splitlines()[0], f"# `{ParsedOverrides.__name__}`"
            )
        else:
            documentation = ParsedOverrides.__doc__ or ""

        for phrase in (
            "process-local diagnostic",
            "reconstruction",
            "wire",
            "never skips",
            "selected Model Package",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, documentation)

    def test_parsed_overrides_provenance_preserves_public_dataclass_shape(self) -> None:
        package = model_package("linears/linear")
        assert package is not None
        plain = ParsedOverrides({"hidden_dim": 16})
        parsed = parse_overrides(package, {"hidden_dim": "16"})

        self.assertEqual(tuple(field.name for field in fields(plain)), ("values",))
        self.assertEqual(
            str(signature(ParsedOverrides)),
            "(values: 'Mapping[str, Any]' = <factory>) -> None",
        )
        self.assertTupleEqual(ParsedOverrides.__match_args__, ("values",))
        self.assertEqual(parsed, plain)
        self.assertEqual(repr(parsed), repr(plain))
        match parsed:
            case ParsedOverrides(values):
                self.assertEqual(dict(values), {"hidden_dim": 16})
            case _:
                self.fail("ParsedOverrides must retain one positional value pattern.")
        for operation in (asdict, astuple, deepcopy, pickle.dumps):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(TypeError, "mappingproxy"):
                    operation(parsed)

    def test_parsed_override_transforms_preserve_only_their_stated_diagnostic(
        self,
    ) -> None:
        source = model_package("linears/linear")
        selected = model_package("bert/linear")
        assert source is not None
        assert selected is not None
        parsed = parse_overrides(source, {"hidden_dim": "16"})

        with self.assertRaisesRegex(
            InspectionError,
            "validated for model 'linears/linear'.*selected model 'bert/linear'",
        ):
            materialize_configuration(
                selected,
                InspectionRequest(preset="baseline", overrides=copy(parsed)),
            )

        reconstructed = replace(parsed)
        prepared = materialize_configuration(
            selected,
            InspectionRequest(preset="baseline", overrides=reconstructed),
        )

        self.assertEqual(dict(prepared.overrides.values), {"hidden_dim": 16})

        invalid_reconstruction = replace(
            parsed,
            values={"hidden_dim": "still untyped"},
        )
        with self.assertRaisesRegex(
            InspectionError,
            "runtime key 'hidden_dim' has type str; expected int",
        ) as invalid:
            materialize_configuration(
                selected,
                InspectionRequest(
                    preset="baseline",
                    overrides=invalid_reconstruction,
                ),
            )
        self.assertIsInstance(invalid.exception.__cause__, TypeError)

        wire_reconstruction = ParsedOverrides(dict(parsed.values))
        wire_prepared = materialize_configuration(
            selected,
            InspectionRequest(preset="baseline", overrides=wire_reconstruction),
        )
        self.assertEqual(
            dict(wire_prepared.overrides.values),
            {"hidden_dim": 16},
        )

    def test_typed_override_admission_preserves_alias_and_value_semantics(self) -> None:
        package = model_package("linears/linear")
        assert package is not None
        parsed = override_module.validate_typed_overrides(
            package,
            {
                "HIDDEN_DIM": 16,
                "hidden-dim": 32,
                "hidden_dim": 64,
                "LAYER_NORM_POSITION": LayerNormPositionOptions.BEFORE,
                "stack-residual-connection-option": AdditiveResidualConfig,
            },
        )

        self.assertEqual(
            tuple(parsed.values.items()),
            (
                ("hidden_dim", 64),
                ("layer_norm_position", LayerNormPositionOptions.BEFORE),
                ("stack_residual_connection_option", AdditiveResidualConfig),
            ),
        )
        self.assertIs(
            parsed.values["layer_norm_position"],
            LayerNormPositionOptions.BEFORE,
        )
        self.assertIs(
            parsed.values["stack_residual_connection_option"],
            AdditiveResidualConfig,
        )

        prepared = materialize_configuration(
            package,
            InspectionRequest(preset="baseline", overrides=parsed),
        )
        self.assertIs(
            prepared.overrides.values["layer_norm_position"],
            LayerNormPositionOptions.BEFORE,
        )
        self.assertIs(
            prepared.overrides.values["stack_residual_connection_option"],
            AdditiveResidualConfig,
        )

    def test_unprovenanced_typed_overrides_are_admitted_without_losing_identity(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None
        supplied = ParsedOverrides(
            {
                "layer_norm_position": LayerNormPositionOptions.BEFORE,
                "stack_residual_connection_option": AdditiveResidualConfig,
            }
        )

        prepared = materialize_configuration(
            package,
            InspectionRequest(preset="baseline", overrides=supplied),
        )

        self.assertIs(
            prepared.overrides.values["layer_norm_position"],
            LayerNormPositionOptions.BEFORE,
        )
        self.assertIs(
            prepared.overrides.values["stack_residual_connection_option"],
            AdditiveResidualConfig,
        )

    def test_materialization_preflights_one_configuration_before_model_build(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None
        original_build_configuration = ModelPackage.build_configuration
        configurations: list[object] = []
        preflight_configurations: list[object | None] = []
        model_configurations: list[object] = []

        def build_configuration(
            selected_package: ModelPackage,
            *args: Any,
            **kwargs: Any,
        ) -> object:
            configuration = original_build_configuration(
                selected_package,
                *args,
                **kwargs,
            )
            configurations.append(configuration)
            return configuration

        def record_preflight(*args: Any, **kwargs: Any) -> int:
            preflight_configurations.append(kwargs.get("effective_configuration"))
            return preflight_inspection_configuration(*args, **kwargs)

        def build_model(_package: ModelPackage, configuration: object) -> object:
            model_configurations.append(configuration)
            return object()

        with (
            patch.object(
                ModelPackage,
                "build_configuration",
                new=build_configuration,
            ),
            patch.object(ModelPackage, "build_model", new=build_model),
            patch(
                "model_runtime.inspection.materialization."
                "preflight_inspection_configuration",
                new=record_preflight,
            ),
        ):
            materialized = materialize_inspection(
                package,
                InspectionRequest(preset="baseline", dataset="Cifar100"),
            )

        self.assertEqual(len(configurations), 1)
        configuration = configurations[0]
        self.assertEqual(preflight_configurations, [None, configuration])
        self.assertEqual(model_configurations, [configuration])
        self.assertIs(materialized.prepared.configuration, configuration)

    def test_typed_override_admission_rejects_unknowns_types_and_abstracts(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None

        with self.assertRaisesRegex(
            InspectionError, "Unknown override 'unknown'"
        ) as unknown:
            override_module.validate_typed_overrides(
                package,
                {"hidden_dim": "wrong type", "unknown": 1},
            )
        self.assertIsInstance(unknown.exception.__cause__, RuntimeDefaultsError)

        with self.assertRaisesRegex(
            InspectionError,
            "runtime key 'hidden_dim' has type str; expected int",
        ) as wrong_type:
            materialize_configuration(
                package,
                InspectionRequest(
                    preset="baseline",
                    overrides=ParsedOverrides({"hidden_dim": "wrong type"}),
                ),
            )
        self.assertIsInstance(wrong_type.exception.__cause__, TypeError)

        with self.assertRaisesRegex(
            InspectionError,
            "ResidualConfig is abstract",
        ) as abstract:
            override_module.validate_typed_overrides(
                package,
                {"stack_residual_connection_option": ResidualConfig},
            )
        self.assertIsInstance(abstract.exception.__cause__, ValueError)

    def test_parsed_override_provenance_rejects_different_model_identity(self) -> None:
        source = model_package("linears/linear")
        selected = model_package("bert/linear")
        assert source is not None
        assert selected is not None
        parsed = parse_overrides(source, {"hidden_dim": "16"})

        with self.assertRaisesRegex(
            InspectionError,
            "validated for model 'linears/linear'.*selected model 'bert/linear'",
        ):
            override_module.validated_overrides_for_materialization(
                selected,
                parsed,
                "baseline",
            )

    def test_same_identity_provenance_is_revalidated_against_selected_schema(
        self,
    ) -> None:
        source = _fresh_package("linears/linear")
        parsed = parse_overrides(source, {"hidden_dim": "16"})
        incompatible_config = ModuleType("tests.incompatible_runtime_defaults")
        incompatible_config.HIDDEN_DIM = "wide"
        incompatible_config.__annotations__ = {"HIDDEN_DIM": str}
        selected = ModelPackage(
            source.identity,
            _SchemaReplacingAdapter(
                source._adapter,
                _SchemaReplacingMetadata(
                    source.runtime_defaults_spec,
                    incompatible_config,
                ),
            ),
            source.inspection_construction_limits,
        )

        with patch(
            "model_runtime.inspection.materialization."
            "preflight_inspection_configuration",
            autospec=True,
        ) as preflight:
            with self.assertRaisesRegex(
                InspectionError,
                "runtime key 'hidden_dim' has type int; expected str",
            ):
                materialize_configuration(
                    selected,
                    InspectionRequest(preset="baseline", overrides=parsed),
                )
        preflight.assert_not_called()

        compatible = override_module.validated_overrides_for_materialization(
            _fresh_package("linears/linear"),
            parsed,
            "baseline",
        )
        self.assertEqual(dict(compatible.values), {"hidden_dim": 16})

    def test_same_package_provenance_rechecks_selected_preset_locks(self) -> None:
        package = model_package("linears/linear")
        assert package is not None
        parsed_without_preset = parse_overrides(
            package,
            {"stack_gate_flag": "true"},
        )

        with self.assertRaisesRegex(InspectionError, "locked fields: stack_gate_flag"):
            override_module.validated_overrides_for_materialization(
                package,
                parsed_without_preset,
                "gating",
            )

    def test_local_inspection_cli_admits_typed_values_without_reparsing(self) -> None:
        from models.inspection_cli import _resolve_inspection_request

        resolved = _resolve_inspection_request(
            [
                "--model-type",
                "linears",
                "--model",
                "linear",
                "--preset",
                "baseline",
                "--layer-norm-position",
                "BEFORE",
                "--stack-residual-connection-option",
                "AdditiveResidualConfig",
            ]
        )
        prepared = materialize_configuration(resolved.package, resolved.request)

        self.assertIs(
            prepared.overrides.values["layer_norm_position"],
            LayerNormPositionOptions.BEFORE,
        )
        self.assertIs(
            prepared.overrides.values["stack_residual_connection_option"],
            AdditiveResidualConfig,
        )

    def test_public_schema_value_kinds_and_choices_are_stable(self) -> None:
        package = model_package("bert/linear")
        assert package is not None
        fields = {field.key: field for field in configuration_schema(package).fields}
        expected = {
            "TRAINER_DETERMINISTIC": ("bool", False, False, (True, False)),
            "INPUT_DIM": ("int", 30_522, False, ()),
            "LEARNING_RATE": ("float", 0.001, False, ()),
            "TRAINER_ACCELERATOR": ("string", "cpu", False, ()),
            "STACK_ACTIVATION": (
                "enum",
                "GELU",
                False,
                (
                    "DISABLED",
                    "RELU",
                    "GELU",
                    "SIGMOID",
                    "TANH",
                    "LEAKY_RELU",
                    "ELU",
                    "SELU",
                    "SOFTPLUS",
                    "SOFTSIGN",
                    "SILU",
                    "MISH",
                    "SIN",
                    "SQUARED_RELU",
                ),
            ),
            "STACK_RESIDUAL_CONNECTION_OPTION": (
                "class",
                None,
                True,
                (
                    "AdditiveResidualConfig",
                    "AttentionResidualConfig",
                    "WeightedBlendResidualConfig",
                    "WeightedResidualConfig",
                ),
            ),
            "RESIDUAL_STACK_ACTIVATION": (
                "enum",
                None,
                True,
                (
                    "DISABLED",
                    "RELU",
                    "GELU",
                    "SIGMOID",
                    "TANH",
                    "LEAKY_RELU",
                    "ELU",
                    "SELU",
                    "SOFTPLUS",
                    "SOFTSIGN",
                    "SILU",
                    "MISH",
                    "SIN",
                    "SQUARED_RELU",
                ),
            ),
        }

        for key, value in expected.items():
            with self.subTest(key=key):
                field = fields[key]
                self.assertEqual(
                    (field.value_type, field.default, field.nullable, field.choices),
                    value,
                )

        ambiguous_package = model_package("transformer/linear_adaptive")
        assert ambiguous_package is not None
        ambiguous_fields = {
            field.key: field for field in configuration_schema(ambiguous_package).fields
        }
        residual_selector = ambiguous_fields["STACK_RESIDUAL_CONNECTION_OPTION"]
        self.assertEqual(residual_selector.value_type, "class")
        self.assertIsNone(residual_selector.default)
        self.assertTrue(residual_selector.nullable)
        self.assertTupleEqual(
            residual_selector.choices,
            (
                "AdditiveResidualConfig",
                "AttentionResidualConfig",
                "WeightedBlendResidualConfig",
                "WeightedResidualConfig",
            ),
        )

    def test_schema_hides_input_only_enum_and_class_aliases(self) -> None:
        class _RenamedActivation(Enum):
            CURRENT = "current"
            HISTORICAL = "current"
            ALTERNATIVE = "alternative"

        with (
            patch.object(
                bert_linear_config,
                "STACK_ACTIVATION",
                _RenamedActivation.CURRENT,
            ),
            patch.object(
                bert_linear_config,
                "HistoricalResidualConfig",
                WeightedResidualConfig,
                create=True,
            ),
        ):
            package = _fresh_package("bert/linear")
            fields = {
                field.key: field for field in configuration_schema(package).fields
            }
            activation = fields["STACK_ACTIVATION"]
            residual = fields["STACK_RESIDUAL_CONNECTION_OPTION"]

            self.assertEqual(activation.default, "CURRENT")
            self.assertTupleEqual(
                activation.choices,
                ("CURRENT", "ALTERNATIVE"),
            )
            self.assertNotIn("HISTORICAL", activation.choices)
            self.assertEqual(
                residual.choices.count("WeightedResidualConfig"),
                1,
            )
            self.assertNotIn("HistoricalResidualConfig", residual.choices)

            parsed = package.runtime_defaults_spec.parse_value(
                "STACK_RESIDUAL_CONNECTION_OPTION",
                "HistoricalResidualConfig",
            )
            self.assertIs(parsed, WeightedResidualConfig)
            self.assertEqual(
                package.runtime_defaults_spec.serialize_value(parsed),
                "WeightedResidualConfig",
            )

    def test_configuration_metadata_import_and_alias_precedence_is_stable(
        self,
    ) -> None:
        metadata = configuration_field_metadata(metadata_fixture_config)
        search_metadata = configuration_field_metadata(
            metadata_fixture_config,
            include_search_space=True,
        )

        self.assertEqual(
            list(metadata),
            [
                "SHARED",
                "BASE_ONLY",
                "IMPORTED_COLLISION",
                "STAR_COLLISION",
                "NESTED",
                "SECONDARY_ONLY",
                "RECURSIVE_B",
                "RECURSIVE_A",
                "EXPLICIT_ONLY",
                "ALIASED_ONLY",
                "LOCAL_ONLY",
                "ALIAS_CHAIN",
                "ALIAS_TARGET",
            ],
        )
        self.assertEqual(metadata["SHARED"]["sectionPath"], ["Local Options"])
        self.assertEqual(metadata["BASE_ONLY"]["sectionPath"], ["Base Options"])
        self.assertEqual(
            metadata["NESTED"]["sectionPath"],
            ["Base Options", "Nested Options"],
        )
        self.assertEqual(
            metadata["EXPLICIT_ONLY"]["sectionPath"],
            ["Explicit Options"],
        )
        self.assertEqual(
            metadata["IMPORTED_COLLISION"]["sectionPath"],
            ["Explicit Options"],
        )
        self.assertEqual(
            metadata["STAR_COLLISION"]["sectionPath"],
            ["Secondary Options"],
        )
        self.assertEqual(
            metadata["RECURSIVE_B"]["sectionPath"],
            ["Recursive B Options"],
        )
        self.assertEqual(
            metadata["RECURSIVE_A"]["sectionPath"],
            ["Recursive A Options"],
        )
        self.assertEqual(
            metadata["ALIASED_ONLY"]["sectionPath"],
            ["Aliased Options"],
        )
        self.assertNotIn("SEARCH_SPACE_IMPORTED", metadata)
        self.assertNotIn("SEARCH_SPACE_LOCAL", metadata)
        self.assertNotIn("EXPLICIT_NOT_IMPORTED", metadata)
        self.assertNotIn("UNSECTIONED", metadata)
        self.assertEqual(
            metadata["ALIAS_CHAIN"]["sortKey"][:-1],
            metadata["SHARED"]["sortKey"],
        )
        self.assertEqual(
            metadata["ALIAS_TARGET"]["sortKey"][:-1],
            metadata["ALIAS_CHAIN"]["sortKey"],
        )
        self.assertNotIn("CYCLE_A", metadata)
        self.assertNotIn("CYCLE_B", metadata)
        self.assertNotIn("INVALID_ALIAS", metadata)

        self.assertNotIn("BASE_ONLY", search_metadata)
        self.assertNotIn("STAR_COLLISION", search_metadata)
        self.assertNotIn("RECURSIVE_A", search_metadata)
        self.assertNotIn("RECURSIVE_B", search_metadata)
        self.assertIn("SEARCH_SPACE_IMPORTED", search_metadata)
        self.assertIn("SEARCH_SPACE_LOCAL", search_metadata)
        unsectioned = search_metadata["UNSECTIONED"]
        self.assertEqual(set(unsectioned), {"line", "sortKey"})
        self.assertEqual(unsectioned["sortKey"], [unsectioned["line"]])
        self.assertIn("EXPLICIT_ONLY", search_metadata)
        self.assertNotIn("EXPLICIT_NOT_IMPORTED", search_metadata)
        self.assertEqual(
            search_metadata["IMPORTED_COLLISION"]["sectionPath"],
            ["Explicit Options"],
        )
        self.assertIn("ALIASED_ONLY", search_metadata)

    def test_field_description_rule_precedence_is_stable(self) -> None:
        cases = (
            (
                "GATE_STACK_INDEPENDENT_FLAG",
                "Gate Stack Options",
                "bool",
                True,
                None,
                "Controls whether the dedicated gate stack uses its own stack "
                "settings instead of inheriting shared submodule settings.",
            ),
            (
                "STACK_RESIDUAL_MODEL_FLAG",
                "Layer Stack Options",
                "bool",
                False,
                False,
                "Uses the Residual Stack Options as a data-dependent query or coefficient "
                "model for the main layer stack. Attention residuals generate queries "
                "from the current output; weighted and weighted-blend residuals "
                "generate mixing coefficients from concatenated current and previous outputs.",
            ),
            (
                "STACK_BIAS_FLAG",
                "Layer Stack Options",
                "bool",
                False,
                True,
                "Controls whether linear layers in the main layer stack include "
                "bias terms.",
            ),
            (
                "STACK_GATE_FLAG",
                "Layer Stack Options",
                "bool",
                False,
                False,
                "Enables or disables gate for the main layer stack.",
            ),
            (
                "GATE_HIDDEN_DIM",
                "Gate Options",
                "int",
                False,
                32,
                "Sets the hidden feature width used by the layer gating controller. "
                "Larger values increase capacity and memory use. Only applies when "
                "the gate feature is enabled.",
            ),
            (
                "FF_GATE_HIDDEN_DIM",
                "Feed-Forward Gate Stack Options",
                "int",
                False,
                32,
                "Sets the hidden feature width used by the dedicated feed-forward "
                "gate stack. Larger values increase capacity and memory use. Only "
                "matters when this stack is configured independently.",
            ),
            (
                "TRAINER_CUSTOM_LIMIT",
                "Trainer",
                "int",
                True,
                None,
                "Passes the custom limit setting through to the PyTorch Lightning "
                "trainer. Adjust it to control runtime training behavior rather "
                "than model architecture.",
            ),
            (
                "CUSTOM_WIDTH",
                "Custom Options",
                "float",
                True,
                None,
                "Sets the numeric width value for the custom options. Tune it when "
                "changing capacity, regularization, or runtime limits. Use None to "
                "inherit the builder default when inheritance is supported.",
            ),
            (
                "RECURRENT_NO_GRADIENT_TRANSITION_COUNT",
                "Recurrent Layer Options",
                "int",
                True,
                None,
                "Sets how many initial recurrent transitions run without gradients. "
                "ACT needs more tracked answers than its minimum. TRM and HRM default "
                "to tracking only the last answer. "
                "Explicit zero keeps every executed transition in one autograd "
                "chain and, with smooth growth and no gradient suffix, selects the "
                "nested handoff.",
            ),
            (
                "CLUSTER_HALTING_OWNER",
                "Neuron Cluster",
                "enum",
                False,
                "CLUSTER",
                "CLUSTER shares one route controller. WINNING_NEURON uses the occupied "
                "winner's predictor on the mixed response.",
            ),
            (
                "CLUSTER_HALTING_GRANULARITY",
                "Neuron Cluster",
                "enum",
                False,
                "SEQUENCE",
                "SEQUENCE scores the pooled mixture once per image. TOKEN scores each live "
                "position separately with the winning Neuron's ACT gate. All positions share "
                "one route and keep their original order.",
            ),
        )

        for key, section, kind, nullable, default, expected in cases:
            with self.subTest(key=key):
                self.assertEqual(
                    config_field_description(
                        key,
                        section=section,
                        kind=kind,
                        nullable=nullable,
                        default=default,
                    ),
                    expected,
                )

    def test_runtime_defaults_policy_is_compiled_once_per_selected_package(
        self,
    ) -> None:
        catalog_package = model_package("linears/linear")
        assert catalog_package is not None
        package = ModelPackage(
            catalog_package.identity,
            catalog_package._adapter,
            catalog_package.inspection_construction_limits,
        )
        with patch(
            "model_runtime.packages.configuration_metadata.configuration_field_metadata",
            autospec=True,
            side_effect=configuration_field_metadata,
        ) as metadata:
            first = runtime_defaults_spec(package)
            second = runtime_defaults_spec(package)
            configuration_schema(package)
            parse_overrides(package, {"hidden-dim": "64"})

        self.assertIs(first, second)
        metadata.assert_not_called()

    def test_runtime_defaults_metadata_is_a_defensive_cached_snapshot(self) -> None:
        catalog_package = model_package("linears/linear")
        assert catalog_package is not None
        from model_runtime.packages import metadata as metadata_owner

        package = ModelPackage(catalog_package.identity, catalog_package._adapter)
        captured_metadata: list[dict[str, dict[str, Any]]] = []
        compile_metadata = metadata_owner._compile_declared_metadata

        def capture_metadata(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
            metadata = compile_metadata(*args, **kwargs)
            captured_metadata.append(metadata)
            return metadata

        with patch.object(
            metadata_owner, "_compile_declared_metadata", side_effect=capture_metadata
        ):
            spec = runtime_defaults_spec(package)

        self.assertEqual(len(captured_metadata), 2)
        configuration_source, search_source = captured_metadata
        configuration_key = next(
            key
            for key, entry in configuration_source.items()
            if isinstance(entry.get("sortKey"), list)
            and isinstance(entry.get("sectionPath"), list)
        )
        search_key = next(
            key
            for key, entry in search_source.items()
            if isinstance(entry.get("sortKey"), list)
        )

        first_configuration = spec.configuration_metadata[configuration_key]
        first_search = spec.search_metadata[search_key]
        expected_configuration = deepcopy(dict(first_configuration))
        expected_search = deepcopy(dict(first_search))
        expected_configuration_order = spec.ordered_configuration_keys()
        expected_search_order = spec.ordered_search_items()
        expected_schema_order = tuple(
            field.key for field in configuration_schema(package).fields
        )
        expected_search_schema_order = tuple(
            axis.search_key for axis in search_space_schema(package).axes
        )
        spec_representation = repr(spec)
        self.assertIn("configuration_metadata=mappingproxy({", spec_representation)
        self.assertIn("search_metadata=mappingproxy({", spec_representation)
        self.assertNotIn("_MetadataSnapshot", spec_representation)
        self.assertNotIn(" object at 0x", spec_representation)

        with self.assertRaises(TypeError):
            cast(Any, first_configuration)["line"] = -1
        configuration_sort_key = first_configuration["sortKey"]
        configuration_section_path = first_configuration["sectionPath"]
        search_sort_key = first_search["sortKey"]
        assert isinstance(configuration_sort_key, list)
        assert isinstance(configuration_section_path, list)
        assert isinstance(search_sort_key, list)
        cast(list[Any], configuration_sort_key).append(10**9)
        cast(list[Any], configuration_section_path).append("Mutated Projection")
        cast(list[Any], search_sort_key).append(10**9)

        source_configuration_sort_key = configuration_source[configuration_key][
            "sortKey"
        ]
        source_configuration_section_path = configuration_source[configuration_key][
            "sectionPath"
        ]
        source_search_sort_key = search_source[search_key]["sortKey"]
        assert isinstance(source_configuration_sort_key, list)
        assert isinstance(source_configuration_section_path, list)
        assert isinstance(source_search_sort_key, list)
        cast(list[Any], source_configuration_sort_key).append(-1)
        cast(list[Any], source_configuration_section_path).append("Mutated Source")
        cast(list[Any], source_search_sort_key).append(-1)
        search_source[search_key]["line"] = -1

        second_configuration = spec.configuration_metadata[configuration_key]
        second_search = spec.search_metadata[search_key]
        self.assertEqual(dict(second_configuration), expected_configuration)
        self.assertEqual(dict(second_search), expected_search)
        self.assertIsNot(first_configuration, second_configuration)
        self.assertIsNot(
            first_configuration["sortKey"],
            second_configuration["sortKey"],
        )
        self.assertIsNot(
            first_configuration["sectionPath"],
            second_configuration["sectionPath"],
        )
        self.assertIsNot(first_search["sortKey"], second_search["sortKey"])
        self.assertIsInstance(second_configuration["sortKey"], list)
        self.assertIsInstance(second_configuration["sectionPath"], list)
        self.assertIsInstance(second_search["sortKey"], list)
        self.assertEqual(
            spec.ordered_configuration_keys(), expected_configuration_order
        )
        self.assertEqual(spec.ordered_search_items(), expected_search_order)
        self.assertEqual(
            tuple(field.key for field in configuration_schema(package).fields),
            expected_schema_order,
        )
        self.assertEqual(
            tuple(axis.search_key for axis in search_space_schema(package).axes),
            expected_search_schema_order,
        )

    def test_runtime_defaults_cache_uses_selected_package_identity(self) -> None:
        catalog_package = model_package("linears/linear")
        assert catalog_package is not None
        first_package = ModelPackage(
            catalog_package.identity,
            catalog_package._adapter,
            catalog_package.inspection_construction_limits,
        )
        second_package = ModelPackage(
            catalog_package.identity,
            catalog_package._adapter,
            catalog_package.inspection_construction_limits,
        )

        first = runtime_defaults_spec(first_package)
        second = runtime_defaults_spec(second_package)

        self.assertIsNot(first, second)
        self.assertEqual(first.resolve_key("hidden-dim"), "HIDDEN_DIM")
        self.assertEqual(first.resolve_key("hidden_dim"), "HIDDEN_DIM")

    def test_broken_package_override_failures_are_transport_neutral(self) -> None:
        package = _broken_package()
        self.assertEqual(canonicalize_overrides(package, {}), {})
        self.assertEqual(canonicalize_overrides(package, None), {})
        calls = (
            lambda: supported_config_keys(package),
            lambda: parse_overrides(package, {"HIDDEN_DIM": "1"}),
            lambda: canonicalize_overrides(package, {"HIDDEN_DIM": "1"}),
            lambda: serialize_overrides(package, {"HIDDEN_DIM": "1"}),
            lambda: reject_locked_overrides(package, "baseline", {}),
            lambda: override_module.reject_conflicting_locked_overrides(
                package,
                "baseline",
                {},
            ),
        )

        for call in calls:
            with self.subTest(call=call):
                with self.assertRaisesRegex(
                    InspectionError,
                    "Failed to import model package 'broken/missing'",
                ) as raised:
                    call()
                self.assertIsInstance(raised.exception.__cause__, ModuleNotFoundError)

    def test_override_module_preserves_all_function_owners_and_exports(self) -> None:
        expected_exports = [
            "canonicalize_overrides",
            "parse_overrides",
            "reject_conflicting_locked_overrides",
            "reject_locked_overrides",
            "resolve_override_key",
            "serialize_overrides",
            "supported_config_keys",
        ]

        self.assertEqual(override_module.__all__, expected_exports)
        for name in expected_exports:
            with self.subTest(name=name):
                operation = getattr(override_module, name)
                self.assertEqual(operation.__module__, override_module.__name__)

    def test_semantic_override_failure_keeps_runtime_defaults_error_as_cause(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None

        with self.assertRaises(InspectionError) as raised:
            parse_overrides(package, {"NO_SUCH_FIELD": "1"})

        self.assertIsInstance(
            raised.exception.__cause__,
            RuntimeDefaultsError,
        )

    def test_broken_package_schema_failures_are_transport_neutral(self) -> None:
        package = _broken_package()

        for inspect_schema in (configuration_schema, search_space_schema):
            with self.subTest(call=inspect_schema.__name__):
                with self.assertRaisesRegex(
                    InspectionError,
                    "Failed to import model package 'broken/missing'",
                ):
                    inspect_schema(package)

    def test_selected_package_produces_frozen_configuration_records(self) -> None:
        package = model_package("linears/linear")
        assert package is not None

        schema = configuration_schema(package, preset="gating")

        self.assertIsInstance(schema, ConfigurationSchema)
        self.assertEqual(schema.identity, package.identity)
        self.assertIsInstance(schema.fields, tuple)
        fields = {field.key: field for field in schema.fields}
        self.assertEqual(fields["HIDDEN_DIM"].value_type, "int")
        self.assertEqual(fields["HIDDEN_DIM"].default, 32)
        self.assertEqual(fields["HIDDEN_DIM"].section_path, ("Global",))
        self.assertEqual(
            fields["HIDDEN_DIM"].maximum,
            package.inspection_construction_limits.maximum_hidden_dimension,
        )
        self.assertEqual(
            fields["STACK_NUM_LAYERS"].maximum,
            package.inspection_construction_limits.maximum_layer_count,
        )
        self.assertTrue(fields["STACK_GATE_FLAG"].locked)
        self.assertEqual(fields["STACK_GATE_FLAG"].locked_value, True)
        self.assertEqual(fields["HIDDEN_DIM"].applicable_when, ())

    def test_selected_adaptive_package_produces_search_metadata_records(self) -> None:
        package = model_package("linears/linear_adaptive")
        assert package is not None

        search = search_space_schema(
            package,
            preset="baseline",
            presets=("full-stack", "dual-weight-gating"),
        )

        self.assertIsInstance(search, SearchSpace)
        self.assertIsInstance(search.axes, tuple)
        axes = {axis.key: axis for axis in search.axes}
        self.assertEqual(axes["HIDDEN_DIM"].value_type, "int")
        self.assertEqual(axes["WEIGHT_OPTION"].search_key, "SEARCH_SPACE_WEIGHT_OPTION")
        self.assertTrue(axes["WEIGHT_OPTION"].locked)
        self.assertIn("FULL_STACK", axes["WEIGHT_OPTION"].locked_by_presets)

    def test_override_parsing_uses_runtime_default_types_and_model_parameters(
        self,
    ) -> None:
        package = model_package("linears/linear")
        assert package is not None

        parsed = parse_overrides(
            package,
            {"hidden-dim": "128", "stack_gate_flag": "true"},
        )

        self.assertEqual(
            dict(parsed.values),
            {"hidden_dim": 128, "stack_gate_flag": True},
        )

    def test_residual_override_uses_concrete_config_class_names(self) -> None:
        package = model_package("linears/linear")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        residual_selector = fields["STACK_RESIDUAL_CONNECTION_OPTION"]
        residual_model_flag = fields["STACK_RESIDUAL_MODEL_FLAG"]
        residual_stack_hidden_dim = fields["RESIDUAL_STACK_HIDDEN_DIM"]

        self.assertEqual(residual_selector.value_type, "class")
        self.assertIsNone(residual_selector.default)
        self.assertTrue(residual_selector.nullable)
        self.assertEqual(
            residual_selector.choices,
            (
                "AdditiveResidualConfig",
                "AttentionResidualConfig",
                "WeightedBlendResidualConfig",
                "WeightedResidualConfig",
            ),
        )
        self.assertEqual(residual_model_flag.value_type, "bool")
        self.assertIs(residual_model_flag.default, False)
        self.assertFalse(residual_model_flag.nullable)
        self.assertIn(
            "Residual Stack Options as a data-dependent query or coefficient model",
            residual_model_flag.description,
        )
        self.assertTupleEqual(residual_model_flag.applicable_when, ())
        self.assertEqual(
            residual_stack_hidden_dim.section_path,
            ("Residual Options", "Residual Stack Options"),
        )
        self.assertEqual(
            residual_stack_hidden_dim.flag,
            "--residual-stack-hidden-dim",
        )
        parsed = parse_overrides(
            package,
            {
                "stack_residual_connection_option": "WeightedResidualConfig",
                "stack_residual_model_flag": "true",
                "residual_stack_independent_flag": "true",
                "residual_stack_hidden_dim": "48",
            },
        )
        self.assertIs(
            parsed.values["stack_residual_connection_option"],
            WeightedResidualConfig,
        )
        self.assertIs(parsed.values["stack_residual_model_flag"], True)
        self.assertIs(parsed.values["residual_stack_independent_flag"], True)
        self.assertEqual(parsed.values["residual_stack_hidden_dim"], 48)
        self.assertEqual(
            serialize_overrides(
                package,
                {
                    "stack_residual_connection_option": "WeightedResidualConfig",
                    "stack_residual_model_flag": "true",
                    "residual_stack_independent_flag": "true",
                    "residual_stack_hidden_dim": "48",
                },
            ),
            {
                "STACK_RESIDUAL_CONNECTION_OPTION": "WeightedResidualConfig",
                "STACK_RESIDUAL_MODEL_FLAG": True,
                "RESIDUAL_STACK_INDEPENDENT_FLAG": True,
                "RESIDUAL_STACK_HIDDEN_DIM": 48,
            },
        )
        with self.assertRaisesRegex(InspectionError, "unknown config class 'RESIDUAL'"):
            parse_overrides(
                package,
                {"stack_residual_connection_option": "RESIDUAL"},
            )

    def test_transformer_residual_selectors_use_updated_public_configs(self) -> None:
        package = model_package("transformer/linear")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        expected_choices = (
            "AdditiveResidualConfig",
            "AttentionResidualConfig",
            "WeightedBlendResidualConfig",
            "WeightedResidualConfig",
        )

        for key in (
            "STACK_RESIDUAL_CONNECTION_OPTION",
            "RECURRENT_RESIDUAL_CONNECTION_OPTION",
        ):
            with self.subTest(key=key):
                selector = fields[key]
                self.assertEqual(selector.value_type, "class")
                self.assertIsNone(selector.default)
                self.assertTrue(selector.nullable)
                self.assertEqual(selector.choices, expected_choices)

        parsed = parse_overrides(
            package,
            {
                "stack_residual_connection_option": "WeightedResidualConfig",
                "recurrent_residual_connection_option": "AdditiveResidualConfig",
            },
        )
        self.assertIs(
            parsed.values["stack_residual_connection_option"],
            WeightedResidualConfig,
        )
        self.assertIs(
            parsed.values["recurrent_residual_connection_option"],
            AdditiveResidualConfig,
        )

    def test_recurrent_override_uses_concrete_config_class_names(self) -> None:
        package = model_package("transformer/linear")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        selector = fields["RECURRENT_COMPOSITION_OPTION"]

        self.assertEqual(selector.value_type, "class")
        self.assertEqual(selector.default, "RecurrentLayerConfig")
        self.assertFalse(selector.nullable)
        self.assertEqual(
            selector.choices,
            (
                "HierarchicalReasoningModelRecurrentConfig",
                "MultiRateRecurrentConfig",
                "RecurrentLayerConfig",
                "TinyRecursiveModelRecurrentConfig",
            ),
        )
        parsed = parse_overrides(
            package,
            {"recurrent_composition_option": "TinyRecursiveModelRecurrentConfig"},
        )
        self.assertIs(
            parsed.values["recurrent_composition_option"],
            TinyRecursiveModelRecurrentConfig,
        )
        hierarchical_reasoning_model_parsed = parse_overrides(
            package,
            {
                "recurrent_composition_option": "HierarchicalReasoningModelRecurrentConfig"
            },
        )
        self.assertIs(
            hierarchical_reasoning_model_parsed.values["recurrent_composition_option"],
            HierarchicalReasoningModelRecurrentConfig,
        )
        self.assertEqual(
            serialize_overrides(
                package,
                {"recurrent_composition_option": "TinyRecursiveModelRecurrentConfig"},
            ),
            {"RECURRENT_COMPOSITION_OPTION": "TinyRecursiveModelRecurrentConfig"},
        )
        self.assertEqual(
            serialize_overrides(
                package,
                {
                    "recurrent_composition_option": "HierarchicalReasoningModelRecurrentConfig"
                },
            ),
            {
                "RECURRENT_COMPOSITION_OPTION": "HierarchicalReasoningModelRecurrentConfig"
            },
        )
        with self.assertRaisesRegex(InspectionError, "abstract"):
            parse_overrides(
                package,
                {"recurrent_composition_option": "RecurrentCompositionConfig"},
            )
        for retired_name in ("HRMRecurrentConfig", "TRMRecurrentConfig"):
            with self.subTest(retired_name=retired_name):
                with self.assertRaisesRegex(InspectionError, "unknown config class"):
                    parse_overrides(
                        package,
                        {"recurrent_composition_option": retired_name},
                    )

    def test_recurrent_reinjection_runtime_defaults_are_boolean_fields(self) -> None:
        package = model_package("transformer/linear")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        keys = (
            "RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG",
            "ATTN_RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG",
            "FF_RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG",
        )
        for key in keys:
            with self.subTest(key=key):
                field = fields[key]
                self.assertEqual(field.value_type, "bool")
                self.assertIs(field.default, False)
                self.assertFalse(field.nullable)
                self.assertEqual(field.choices, (True, False))

        parsed = parse_overrides(
            package,
            {
                "recurrent_reinject_original_hidden_flag": "true",
                "attn-recurrent-reinject-original-hidden-flag": "true",
                "ff_recurrent_reinject_original_hidden_flag": "false",
            },
        )
        self.assertEqual(
            dict(parsed.values),
            {
                "recurrent_reinject_original_hidden_flag": True,
                "attn_recurrent_reinject_original_hidden_flag": True,
                "ff_recurrent_reinject_original_hidden_flag": False,
            },
        )

    def test_recurrent_fields_expose_exact_sections_and_types(self) -> None:
        package = model_package("transformer/linear")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        variants = (
            "HierarchicalReasoningModelRecurrentConfig",
            "MultiRateRecurrentConfig",
            "RecurrentLayerConfig",
            "TinyRecursiveModelRecurrentConfig",
        )
        restricted_types = {
            "RECURRENT_MAX_STEPS": "int",
            "RECURRENT_VARIANT_CONFIG": "json",
            "RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG": "bool",
            "RECURRENT_LATENT_UPDATES_PER_ANSWER_UPDATE": "int",
            "RECURRENT_ANSWER_UPDATE_COUNT": "int",
            "RECURRENT_HIGH_CYCLES": "int",
            "RECURRENT_LOW_CYCLES": "int",
            "RECURRENT_HIGH_BLOCK_CONFIG": "json",
            "RECURRENT_LOW_BLOCK_CONFIG": "json",
            "RECURRENT_INITIALIZATION_STANDARD_DEVIATION": "float",
        }
        scopes = (
            ("", ("Controller Options", "Recurrent Layer Options")),
            (
                "ATTN_",
                (
                    "Attention Options",
                    "Attention Projection Stack Options",
                    "Attention Projection Recurrent Layer Options",
                ),
            ),
            (
                "FF_",
                (
                    "Feed-Forward Stack Options",
                    "Feed-Forward Recurrent Layer Options",
                ),
            ),
        )

        for prefix, section_path in scopes:
            with self.subTest(prefix=prefix or "top-level"):
                selector_key = f"{prefix}RECURRENT_COMPOSITION_OPTION"
                selector = fields[selector_key]
                self.assertEqual(selector.section_path, section_path)
                self.assertEqual(selector.value_type, "class")
                self.assertEqual(selector.choices, variants)
                enabled = {f"{prefix}RECURRENT_FLAG": (True,)}
                self.assertEqual(
                    {rule.key: rule.values for rule in selector.applicable_when},
                    enabled,
                )
                applicable_variants = {
                    "RECURRENT_MAX_STEPS": (
                        "RecurrentLayerConfig",
                        "MultiRateRecurrentConfig",
                    ),
                    "RECURRENT_VARIANT_CONFIG": ("MultiRateRecurrentConfig",),
                    "RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG": (
                        "RecurrentLayerConfig",
                    ),
                    "RECURRENT_LATENT_UPDATES_PER_ANSWER_UPDATE": (
                        "TinyRecursiveModelRecurrentConfig",
                    ),
                    "RECURRENT_ANSWER_UPDATE_COUNT": (
                        "TinyRecursiveModelRecurrentConfig",
                    ),
                    "RECURRENT_HIGH_CYCLES": (
                        "HierarchicalReasoningModelRecurrentConfig",
                    ),
                    "RECURRENT_LOW_CYCLES": (
                        "HierarchicalReasoningModelRecurrentConfig",
                    ),
                    "RECURRENT_HIGH_BLOCK_CONFIG": (
                        "HierarchicalReasoningModelRecurrentConfig",
                    ),
                    "RECURRENT_LOW_BLOCK_CONFIG": (
                        "HierarchicalReasoningModelRecurrentConfig",
                    ),
                    "RECURRENT_INITIALIZATION_STANDARD_DEVIATION": (
                        "HierarchicalReasoningModelRecurrentConfig",
                        "TinyRecursiveModelRecurrentConfig",
                    ),
                }

                for suffix, value_type in restricted_types.items():
                    target = fields[f"{prefix}{suffix}"]
                    self.assertEqual(target.section_path, section_path)
                    self.assertEqual(target.value_type, value_type)
                    self.assertEqual(
                        {rule.key: rule.values for rule in target.applicable_when},
                        {**enabled, selector_key: applicable_variants[suffix]},
                    )

                shared = fields[f"{prefix}RECURRENT_NO_GRADIENT_TRANSITION_COUNT"]
                self.assertEqual(shared.value_type, "int")
                self.assertIsNone(shared.default)
                self.assertTrue(shared.nullable)
                self.assertEqual(
                    {rule.key: rule.values for rule in shared.applicable_when}, enabled
                )

        self.assertEqual(
            fields["RECURRENT_STACK_GATE_FLAG"].section_path,
            (
                "Controller Options",
                "Recurrent Layer Options",
                "Recurrent Gate Options",
            ),
        )
        self.assertEqual(
            fields["RECURRENT_STACK_HALTING_FLAG"].section_path,
            (
                "Controller Options",
                "Recurrent Layer Options",
                "Recurrent Halting Options",
            ),
        )
        self.assertEqual(fields["RECURRENT_STACK_GATE_FLAG"].applicable_when, ())
        self.assertEqual(
            fields["RECURRENT_RESIDUAL_CONNECTION_OPTION"].applicable_when,
            (),
        )
        self.assertEqual(
            fields["ATTN_RECURRENT_LAYER_NORM_POSITION"].applicable_when,
            (),
        )
        self.assertEqual(fields["ATTN_MEMORY_FLAG"].applicable_when, ())
        self.assertEqual(fields["FF_RECURRENT_STACK_HALTING_FLAG"].applicable_when, ())

    def test_top_level_recurrent_no_gradient_count_parses_int_and_none(self) -> None:
        package = model_package("transformer/linear")
        assert package is not None

        count = parse_overrides(
            package,
            {"recurrent_no_gradient_transition_count": "7"},
        )
        disabled = parse_overrides(
            package,
            {"recurrent_no_gradient_transition_count": "null"},
        )

        self.assertEqual(count.values["recurrent_no_gradient_transition_count"], 7)
        self.assertIsNone(disabled.values["recurrent_no_gradient_transition_count"])

    def test_applicability_projection_and_validation_order_are_stable(self) -> None:
        metadata = {
            "RECURRENT_MAX_STEPS": {
                "RECURRENT_COMPOSITION_OPTION": (
                    RecurrentLayerConfig,
                    TinyRecursiveModelRecurrentConfig,
                ),
                "RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG": [True, False],
            },
            "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": {
                "RECURRENT_MAX_STEPS": (2, 3),
            },
        }
        with patch.object(
            transformer_linear_config,
            "CONFIG_FIELD_APPLICABILITY",
            metadata,
            create=True,
        ):
            fields = {
                field.key: field
                for field in configuration_schema(
                    _fresh_package("transformer/linear")
                ).fields
            }

        self.assertEqual(
            tuple(
                (condition.key, condition.values)
                for condition in fields["RECURRENT_MAX_STEPS"].applicable_when
            ),
            (
                (
                    "RECURRENT_COMPOSITION_OPTION",
                    (
                        "RecurrentLayerConfig",
                        "TinyRecursiveModelRecurrentConfig",
                    ),
                ),
                ("RECURRENT_REINJECT_ORIGINAL_HIDDEN_FLAG", (True, False)),
            ),
        )
        self.assertEqual(
            tuple(
                (condition.key, condition.values)
                for condition in fields[
                    "RECURRENT_NO_GRADIENT_TRANSITION_COUNT"
                ].applicable_when
            ),
            (("RECURRENT_MAX_STEPS", (2, 3)),),
        )

        cycle_before_unknown_target = {
            "RECURRENT_MAX_STEPS": {
                "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": (None,),
            },
            "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": {
                "RECURRENT_MAX_STEPS": (2,),
            },
            "NOT_A_RUNTIME_DEFAULT": {},
        }
        with (
            patch.object(
                transformer_linear_config,
                "CONFIG_FIELD_APPLICABILITY",
                cycle_before_unknown_target,
                create=True,
            ),
            self.assertRaises(InspectionError) as raised,
        ):
            configuration_schema(_fresh_package("transformer/linear"))
        self.assertEqual(
            str(raised.exception),
            "Model 'transformer/linear' CONFIG_FIELD_APPLICABILITY contains "
            "unknown target key 'NOT_A_RUNTIME_DEFAULT'.",
        )

    def test_applicability_mapping_is_validated_before_supported_keys(self) -> None:
        class HashFailure(str):
            def __hash__(self) -> int:
                raise AssertionError("supported key was hashed")

        spec = SimpleNamespace(
            configuration_applicability=lambda: [],
            package=SimpleNamespace(catalog_key="fixture/model"),
        )

        with self.assertRaisesRegex(
            InspectionError,
            "CONFIG_FIELD_APPLICABILITY must be a mapping",
        ):
            _configuration_field_applicability(
                spec,  # type: ignore[arg-type]
                [HashFailure("FIELD")],
            )

    def test_applicability_errors_precede_missing_heading_metadata(self) -> None:
        package = _fresh_package("transformer/linear")
        with (
            patch.object(
                transformer_linear_config,
                "CONFIG_FIELD_APPLICABILITY",
                {"NOT_A_RUNTIME_DEFAULT": {}},
                create=True,
            ),
            patch(
                "model_runtime.packages.metadata.ModelMetadata._configuration_metadata",
                return_value={},
            ),
            self.assertRaisesRegex(
                InspectionError,
                "unknown target key 'NOT_A_RUNTIME_DEFAULT'",
            ),
        ):
            configuration_schema(package)

    def test_invalid_recurrent_applicability_metadata_is_rejected(self) -> None:
        cases = (
            (
                "unknown target key",
                {
                    "NOT_A_RUNTIME_DEFAULT": {
                        "RECURRENT_COMPOSITION_OPTION": (RecurrentLayerConfig,)
                    }
                },
            ),
            (
                "unknown controller key",
                {
                    "RECURRENT_MAX_STEPS": {
                        "NOT_A_RUNTIME_DEFAULT": (RecurrentLayerConfig,)
                    }
                },
            ),
            (
                "cannot be empty",
                {"RECURRENT_MAX_STEPS": {"RECURRENT_COMPOSITION_OPTION": ()}},
            ),
            (
                "depend on itself",
                {"RECURRENT_MAX_STEPS": {"RECURRENT_MAX_STEPS": (2,)}},
            ),
            (
                "dependency cycle",
                {
                    "RECURRENT_MAX_STEPS": {
                        "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": (None,)
                    },
                    "RECURRENT_NO_GRADIENT_TRANSITION_COUNT": {
                        "RECURRENT_MAX_STEPS": (2,)
                    },
                },
            ),
        )

        for message, metadata in cases:
            with (
                self.subTest(message=message),
                patch.object(
                    transformer_linear_config,
                    "CONFIG_FIELD_APPLICABILITY",
                    metadata,
                    create=True,
                ),
                self.assertRaisesRegex(InspectionError, message),
            ):
                configuration_schema(_fresh_package("transformer/linear"))

    def test_invalid_and_locked_overrides_raise_transport_neutral_error(self) -> None:
        package = model_package("linears/linear")
        assert package is not None

        with self.assertRaisesRegex(InspectionError, "Unknown override"):
            parse_overrides(package, {"NO_SUCH_FIELD": "1"})
        with self.assertRaisesRegex(InspectionError, "locked fields"):
            parse_overrides(
                package,
                {"stack_gate_flag": "false"},
                preset="gating",
            )

    def test_expert_lock_aliases_are_canonical_across_inspection(self) -> None:
        package = model_package("transformer/expert_linear")
        assert package is not None

        fields = {
            field.key: field
            for field in configuration_schema(package, preset="top1-switch-aux").fields
        }
        axes = {
            axis.key: axis
            for axis in search_space_schema(
                package,
                preset="top1-switch-aux",
            ).axes
        }

        self.assertTrue(fields["TOP_K"].locked)
        self.assertEqual(fields["TOP_K"].locked_value, 1)
        self.assertTrue(axes["TOP_K"].locked)
        self.assertEqual(axes["TOP_K"].locked_value, 1)
        with self.assertRaisesRegex(InspectionError, "locked fields: top_k"):
            parse_overrides(
                package,
                {"top_k": "1"},
                preset="top1-switch-aux",
            )

    def test_configuration_validation_builds_without_constructing_a_graph(self) -> None:
        package = model_package("linears/linear_adaptive")
        assert package is not None

        fields = {field.key: field for field in configuration_schema(package).fields}
        self.assertEqual(fields["WEIGHT_SHARE_GENERATOR_FLAG"].value_type, "bool")
        self.assertIn(
            "OuterProductDynamicWeightConfig", fields["WEIGHT_OPTION"].choices
        )

        validate_configuration(
            package,
            InspectionRequest(
                preset="baseline",
                overrides={
                    "weight_option_flag": "true",
                    "weight_option": "OuterProductDynamicWeightConfig",
                    "weight_share_generator_flag": "true",
                },
            ),
        )
        with self.assertRaisesRegex(InspectionError, "weight_option.*must be set"):
            validate_configuration(
                package,
                InspectionRequest(
                    preset="baseline",
                    overrides={"weight_option_flag": "true"},
                ),
            )


if __name__ == "__main__":
    unittest.main()


def test_postponed_annotated_nullable_enum_parses_validates_and_describes_one_field():
    from enum import Enum
    from typing import Annotated, get_args

    class Choice(Enum):
        FIRST = 1
        SECOND = 2

    source = _fresh_package("linears/linear")
    original = source._adapter.load_metadata()
    config = ModuleType("annotated_runtime_fixture")
    config.__dict__.update(vars(original._runtime_defaults_source))
    config.CALLBACK_EARLY_STOPPING_METRIC = None
    config.Choice, config.Annotated = Choice, Annotated
    config.callback_section = get_args(
        config.__annotations__["CALLBACK_EARLY_STOPPING_METRIC"]
    )[1]
    config.__annotations__ = {
        **config.__annotations__,
        "CALLBACK_EARLY_STOPPING_METRIC": "Annotated[Choice | None, 'choice', callback_section]",
    }
    metadata = ModelMetadata(
        source.identity,
        config,
        original._dataset_options_source,
        original._monitor_options_source,
        original._search_space_source,
        configuration_metadata_sections=original._configuration_metadata_sections,
        search_metadata_sections=original._search_metadata_sections,
    )
    package = ModelPackage(
        source.identity,
        _SchemaReplacingAdapter(source._adapter, metadata),
        source.inspection_construction_limits,
    )
    spec = package.runtime_defaults_spec
    assert (
        spec.annotations["CALLBACK_EARLY_STOPPING_METRIC"]
        == Annotated[Choice | None, "choice"]
    )
    assert spec.parse_value("CALLBACK_EARLY_STOPPING_METRIC", "FIRST") is Choice.FIRST
    spec.validate_typed_values({"callback_early_stopping_metric": Choice.FIRST})
    field = next(
        field
        for field in configuration_schema(package).fields
        if field.key == "CALLBACK_EARLY_STOPPING_METRIC"
    )
    assert field.value_type == "enum" and field.nullable
    assert [value.rsplit(".", 1)[-1] for value in field.choices] == ["FIRST", "SECOND"]
