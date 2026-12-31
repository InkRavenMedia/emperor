"""Portable regional encoder overrides for package, CLI, inspection and replay.

The wire value is canonical JSON text. No deserializer reads files, imports a
user-named module or evaluates code. Each model starts from the same package
preset, dataset and outer overrides. Only its resolved nucleus is selected.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from emperor.neuron import NeuronClusterConfig, NucleusConfig
    from model_runtime.packages.definition import ModelPackage
    from model_runtime.packages.runtime_defaults import RuntimeDefaultsSpec


# These settings belong to the surrounding run, readout, grid or shared
# interface. Architecture choices come from the selected package's own spec.
_SHARED_SECTIONS = {
    "Trainer",
    "Callback",
    "Run",
    "Neuron Cluster",
    "Supervision",
    "Image Patches",
    "Positional Embedding",
    "Embedding Pipeline",
    "Masked Image Pretraining",
    "Image Classification and Reconstruction",
    "Hierarchical Masked-Word Options",
    "Masked-Language-Modeling Head",
    "Next-Sentence-Prediction Head",
    "Predictive BERT",
    "Output Head",
    "Sequence Expansion",
    "Optional Sequence Expansion",
    "Encoder Sequence Expansion",
    "Decoder Sequence Expansion",
}
_SHARED_FIELDS = {
    "input_dim",
    "output_dim",
    "hidden_dim",
    "embedding_dim",
    "model_dim",
    "sequence_length",
    "source_sequence_length",
    "target_sequence_length",
    "input_channels",
    "output_bias_flag",
    "encoder_output_normalization",
    "learning_rate",
    "batch_size",
    "vocab_size",
}
_LAYOUT_FIELDS = {
    "models",
    "default",
    "core",
    "rings",
    "shells",
    "planes",
    "boxes",
    "distribute",
}
_LEARNING_FIELDS = {
    "freeze_after_batches",
    "update_interval_batches",
    "detach_frozen_output",
    "train_attention_source_memory",
}
_STAGE_FIELDS = {
    "model",
    "after_batches",
    "initialization",
    "introduction_batches",
    "imitation_batches",
    "tolerance",
}


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field {key!r}.")
        result[key] = value
    return result


def _dump(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":"), default=dict
    )


def _object(value: object, label: str, keys: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object.")
    fields = cast(dict[str, Any], value)
    if keys is not None and (unknown := fields.keys() - keys):
        raise ValueError(f"Unknown {label} fields: {sorted(unknown)}.")
    return fields


def _document(raw: object) -> dict[str, Any]:
    try:
        if isinstance(raw, Mapping):
            raw = _dump(cast(Mapping[str, Any], raw))
        if not isinstance(raw, str):
            raise ValueError("Expected a JSON document.")
        value = json.loads(raw, object_pairs_hook=_unique_pairs)
        # Reject NaN, infinity and numeric overflow (including e.g. 1e500).
        _dump(value)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError(f"Expected finite cluster regions JSON. {error}") from error
    return _object(value, "cluster regions", _LAYOUT_FIELDS)


def _local_key(spec: RuntimeDefaultsSpec, key: str) -> str:
    from model_runtime.packages.presets import is_run_owned_config_key

    resolved = spec.resolve_key(key)
    if resolved is None:
        raise ValueError(f"Unknown regional override {key!r}.")
    field = spec.model_parameter(resolved)
    section = spec.configuration_metadata.get(resolved, {}).get("sectionPath")
    if (
        is_run_owned_config_key(field)
        or spec.is_feedback_key(field)
        or field in _SHARED_FIELDS
        or field.startswith(
            (
                "cluster_",
                "image_",
                "patch_",
                "decoder_",
                "positional_embedding_",
            )
        )
        or (section and section[0] in _SHARED_SECTIONS)
    ):
        raise ValueError(f"{field} belongs to the enclosing model or run.")
    return field


def _model_overrides(
    spec: RuntimeDefaultsSpec,
    raw: dict[str, Any],
    inherited: dict[str, Any],
) -> dict[str, Any]:
    edits: dict[str, Any] = {}
    for key, value in raw.items():
        field = _local_key(spec, key)
        if field in edits:
            raise ValueError(f"Duplicate regional override {field!r}.")
        edits[field] = value
    values = spec.parse_overrides(inherited | edits)
    return {key: spec.serialize_value(value) for key, value in values.items()}


def _models(spec: RuntimeDefaultsSpec, raw: object) -> dict[str, dict[str, Any]]:
    definitions = _object(raw, "models")
    if not definitions:
        raise ValueError("Provide at least one named model.")
    resolved: dict[str, dict[str, Any]] = {}
    for name in definitions:
        if not name or name.strip() != name:
            raise ValueError("Model names must be nonempty trimmed strings.")
        chain: dict[str, dict[str, Any]] = {}
        parent: object = name
        while isinstance(parent, str) and parent not in resolved:
            if parent in chain:
                raise ValueError(f"Model inheritance cycle at {parent!r}.")
            if parent not in definitions:
                raise ValueError(f"Unknown model {parent!r}.")
            overrides = _object(definitions[parent], f"model {parent!r}")
            chain[parent] = overrides
            parent = overrides.pop("extends", None)
        if parent is not None and not isinstance(parent, str):
            raise ValueError("extends must name an existing model.")
        inherited = {} if parent is None else resolved[parent]
        for child, edits in reversed(chain.items()):
            inherited = _model_overrides(spec, edits, inherited)
            resolved[child] = inherited
    return resolved


def _validate_rule(rule: object, models: dict[str, Any], *, box: bool = False) -> None:
    allowed = {"model", "learning", "evolution"}
    if box:
        allowed.update(("minimum", "maximum"))
    values = (
        {"model": rule}
        if isinstance(rule, str)
        else _object(rule, "assignment", allowed)
    )
    _object(values.get("learning", {}), "learning", _LEARNING_FIELDS)
    stages = values.get("evolution", [])
    if not isinstance(stages, list) or ("evolution" in values and not stages):
        raise ValueError("evolution must be a nonempty array of stages.")
    references = [values.get("model")]
    for item in cast(list[object], stages):
        stage = _object(item, "evolution stage", _STAGE_FIELDS)
        if "after_batches" not in stage:
            raise ValueError("Each evolution stage requires after_batches.")
        references.append(stage.get("model"))
    for name in references:
        if not isinstance(name, str) or name not in models:
            raise ValueError(f"Unknown model {name!r}.")


def _validate_rules(document: dict[str, Any]) -> None:
    models = document["models"]
    for field in ("core", "default"):
        if field in document:
            _validate_rule(document[field], models)
    for field in ("rings", "shells"):
        for key, rule in _object(document.get(field, {}), field).items():
            if not key.isascii() or not key.isdecimal() or key.startswith("0"):
                raise ValueError(f"{field} keys must be positive integer strings.")
            _validate_rule(rule, models)
    for field in ("boxes", "distribute"):
        rules = document.get(field, [])
        if not isinstance(rules, list) or (field in document and not rules):
            raise ValueError(f"{field} must be a nonempty array.")
        for rule in cast(list[object], rules):
            if field == "boxes":
                _object(rule, "box")
            _validate_rule(rule, models, box=field == "boxes")


def _normalized(spec: RuntimeDefaultsSpec, raw: object) -> dict[str, Any]:
    document = _document(raw)
    document["models"] = _models(spec, document.get("models"))
    _validate_rules(document)
    return document


def normalized_regions(spec: RuntimeDefaultsSpec, raw: object) -> str | None:
    if raw is None or (
        isinstance(raw, str) and raw.strip().lower() in {"", "none", "null"}
    ):
        return None
    return _dump(_normalized(spec, raw))


def regional_keys(raw: object) -> set[str]:
    return {key for model in _document(raw)["models"].values() for key in model}


def bind_region_defaults(
    package: ModelPackage, values: Mapping[str, object]
) -> dict[str, object]:
    base = dict(values)
    if base.pop("cluster_regions") is not None:
        # Regional declarations span multiple runtime option records. Bind
        # each independently, leaving the ordinary record for the backbone.
        regions = RegionalModels.resolve(package, package.default_preset, values)
        if not base.get(
            "cluster_flag", package.runtime_defaults_spec.current_value("CLUSTER_FLAG")
        ):
            raise ValueError("cluster_regions requires cluster_flag=True.")
        for options in regions.edits().values():
            package.bind_runtime_defaults(options)
    return base


def build_region_configuration(
    package: ModelPackage, preset: Any, dataset: type, kwargs: dict[str, Any]
) -> ModelConfig:
    overrides = dict(kwargs.pop("config_overrides"))
    if overrides["cluster_regions"] is None:
        del overrides["cluster_regions"]
        return package.build_configuration(
            preset, dataset, config_overrides=overrides, **kwargs
        )
    return RegionalModels.resolve(package, preset, overrides).build(dataset, kwargs)


def resolved_run_regions(configuration: ModelConfig, normalized: str) -> str:
    """Freeze first-match boxes after this run's preset and search choices."""
    from emperor.neuron import NeuronClusterConfig
    from model_runtime.packages._region_layout import RegionLayout

    grid = getattr(configuration.experiment_config, "encoder_config", None)
    assert isinstance(grid, NeuronClusterConfig)
    document = _document(normalized)
    boxes = RegionLayout.from_grid(grid, document).assignments()
    models = document["models"]
    # A gap protected from an enclosing ring uses the outer model unchanged.
    fallback = "base"
    while fallback in models:
        fallback += "_"
    for box in boxes:
        if "model" not in box:
            models[fallback] = {}
            box["model"] = fallback
    return _dump({"models": models, "boxes": boxes})


@dataclass(frozen=True)
class RegionalModels:
    package: ModelPackage
    preset: Any
    document: dict[str, Any]
    base: dict[str, Any]

    @classmethod
    def resolve(
        cls, package: ModelPackage, preset: Any, overrides: Mapping[str, Any]
    ) -> RegionalModels:
        spec = package.runtime_defaults_spec
        if spec.resolve_key("cluster_regions") is None:
            raise ValueError(f"{package.catalog_key} does not support cluster_regions.")
        base = dict(overrides)
        raw = base.pop("cluster_regions")
        document = _normalized(spec, raw)
        return cls(package, preset, document, base)

    def edits(self) -> dict[str, dict[str, Any]]:
        spec = self.package.runtime_defaults_spec
        preset = self.package.preset_name(self.preset)
        result: dict[str, dict[str, Any]] = {}
        for name, edits in self.document["models"].items():
            parsed = spec.parse_overrides(edits, preset=preset)
            result[name] = self.base | parsed
        return result

    def build(self, dataset: type, kwargs: dict[str, Any]) -> ModelConfig:
        from emperor.neuron import NeuronCluster, NeuronClusterConfig
        from model_runtime.packages._region_layout import RegionLayout

        edits = self.edits()
        outer = self.package.build_configuration(
            self.preset, dataset, config_overrides=self.base, **kwargs
        )
        experiment = outer.experiment_config
        grid = getattr(experiment, "encoder_config", None)
        if not isinstance(grid, NeuronClusterConfig):
            raise ValueError(
                "cluster_regions requires cluster_flag=True on an encoder."
            )
        NeuronCluster.VALIDATOR.validate_initial_grid_dimensions(grid)
        boxes = RegionLayout.from_grid(grid, self.document).assignments()
        nuclei: dict[str, NucleusConfig] = {}
        for name, options in edits.items():
            config = self.package.build_configuration(
                self.preset, dataset, config_overrides=options, **kwargs
            )
            if (
                config.hidden_dim != outer.hidden_dim
                or config.sequence_length != outer.sequence_length
            ):
                raise ValueError(
                    f"Model {name!r} changes the shared encoder interface."
                )
            candidate = getattr(config.experiment_config, "encoder_config", None)
            assert isinstance(candidate, NeuronClusterConfig)
            assert candidate.neuron_config is not None
            nucleus = candidate.neuron_config.nucleus_config
            assert nucleus is not None
            nuclei[name] = nucleus
        assert experiment is not None
        selected = self._apply(grid, boxes, nuclei)
        try:
            NeuronCluster.VALIDATOR.validate_nucleus_regions(selected)
            # Also validate named templates that only serve as inheritance
            # bases or have no assignment in this layout.
            assigned = {box.get("model") for box in boxes}
            assigned.update(
                stage["model"] for box in boxes for stage in box.get("evolution", ())
            )
            for name in sorted(nuclei.keys() - assigned):
                NeuronCluster.VALIDATOR.validate_nucleus_attention(nuclei[name])
        except TypeError as error:
            # Package configuration errors must cross the run/inspection
            # boundary as invalid values, including incorrectly typed JSON.
            raise ValueError(str(error)) from error
        return replace(
            outer, experiment_config=replace(experiment, encoder_config=selected)
        )

    @staticmethod
    def _apply(
        grid: NeuronClusterConfig,
        boxes: list[dict[str, Any]],
        nuclei: dict[str, NucleusConfig],
    ) -> NeuronClusterConfig:
        from emperor.neuron import NeuronRegionConfig

        assert grid.neuron_config is not None
        fallback = grid.neuron_config.nucleus_config
        assert fallback is not None
        regions: list[NeuronRegionConfig] = []
        for box in boxes:
            model = box.get("model")
            settings = dict(box.get("learning", {}))
            if "evolution" in box:
                from emperor.neuron import NeuronEvolutionStage

                settings["evolution_stages"] = tuple(
                    NeuronEvolutionStage(
                        nucleus_config=nuclei[stage["model"]],
                        **{
                            key: value for key, value in stage.items() if key != "model"
                        },
                    )
                    for stage in box["evolution"]
                )
            regions.append(
                NeuronRegionConfig(
                    minimum=box["minimum"],
                    maximum=box["maximum"],
                    nucleus_config=nuclei[model] if model is not None else fallback,
                    **settings,
                )
            )
        return replace(grid, nucleus_regions=tuple(regions))
