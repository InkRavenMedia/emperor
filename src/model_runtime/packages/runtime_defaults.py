from __future__ import annotations

import inspect
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast

from emperor.config import ConfigBase
from model_runtime.packages._cluster_regions import normalized_regions, regional_keys
from model_runtime.packages._gate_fields import gate_setting, validate_gate_edits
from model_runtime.packages._routing_fields import UNIQUE_ROUTING_FIELDS
from model_runtime.packages.annotations import annotation_is_nullable
from model_runtime.packages.configuration import (
    abstract_config_class_error,
    config_key_to_model_param,
    legacy_outer_product_option,
    normalize_key,
    parse_config_value,
    serialize_config_value,
)
from model_runtime.packages.runtime_values import (
    validate_runtime_default_value_types,
)

if TYPE_CHECKING:
    from model_runtime.packages.definition import ModelPackage
    from model_runtime.packages.inspection_limits import InspectionConstructionLimits
    from model_runtime.packages.presets import PresetLock


class RuntimeDefaultsError(Exception):
    pass


def _package_error(package: ModelPackage, exc: Exception) -> RuntimeDefaultsError:
    return RuntimeDefaultsError(
        f"Failed to import model package '{package.catalog_key}': {exc}"
    )


def _snapshot_preset_lock(lock: object) -> PresetLock:
    from model_runtime.packages.presets import PresetLock

    value = getattr(lock, "value", None)
    reason = cast(str, getattr(lock, "reason", ""))
    return PresetLock(value=value, reason=reason)


@dataclass(frozen=True, slots=True)
class RuntimeDefaultsSpec:
    package: ModelPackage
    _config_module: ModuleType = dataclass_field(repr=False)
    _search_space_module: ModuleType = dataclass_field(repr=False)
    supported_keys: tuple[str, ...]
    keys_by_normalized_name: Mapping[str, str]
    annotations: Mapping[str, Any]
    search_annotations: Mapping[str, Any]
    configuration_metadata: Mapping[str, Mapping[str, Any]]
    search_metadata: Mapping[str, Mapping[str, Any]]
    search_values: Mapping[str, tuple[Any, ...]]
    skipped_schema_keys: frozenset[str]
    inspection_limits: InspectionConstructionLimits

    def resolve_key(self, key: str) -> str | None:
        return self.keys_by_normalized_name.get(normalize_key(key))

    def _reject_legacy_matrix_bias_override(self, key: str, value: Any) -> None:
        if value is None or (
            isinstance(value, str) and value.strip().lower() in ("", "none")
        ):
            return
        normalized = normalize_key(key)
        for suffix in (
            "bias_mixture_top_k",
            "bias_mixture_normalize_probabilities_flag",
        ):
            if (
                normalized.endswith(suffix)
                and self.resolve_key(
                    normalized.removesuffix(suffix) + "bias_mixture_num_experts"
                )
                is not None
            ):
                raise RuntimeDefaultsError(
                    f"Legacy adaptive matrix bias override {key!r} is incompatible "
                    "with dense routing. Configure the bank size and scorer stack."
                )

    def model_parameter(self, config_key: str) -> str:
        return config_key_to_model_param(config_key)

    def current_value(self, config_key: str) -> Any:
        return getattr(self._config_module, config_key, None)

    def current_value_or(self, config_key: str, default: Any) -> Any:
        return getattr(self._config_module, config_key, default)

    def has_current_value(self, config_key: str) -> bool:
        return hasattr(self._config_module, config_key)

    def default_items(self) -> tuple[tuple[str, Any], ...]:
        return tuple(
            (key, value)
            for key, value in vars(self._config_module).items()
            if key in self.supported_keys
        )

    def items_with_prefix(self, prefix: str) -> Iterator[tuple[str, Any]]:
        for key, value in vars(self._config_module).items():
            if key.startswith(prefix):
                yield key, value

    def configuration_values(self) -> Iterator[Any]:
        yield from vars(self._config_module).values()

    def search_source_value(self, search_key: str) -> Any:
        return getattr(self._search_space_module, search_key, None)

    def has_search_value(self, search_key: str) -> bool:
        return hasattr(self._search_space_module, search_key)

    def configuration_applicability(self) -> object:
        return getattr(self._config_module, "CONFIG_FIELD_APPLICABILITY", {})

    def validate_run_conditions(
        self, preset: str, canonical: Mapping[str, Any]
    ) -> None:
        """Check opt-in conditions after combining fixed and searched values."""
        required: set[str] = getattr(
            self._config_module, "_REQUIRE_FIELD_APPLICABILITY", set()
        )
        supplied = required.intersection(canonical)
        if not supplied:
            return
        conditions = cast(
            Mapping[str, Mapping[str, tuple[Any, ...]]],
            self.configuration_applicability(),
        )
        locks = self.preset_locks(preset)
        for field in sorted(supplied):
            if self._parse_override_value(field, field, canonical[field]) is None:
                continue
            for key, choices in conditions[field].items():
                lock = locks.get(self.model_parameter(key))
                value = lock.value if lock else self.current_value(key)
                if key in canonical:
                    value = self._parse_override_value(key, key, canonical[key])
                if value not in choices:
                    allowed = " or ".join(str(self.serialize_value(v)) for v in choices)
                    raise RuntimeDefaultsError(f"{field} requires {key}={allowed}.")

    def ordered_configuration_keys(self) -> tuple[str, ...]:
        visible_keys = [
            key for key in self.supported_keys if key not in self.skipped_schema_keys
        ]
        visible_keys.sort(
            key=lambda key: tuple(
                self.configuration_metadata.get(key, {}).get("sortKey", [10**9])
            )
        )
        return (
            *visible_keys,
            *(key for key in self.supported_keys if key in self.skipped_schema_keys),
        )

    def ordered_search_items(
        self, *, include_explicit: bool = False
    ) -> tuple[tuple[str, tuple[Any, ...]], ...]:
        def order(key: str) -> tuple[int, ...]:
            entry = self.search_metadata.get(key, {})
            if "line" in entry:
                return (int(entry["line"]),)
            return tuple(entry.get("sortKey", [10**9]))

        ordered_keys = sorted(
            self.search_values,
            key=order,
        )
        items = tuple((key, self.search_values[key]) for key in ordered_keys)
        if not include_explicit:
            return items
        axes = self.current_value_or("_EXPLICIT_SEARCH_AXES", {})
        return items + tuple(
            (f"SEARCH_SPACE_{key}", values)
            for key, values in axes.items()
            if key in self.supported_keys
        )

    def accepts_none(self, config_key: str) -> bool:
        current_value = self.current_value(config_key)
        if current_value is None:
            return True
        if isinstance(current_value, list) and any(
            value is None for value in cast(list[Any], current_value)
        ):
            return True
        return annotation_is_nullable(self.annotations.get(config_key))

    def validate_typed_values(self, values: Mapping[str, object]) -> None:
        validate_runtime_default_value_types(
            values,
            package="models." + self.package.catalog_key.replace("/", "."),
            config_module=self._config_module,
        )

    def parse_value(self, config_key: str, raw_value: Any) -> Any:
        if config_key == "CLUSTER_REGIONS":
            return normalized_regions(self, raw_value)
        if raw_value is None:
            value = "None" if self.accepts_none(config_key) else ""
        elif isinstance(raw_value, Mapping):
            # InspectionRequest freezes JSON dictionaries into mapping proxies.
            value = json.dumps(raw_value, default=dict, allow_nan=False)
        else:
            value = (
                str(self.serialize_value(raw_value))
                if isinstance(raw_value, ConfigBase) or inspect.isclass(raw_value)
                else str(raw_value)
            )
            if value == "" and self.accepts_none(config_key):
                value = "None"
        return parse_config_value(self._config_module, config_key, value)

    def parse_search_value(
        self,
        config_key: str,
        raw_value: Any,
        *,
        search_key: str | None = None,
    ) -> Any:
        if raw_value is None:
            return None
        value = str(self.serialize_value(raw_value))
        if search_key is not None and self.has_search_value(search_key):
            return parse_config_value(self._search_space_module, search_key, value)
        return parse_config_value(self._config_module, config_key, value)

    def parse_search_key_value(self, search_key: str, raw_value: Any) -> Any:
        key = search_key.removeprefix("SEARCH_SPACE_")
        return self.parse_search_value(key, raw_value, search_key=search_key)

    def serialize_value(self, value: Any) -> Any:
        return serialize_config_value(value)

    def maximum_for(self, config_key: str) -> int | float | None:
        return self.inspection_limits.maximum_for(config_key)

    def resolve_preset_locks(
        self,
        preset_name: str | None,
    ) -> tuple[Any | None, dict[str, PresetLock]]:
        if preset_name is None:
            return None, {}
        try:
            preset = self.package.resolve_preset(preset_name)
        except ValueError as exc:
            raise RuntimeDefaultsError(str(exc)) from exc
        except Exception as exc:
            raise _package_error(self.package, exc) from exc
        return preset, self.locks_for_preset(preset, label=preset_name)

    def locks_for_preset(
        self,
        preset: Any,
        *,
        label: str | None = None,
    ) -> dict[str, PresetLock]:
        preset_label = label or getattr(preset, "name", str(preset))
        try:
            locks = self.package.preset_locks(preset)
        except Exception as exc:
            raise _package_error(self.package, exc) from exc

        canonical: dict[str, PresetLock] = {}
        source_fields: dict[str, str] = {}
        for field, raw_lock in locks.items():
            model_param = self.model_parameter(field)
            lock = _snapshot_preset_lock(raw_lock)
            if model_param in canonical:
                previous_value = self.serialize_value(canonical[model_param].value)
                value = self.serialize_value(lock.value)
                if previous_value != value:
                    raise RuntimeDefaultsError(
                        f"Preset '{preset_label}' for model "
                        f"'{self.package.catalog_key}' defines conflicting locks for "
                        f"Runtime Defaults parameter '{model_param}' through "
                        f"'{source_fields[model_param]}' and '{field}'."
                    )
                continue
            canonical[model_param] = lock
            source_fields[model_param] = field
        return canonical

    def preset_locks(self, preset_name: str | None) -> dict[str, PresetLock]:
        return self.resolve_preset_locks(preset_name)[1]

    def _migrate_legacy_outer_product_options(
        self, overrides: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        raw_keys_by_config_key = {self.resolve_key(key): key for key in overrides}
        replacements: dict[str, Any] = {}
        for raw_key, value in overrides.items():
            if not isinstance(value, str):
                continue
            option = legacy_outer_product_option(value.strip())
            key = self.resolve_key(raw_key)
            if option is None or key is None or not key.endswith("WEIGHT_OPTION"):
                continue
            flag_key = self.resolve_key(
                key.removesuffix("_OPTION") + "_SHARE_GENERATOR_FLAG"
            )
            if flag_key is None:
                continue
            replacements[raw_key], flag = option
            if (
                raw_keys_by_config_key[key] == raw_key
                and flag_key not in raw_keys_by_config_key
            ):
                replacements[flag_key] = flag
        return {**overrides, **replacements} if replacements else overrides

    def _migrate_legacy_factor_sources(
        self, overrides: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        legacy_keys: set[str] = set()
        sources_by_key: dict[str, dict[str, Any]] = {}
        for raw_key, value in overrides.items():
            prefix, marker, field = normalize_key(raw_key).rpartition("weight_")
            if not marker or field not in (
                "input_factor_source",
                "output_factor_source",
            ):
                continue
            key = self.resolve_key(prefix + "weight_factor_source")
            if key is None:
                continue
            legacy_keys.add(raw_key)
            sources_by_key.setdefault(key, {})[field] = self._parse_override_value(
                key, raw_key, value.strip() if isinstance(value, str) else value
            )
        if not legacy_keys:
            return overrides

        remaining = {
            key: value for key, value in overrides.items() if key not in legacy_keys
        }
        modern = {
            self.resolve_key(key): (key, value) for key, value in remaining.items()
        }
        for key, sources in sources_by_key.items():
            input_source = sources.get("input_factor_source")
            output_source = sources.get("output_factor_source")
            default_source = None
            if key == "WEIGHT_FACTOR_SOURCE":
                default_source = self.parse_value(key, "GENERATED")
            input_source = default_source if input_source is None else input_source
            output_source = default_source if output_source is None else output_source
            if input_source != output_source or (
                default_source is None and len(sources) < 2
            ):
                raise RuntimeDefaultsError(
                    f"Legacy factor sources for {key} are mixed or incomplete. "
                    f"Remove the per-factor overrides and set {key} to "
                    "GENERATED or SHARED_PARAMETER."
                )
            if key in modern:
                raw_key, value = modern[key]
                modern_source = self._parse_override_value(key, raw_key, value)
                if modern_source is None:
                    modern_source = default_source
                if modern_source != input_source:
                    raise RuntimeDefaultsError(
                        f"Legacy factor sources disagree with {key}. "
                        f"Remove the per-factor overrides and set {key} to the desired source."
                    )
            else:
                remaining[key] = self.serialize_value(input_source)
        return remaining

    def _migrate_legacy_overrides(
        self, overrides: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        overrides = self._migrate_legacy_outer_product_options(overrides)
        return self._migrate_legacy_factor_sources(overrides)

    @staticmethod
    def is_feedback_key(key: str) -> bool:
        normalized = normalize_key(key)
        return normalized in {
            "feedback_option",
            "update_option",
        } or normalized.startswith("local_learning_")

    is_gate_setting = staticmethod(gate_setting)

    @staticmethod
    def is_supervision_key(key: str) -> bool:
        return "_supervision_" in normalize_key(key)

    @classmethod
    def requires_unique_override(cls, key: str) -> bool:
        normalized = normalize_key(key)
        return (
            cls.is_feedback_key(key)
            or cls.is_gate_setting(key)
            or cls.is_supervision_key(key)
            or normalized.startswith(UNIQUE_ROUTING_FIELDS)
            or normalized.endswith(
                (
                    "halting_option",
                    "ponder_cost_weight",
                    "recurrent_high_block_config",
                    "recurrent_low_block_config",
                )
            )
        )

    def _resolved_overrides(
        self, overrides: Mapping[str, Any], *, ignore_unknown: bool = False
    ) -> Iterator[tuple[str, str, Any]]:
        unique_keys: set[str] = set()
        for raw_key, value in overrides.items():
            config_key = self.resolve_key(raw_key)
            strict = self.requires_unique_override(raw_key)
            if config_key is None:
                self._reject_legacy_matrix_bias_override(raw_key, value)
                if ignore_unknown and not strict:
                    continue
                raise RuntimeDefaultsError(f"Unknown override '{raw_key}'.")
            if strict:
                if config_key in unique_keys:
                    raise RuntimeDefaultsError(f"Duplicate override '{config_key}'.")
                unique_keys.add(config_key)
            yield raw_key, config_key, value

    def canonicalize_overrides(
        self,
        overrides: Mapping[str, Any] | None,
        *,
        ignore_unknown: bool = False,
    ) -> dict[str, Any]:
        if not overrides:
            return {}
        return {
            key: self._parse_override_value(key, key, value)
            if key == "CLUSTER_REGIONS"
            else value
            for _, key, value in self._resolved_overrides(
                self._migrate_legacy_overrides(overrides), ignore_unknown=ignore_unknown
            )
        }

    def parse_overrides(
        self,
        overrides: Mapping[str, Any] | None,
        *,
        preset: str | None = None,
        ignore_unknown: bool = False,
    ) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        if overrides:
            for raw_key, config_key, raw_value in self._resolved_overrides(
                self._migrate_legacy_overrides(overrides), ignore_unknown=ignore_unknown
            ):
                parsed[self.model_parameter(config_key)] = self._parse_override_value(
                    config_key,
                    raw_key,
                    raw_value,
                )
        self._ensure_typed_override_values(parsed)
        if preset is not None:
            self.reject_locked_overrides(preset, parsed)
        return parsed

    def _parse_override_value(
        self,
        config_key: str,
        raw_key: str,
        raw_value: Any,
    ) -> Any:
        try:
            parsed_value = self.parse_value(config_key, raw_value)
            if isinstance(parsed_value, type):
                abstract_error = abstract_config_class_error(parsed_value)
                if abstract_error is not None:
                    raise ValueError(abstract_error)
            return parsed_value
        except RuntimeDefaultsError:
            raise
        except Exception as exc:
            raise RuntimeDefaultsError(
                f"Invalid value for override '{raw_key}': {raw_value!r}. {exc}"
            ) from exc

    def _ensure_typed_override_values(
        self,
        overrides: Mapping[str, object],
    ) -> None:
        try:
            self.validate_typed_values(overrides)
            validate_gate_edits(self._config_module, overrides)
        except (TypeError, ValueError) as exc:
            raise RuntimeDefaultsError(str(exc)) from exc

    def validate_typed_overrides(
        self,
        overrides: Mapping[str, Any] | None,
        *,
        preset: str | None = None,
    ) -> dict[str, Any]:
        canonical = {
            self.model_parameter(key): value
            for _, key, value in self._resolved_overrides(overrides or {})
        }
        self._ensure_typed_override_values(canonical)
        if preset is not None:
            self.reject_locked_overrides(preset, canonical)
        return canonical

    def serialize_overrides(
        self,
        overrides: Mapping[str, Any] | None,
        *,
        ignore_unknown: bool = False,
    ) -> dict[str, Any]:
        canonical = self.canonicalize_overrides(
            overrides,
            ignore_unknown=ignore_unknown,
        )
        serialized: dict[str, Any] = {}
        for config_key, raw_value in canonical.items():
            try:
                parsed = self.parse_value(config_key, raw_value)
            except RuntimeDefaultsError:
                raise
            except Exception as exc:
                raise RuntimeDefaultsError(
                    f"Invalid value for override '{config_key}': {raw_value!r}. {exc}"
                ) from exc
            serialized[config_key] = self.serialize_value(parsed)
        return serialized

    def reject_locked_overrides(
        self,
        preset_name: str,
        parsed_overrides: Mapping[str, Any] | None,
    ) -> None:
        locks = self.preset_locks(preset_name)
        keys = set(parsed_overrides or {})
        if parsed_overrides and parsed_overrides.get("cluster_regions") is not None:
            keys.update(regional_keys(parsed_overrides["cluster_regions"]))
        locked_keys = sorted(keys & set(locks))
        if not locked_keys:
            return
        details = ", ".join(f"{key} ({locks[key].reason})" for key in locked_keys)
        raise RuntimeDefaultsError(
            f"Preset '{preset_name}' does not allow overriding locked fields: {details}"
        )

    def reject_conflicting_locked_overrides(
        self,
        preset_name: str,
        parsed_overrides: Mapping[str, Any],
    ) -> None:
        locks = self.preset_locks(preset_name)
        conflicts = sorted(
            key
            for key, value in parsed_overrides.items()
            if key in locks and value != locks[key].value
        )
        if not conflicts:
            return
        details = ", ".join(f"{key} ({locks[key].reason})" for key in conflicts)
        raise RuntimeDefaultsError(
            f"Preset '{preset_name}' does not allow overriding locked fields: {details}"
        )


def runtime_defaults_spec_for_package(package: ModelPackage) -> RuntimeDefaultsSpec:
    try:
        metadata = package.metadata
    except ValueError as exc:
        raise RuntimeDefaultsError(str(exc)) from exc
    except Exception as exc:
        raise _package_error(package, exc) from exc
    return metadata.compile_runtime_defaults_spec(
        package,
        package.inspection_construction_limits,
    )


__all__ = [
    "RuntimeDefaultsError",
    "RuntimeDefaultsSpec",
]
