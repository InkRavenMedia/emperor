from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from model_runtime.inspection import (
    ConfigurationField,
    ConfigurationSchema,
    InspectionRequest,
)
from model_runtime.packages import normalize_key

from emperor_workbench.config_snapshots._errors import ConfigSnapshotFailure
from emperor_workbench.failures import FailureKind
from emperor_workbench.model_packages import (
    ModelPackageCatalog,
    ModelPackageFailure,
)

_OUTER_PRODUCT_WEIGHT_OPTION = "OuterProductDynamicWeightConfig"
_LEGACY_WEIGHT_SHARING = {
    "SingleModelDynamicWeightConfig": "true",
    "DualModelDynamicWeightConfig": "false",
}


def configuration_schema(
    model_packages: ModelPackageCatalog,
    model: str,
    preset: str | None = None,
) -> ConfigurationSchema:
    try:
        return model_packages.select(model).configuration(preset)
    except ModelPackageFailure as exc:
        raise ConfigSnapshotFailure(exc.detail, kind=exc.kind) from exc


def validate_config_snapshot(
    model_packages: ModelPackageCatalog,
    model: str,
    preset: str,
    entries: list[dict[str, str]],
) -> None:
    overrides = {entry["key"]: entry["value"] for entry in entries}
    try:
        model_packages.select(model).validate(
            InspectionRequest(preset=preset, overrides=overrides)
        )
    except ModelPackageFailure as exc:
        if exc.kind != FailureKind.INVALID:
            raise ConfigSnapshotFailure(exc.detail, kind=exc.kind) from exc
        cause = exc.__cause__
        detail_source = cause if isinstance(cause, Exception) else exc
        raise ConfigSnapshotFailure(
            "Invalid config snapshot overrides: "
            f"{_snapshot_config_error_detail(detail_source)}"
        ) from exc


def validated_overrides(
    model_packages: ModelPackageCatalog,
    *,
    model: str,
    preset: str,
    overrides: Mapping[str, str],
) -> dict[str, str]:
    fields = configuration_schema(model_packages, model, preset).fields
    entries, locked_fields = _override_entries(fields, overrides)
    if locked_fields:
        locked_names = ", ".join(_field_label(field) for field in locked_fields[:3])
        raise ConfigSnapshotFailure(
            f"Snapshots cannot include preset-locked fields: {locked_names}."
        )
    if not entries:
        raise ConfigSnapshotFailure(
            "Change at least one non-default field before adding a snapshot."
        )
    validate_config_snapshot(model_packages, model, preset, entries)
    return _serialized_override_values(model_packages, model, fields, entries)


def _serialized_override_values(
    model_packages: ModelPackageCatalog,
    model: str,
    fields: tuple[ConfigurationField, ...],
    entries: list[dict[str, str]],
) -> dict[str, str]:
    overrides = {entry["key"]: entry["value"] for entry in entries}
    try:
        serialized = model_packages.select(model).serialize_overrides(overrides)
    except ModelPackageFailure as exc:
        if exc.kind != FailureKind.INVALID:
            raise ConfigSnapshotFailure(exc.detail, kind=exc.kind) from exc
        raise ConfigSnapshotFailure(
            f"Invalid config snapshot overrides: {_snapshot_config_error_detail(exc)}"
        ) from exc

    fields_by_key = {field.key: field for field in fields}
    canonical: dict[str, str] = {}
    for entry in entries:
        key = entry["key"]
        if key not in serialized:
            raise ConfigSnapshotFailure(
                "Invalid config snapshot overrides: the project Adapter omitted "
                f"the validated field {key!r}."
            )
        field = fields_by_key[key]
        normalized = _normalize_value_for_field(field, serialized[key])
        canonical[key] = "" if field.nullable and normalized == "null" else normalized
    return canonical


def canonical_overrides(
    model_packages: ModelPackageCatalog,
    *,
    model: str,
    preset: str,
    overrides: Mapping[str, str],
) -> dict[str, str]:
    fields = configuration_schema(model_packages, model, preset).fields
    return _canonical_override_values(fields, overrides)


def _snapshot_config_error_detail(exc: Exception) -> str:
    message = str(exc)
    remote_cause_detail = getattr(exc, "remote_cause_detail", None)
    if message.startswith("Failed to build preset") and isinstance(
        remote_cause_detail, str
    ):
        return remote_cause_detail
    cause = exc.__cause__
    if (
        message.startswith("Failed to build preset")
        and cause is not None
        and str(cause)
    ):
        return str(cause)
    return message or type(exc).__name__


def _override_entries(
    fields: tuple[ConfigurationField, ...],
    overrides: Mapping[str, str],
) -> tuple[list[dict[str, str]], list[ConfigurationField]]:
    entries: list[dict[str, str]] = []
    locked_fields: list[ConfigurationField] = []
    canonical = _canonical_override_values(fields, overrides)
    for config_field in fields:
        if config_field.key not in canonical:
            continue
        if config_field.locked:
            locked_fields.append(config_field)
        normalized = _normalize_value_for_field(
            config_field,
            canonical.get(config_field.key, ""),
        )
        # A scoped normalization value can inherit a method when omitted.
        scoped_normalization = config_field.nullable and normalize_key(
            config_field.key
        ).endswith("_weight_normalization_option")
        if (
            normalized == _default_value_for_field(config_field)
            and not scoped_normalization
        ):
            continue
        value = "" if config_field.nullable and normalized == "null" else normalized
        entries.append({"key": config_field.key, "value": value})
    return entries, locked_fields


def _canonical_override_values(
    fields: tuple[ConfigurationField, ...],
    overrides: Mapping[str, str],
) -> dict[str, str]:
    fields_by_key = {normalize_key(field.key): field for field in fields}
    canonical: dict[str, str] = {}
    for raw_key, raw_value in overrides.items():
        field = fields_by_key.get(normalize_key(str(raw_key)))
        if field is None:
            continue
        normalized = _normalize_value_for_field(field, raw_value)
        canonical[field.key] = (
            "" if field.nullable and normalized == "null" else normalized
        )

    for field_key, value in tuple(canonical.items()):
        sharing = _LEGACY_WEIGHT_SHARING.get(value)
        if sharing is None:
            continue
        key = normalize_key(field_key)
        if not key.endswith("weight_option"):
            continue
        share_key = f"{key.removesuffix('_option')}_share_generator_flag"
        share_field = fields_by_key.get(share_key)
        if (
            share_field is not None
            and _OUTER_PRODUCT_WEIGHT_OPTION in fields_by_key[key].choices
        ):
            canonical[field_key] = _OUTER_PRODUCT_WEIGHT_OPTION
            canonical.setdefault(share_field.key, sharing)
    return canonical


def _default_value_for_field(field: ConfigurationField) -> str:
    return _normalize_value_for_field(field, field.default)


def _normalize_value_for_field(field: ConfigurationField, value: Any) -> str:
    raw_value = "" if value is None else str(value).strip()
    if field.nullable and raw_value == "":
        return "null"
    if field.value_type == "bool" and raw_value.lower() in ("true", "false"):
        return raw_value.lower()
    if field.value_type in ("int", "float"):
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            pass
        else:
            if field.value_type == "int" and number.is_integer():
                return str(int(number))
            if field.value_type == "float":
                return str(int(number)) if number.is_integer() else str(number)
    return raw_value


def _field_label(field: ConfigurationField) -> str:
    return field.key.lower().replace("_", " ")


__all__ = [
    "canonical_overrides",
    "configuration_schema",
    "validate_config_snapshot",
    "validated_overrides",
]
