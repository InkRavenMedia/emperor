from __future__ import annotations

import argparse
import inspect
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from model_runtime.inspection.field_descriptions import config_field_description
from model_runtime.packages import (
    ModelPackage,
    RuntimeDefaultsError,
)
from model_runtime.packages import (
    canonical_config_key as _canonical_config_key,
)
from model_runtime.packages import (
    config_key_to_flag as _config_key_to_flag,
)
from model_runtime.packages import (
    config_key_to_model_param as _config_key_to_model_param,
)
from model_runtime.packages import (
    dataset_cli_name as _dataset_cli_name,
)
from model_runtime.packages import (
    normalize_key as _normalize_key,
)
from model_runtime.packages import (
    search_key_to_config_key as _search_key_to_config_key,
)
from models.catalog import model_package

if TYPE_CHECKING:
    from model_runtime.packages import RuntimeDefaultsSpec


def _display_config_default(value: Any) -> str:
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if inspect.isclass(value):
        return value.__name__
    if isinstance(value, str):
        return repr(value)
    return str(value)


def parse_search_set(
    package: ModelPackage,
    raw_value: str,
) -> tuple[str, list[Any]]:
    if not isinstance(package, ModelPackage):
        raise TypeError("Search parsing requires a selected ModelPackage.")
    if "=" not in raw_value:
        raise argparse.ArgumentTypeError(
            "--search-set values must use KEY=v1,v2 syntax"
        )
    raw_key, raw_values = raw_value.split("=", 1)
    raw_config_key = _normalize_key(raw_key).upper()
    if not raw_config_key:
        raise argparse.ArgumentTypeError("--search-set key cannot be empty")
    values = [value.strip() for value in raw_values.split(",") if value.strip()]
    if not values:
        raise argparse.ArgumentTypeError("--search-set requires at least one value")

    runtime_defaults = package.runtime_defaults_spec
    config_key = _canonical_config_key(raw_key)
    if config_key == "CLUSTER_REGIONS":
        raise argparse.ArgumentTypeError("Use a fixed cluster regions document.")
    supported_keys = set(runtime_defaults.supported_keys)
    search_key = _search_key_to_config_key(config_key)
    if (
        not runtime_defaults.has_search_value(search_key)
        and config_key not in supported_keys
    ):
        raise argparse.ArgumentTypeError(f"unknown Runtime Defaults key '{raw_key}'")
    selected_search_key = (
        search_key if runtime_defaults.has_search_value(search_key) else None
    )
    return _config_key_to_model_param(config_key), [
        runtime_defaults.parse_search_value(
            config_key,
            value,
            search_key=selected_search_key,
        )
        for value in values
    ]


def _is_route_model_control(key: str) -> bool:
    return _normalize_key(key).startswith(
        (
            "recurrent_halting_",
            "cluster_halting_",
            "residual_query_",
            "cluster_residual_query_",
        )
    )


class _SingleOverride(argparse.Action):
    @staticmethod
    def applies(defaults: RuntimeDefaultsSpec, key: str) -> bool:
        return (
            _is_route_model_control(key)
            or _normalize_key(key) == "cluster_regions"
            or defaults.is_supervision_key(key)
            or defaults.is_feedback_key(key)
            or defaults.is_gate_setting(key)
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "may only be supplied once")
        setattr(namespace, self.dest, values)


def _read_regions(defaults: RuntimeDefaultsSpec, value: str, *, file: bool) -> str:
    # File access is strictly local to this CLI flag. Workbench and replay
    # accept the JSON itself, never a path that would be opened by a worker.
    try:
        content = Path(value).read_text(encoding="utf-8") if file else value
        document = defaults.parse_value("CLUSTER_REGIONS", content)
    except (OSError, TypeError, ValueError, RuntimeDefaultsError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if file and document is None:
        raise argparse.ArgumentTypeError("Expected a JSON regions object.")
    return document if document is not None else "null"


def add_config_override_arguments(
    parser: argparse.ArgumentParser,
    package: ModelPackage,
    *,
    include_search: bool = True,
) -> dict[str, str]:
    if not isinstance(package, ModelPackage):
        raise TypeError("CLI overrides require a selected ModelPackage.")
    dest_to_key: dict[str, str] = {}
    defaults = package.runtime_defaults_spec
    for key in defaults.supported_keys:
        dest = f"override_{key.lower()}"
        if key == "CLUSTER_REGIONS":
            parser.add_argument(
                "--cluster-regions-file",
                action=_SingleOverride,
                type=partial(_read_regions, defaults, file=True),
                dest=dest,
                metavar="PATH",
                help="Read the cluster regions JSON document once from PATH.",
            )
            parser.add_argument(
                "--cluster-regions",
                action=_SingleOverride,
                type=partial(_read_regions, defaults, file=False),
                dest=dest,
                metavar="JSON",
                help="Supply named models and placements as an inline JSON object.",
            )
            dest_to_key[dest] = key
            continue
        is_decay_control = key.endswith(
            ("_DECAY_OPTION", "_DECAY_RATE", "_DECAY_WARMUP_BATCHES")
        )
        role = _is_route_model_control(key)
        supervision = defaults.is_supervision_key(key)
        if role:
            section = "Routing and recurrence"
        elif supervision:
            section = "Supervision"
        elif is_decay_control:
            section = "Adaptive Decay"
        else:
            section = "Sequence Expansion"
        parser.add_argument(
            _config_key_to_flag(key),
            action=_SingleOverride
            if _SingleOverride.applies(defaults, key)
            else "store",
            dest=dest,
            default=None,
            metavar="VALUE",
            help=(
                config_field_description(
                    key,
                    section=section,
                    kind="unknown",
                    nullable=package.runtime_defaults_spec.current_value(key) is None,
                    default=package.runtime_defaults_spec.current_value(key),
                )
                if role
                or supervision
                or is_decay_control
                or "SEQUENCE_EXPANSION_" in key
                or key.endswith("GATE_COMPOSITION_OPTION")
                else argparse.SUPPRESS
            ),
        )
        dest_to_key[dest] = key
    if include_search:
        parser.add_argument(
            "--search-set",
            action="append",
            default=[],
            metavar="KEY=v1,v2",
            help="Replace one canonical search axis for grid or random search.",
        )
    return dest_to_key


def extract_config_overrides(
    args: argparse.Namespace,
    package: ModelPackage,
    dest_to_key: dict[str, str],
) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    if not isinstance(package, ModelPackage):
        raise TypeError("CLI overrides require a selected ModelPackage.")
    runtime_defaults = package.runtime_defaults_spec
    raw_overrides = {
        key: value
        for dest, key in dest_to_key.items()
        if (value := getattr(args, dest, None)) is not None
    }
    overrides = {
        _config_key_to_model_param(key): runtime_defaults.parse_value(key, value)
        for key, value in runtime_defaults.canonicalize_overrides(raw_overrides).items()
    }

    search_overrides: dict[str, list[Any]] = {}
    for raw_search_set in getattr(args, "search_set", []) or []:
        key, values = parse_search_set(package, raw_search_set)
        if key in search_overrides and _SingleOverride.applies(runtime_defaults, key):
            raise ValueError(f"Duplicate search axis '{key}'.")
        search_overrides[key] = values

    duplicates = set(overrides) & set(search_overrides)
    if duplicates:
        raise ValueError(
            "Parameters cannot be set both as fixed overrides and search axes: "
            f"{sorted(duplicates)}"
        )
    return overrides, search_overrides


def _selected_package(catalog_key: str) -> ModelPackage:
    package = model_package(catalog_key)
    if package is None:
        raise SystemExit(f"Unknown Model Package: {catalog_key}")
    return package


def _display_model_selector(package: ModelPackage) -> str:
    identity = package.identity
    return f"--model-type {identity.model_type} --model {identity.model}"


def print_config_options(catalog_key: str) -> None:
    package = _selected_package(catalog_key)
    runtime_defaults = package.runtime_defaults_spec
    print(f"Runtime Defaults for {_display_model_selector(package)}:")
    for key in runtime_defaults.supported_keys:
        if key == "CLUSTER_REGIONS":
            print(f"  {'--cluster-regions-file PATH':45} Read a regions JSON file")
        print(
            f"  {_config_key_to_flag(key):45} "
            f"{_display_config_default(runtime_defaults.current_value(key))}"
        )

    search_items = {
        key: list(values)
        for key, values in runtime_defaults.ordered_search_items(include_explicit=True)
    }
    if search_items:
        print("")
        print("Search axes:")
        for key in sorted(search_items):
            print(f"  {key.lower():45} {_display_config_default(search_items[key])}")


def print_preset_options(catalog_key: str) -> None:
    package = _selected_package(catalog_key)
    print(f"Available presets for {_display_model_selector(package)}:")
    for preset in package.preset_type:
        description = package.preset_description(preset)
        suffix = f"  --  {description}" if description else ""
        print(f"  {package.preset_name(preset)}{suffix}")


def dataset_option_names(catalog_key: str) -> list[str]:
    package = _selected_package(catalog_key)
    seen: set[str] = set()
    names: list[str] = []
    for task, datasets in package.dataset_metadata.items():
        if task.uses_image_bundle:
            continue
        for dataset in datasets:
            name = _dataset_cli_name(dataset)
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def monitor_option_names(catalog_key: str) -> list[str]:
    package = _selected_package(catalog_key)
    return [option.name for option in package.monitor_options()]


def print_dataset_options(catalog_key: str) -> None:
    for name in dataset_option_names(catalog_key):
        print(name)


def print_monitor_options(catalog_key: str) -> None:
    for name in monitor_option_names(catalog_key):
        print(name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print canonical Model Package metadata."
    )
    parser.add_argument("catalog_key", help="Canonical <modelType>/<model> identity.")
    list_group = parser.add_mutually_exclusive_group()
    list_group.add_argument("--presets", action="store_true")
    list_group.add_argument("--datasets", action="store_true")
    list_group.add_argument("--monitors", action="store_true")
    args = parser.parse_args()
    if args.presets:
        print_preset_options(args.catalog_key)
    elif args.datasets:
        print_dataset_options(args.catalog_key)
    elif args.monitors:
        print_monitor_options(args.catalog_key)
    else:
        print_config_options(args.catalog_key)


if __name__ == "__main__":
    main()


__all__ = [
    "add_config_override_arguments",
    "dataset_option_names",
    "extract_config_overrides",
    "monitor_option_names",
    "parse_search_set",
    "print_config_options",
    "print_dataset_options",
    "print_monitor_options",
    "print_preset_options",
]
