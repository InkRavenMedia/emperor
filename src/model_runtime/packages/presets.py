from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, cast

from emperor.config import ModelConfig
from emperor.datasets.image.classification import (
    JointImageClassification,
    MixedImageClassification,
    Mnist,
)
from emperor.experiments import ExperimentTask
from model_runtime.packages.configuration import (
    config_key_to_model_param,
    require_finite_learning_rate,
)


@dataclass(frozen=True)
class PresetLock:
    value: object
    reason: str


@dataclass(frozen=True)
class PresetDefinition:
    preset_values: Mapping[str, object]
    description: str


@dataclass(frozen=True, slots=True)
class _PresetDefinitionSnapshot:
    preset_values: tuple[tuple[str, object], ...]
    description: str

    @classmethod
    def capture(cls, definition: PresetDefinition) -> _PresetDefinitionSnapshot:
        return cls(tuple(definition.preset_values.items()), definition.description)

    def project(self) -> PresetDefinition:
        return PresetDefinition(dict(self.preset_values), self.description)


@dataclass(frozen=True)
class _EffectivePresetLock:
    field: str
    lock: PresetLock


@dataclass(frozen=True)
class _PresetLockConflict:
    field: str
    source: str
    attempted_key: str
    attempted_value: object
    lock: PresetLock


_DEFAULT_MODEL_CONFIG_PRESET = object()
_DEFAULT_DATASET = object()
_RUN_OWNED_CONFIG_PREFIXES = (
    "trainer_",
    "callback_",
    "data_",
    "run_",
    "monitor_",
)
_RUN_OWNED_CONFIG_KEYS = frozenset({"num_epochs", "seed"})
_DatasetValidator = Callable[[object, type[Any], Mapping[str, Any]], None]


def is_run_owned_config_key(key: str) -> bool:
    """Return whether an override belongs to Run execution, not construction."""

    return key in _RUN_OWNED_CONFIG_KEYS or key.startswith(_RUN_OWNED_CONFIG_PREFIXES)


class ExperimentPresetsBase:
    def __init__(
        self,
        preset_definitions: Mapping[object, PresetDefinition],
    ) -> None:
        self.dataset_validator: _DatasetValidator | None = None
        self._preset_definition_snapshots = MappingProxyType(
            {
                preset: _PresetDefinitionSnapshot.capture(definition)
                for preset, definition in preset_definitions.items()
            }
        )

    @property
    def default_preset(self) -> object:
        raise NotImplementedError(
            "Preset providers must declare one canonical default preset."
        )

    def get_config(
        self,
        model_config_preset: object,
        dataset: type[Any],
        *,
        config_overrides: dict[str, Any] | None = None,
    ) -> list[ModelConfig]:
        raise NotImplementedError(
            "Preset providers must implement configuration materialization."
        )

    def _preset(self, *args: Any, **kwargs: Any) -> ModelConfig:
        raise NotImplementedError(
            "The method '_preset' must be implemented in the subclass."
        )

    def definition_for_preset(
        self,
        model_config_preset: object,
    ) -> PresetDefinition:
        return self._definition_snapshot_for_preset(model_config_preset).project()

    def _definition_snapshot_for_preset(
        self,
        model_config_preset: object,
    ) -> _PresetDefinitionSnapshot:
        try:
            return self._preset_definition_snapshots[model_config_preset]
        except KeyError as exc:
            raise ValueError(
                "The specified preset is not supported. Please choose a valid "
                "`ExperimentPreset`."
            ) from exc

    def overrides_for_preset(
        self,
        model_config_preset: object,
    ) -> dict[str, object]:
        return dict(self.definition_for_preset(model_config_preset).preset_values)

    def description_for_preset(self, model_config_preset: object) -> str:
        return self.definition_for_preset(model_config_preset).description

    def locks_for_preset(
        self,
        model_config_preset: object,
    ) -> dict[str, PresetLock]:
        return {
            field: PresetLock(
                value=value,
                reason=self._preset_lock_reason(model_config_preset, field),
            )
            for field, value in self.overrides_for_preset(model_config_preset).items()
        }

    def _preset_lock_reason(
        self,
        model_config_preset: object,
        field: str,
    ) -> str:
        preset_name = cast(Any, model_config_preset).name
        return (
            f"Locked by the {preset_name} preset because this preset locks `{field}`."
        )

    def locked_fields(
        self,
        model_config_preset: object,
    ) -> dict[str, PresetLock]:
        return dict(self.locks_for_preset(model_config_preset))

    def _dataset_config(self, dataset: type[Any]) -> dict[str, Any]:
        return {
            "input_dim": dataset.flattened_input_dim,
            "output_dim": dataset.num_classes,
        }

    def _model_config_overrides(
        self,
        config_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        for key, value in (config_overrides or {}).items():
            require_finite_learning_rate(key.upper(), value)
        return {
            key: value
            for key, value in (config_overrides or {}).items()
            if not is_run_owned_config_key(key)
        }

    def _effective_model_param_name(self, key: str) -> str:
        return config_key_to_model_param(key)

    def _effective_locked_fields(
        self,
        model_config_preset: object,
    ) -> dict[str, _EffectivePresetLock]:
        return {
            self._effective_model_param_name(field): _EffectivePresetLock(field, lock)
            for field, lock in self.locked_fields(model_config_preset).items()
        }

    def _validate_preset_config_overrides(
        self,
        model_config_preset: object,
        config_overrides: dict[str, Any],
    ) -> None:
        locked_fields = self._effective_locked_fields(model_config_preset)
        conflicts: list[_PresetLockConflict] = []
        for key, value in config_overrides.items():
            locked = locked_fields.get(self._effective_model_param_name(key))
            if locked is None or value == locked.lock.value:
                continue
            conflicts.append(
                _PresetLockConflict(
                    field=locked.field,
                    source="config override",
                    attempted_key=key,
                    attempted_value=value,
                    lock=locked.lock,
                )
            )
        self._raise_preset_lock_conflicts(model_config_preset, conflicts)

    def _raise_preset_lock_conflicts(
        self,
        model_config_preset: object,
        conflicts: list[_PresetLockConflict],
    ) -> None:
        if not conflicts:
            return
        preset_name = cast(
            str,
            getattr(model_config_preset, "name", str(model_config_preset)),
        )
        messages: list[str] = []
        for conflict in conflicts:
            messages.append(
                f"{preset_name} locks {conflict.field}="
                f"{self._format_preset_lock_value(conflict.lock.value)}. "
                f"Cannot override it with {conflict.source} "
                f"{conflict.attempted_key}="
                f"{self._format_preset_lock_value(conflict.attempted_value)}. "
                f"{conflict.lock.reason} "
                "Remove that config/search override or choose a preset that owns "
                "different behavior."
            )
        raise ValueError(" ".join(messages))

    def _format_preset_lock_value(self, value: object) -> str:
        if isinstance(value, list):
            list_value = cast(list[object], value)
            return (
                "["
                + ", ".join(self._format_preset_lock_value(item) for item in list_value)
                + "]"
            )
        if isinstance(value, tuple):
            tuple_value = cast(tuple[object, ...], value)
            return (
                "("
                + ", ".join(
                    self._format_preset_lock_value(item) for item in tuple_value
                )
                + ")"
            )
        if isinstance(value, set):
            set_value = cast(set[object], value)
            return (
                "{"
                + ", ".join(
                    sorted(self._format_preset_lock_value(item) for item in set_value)
                )
                + "}"
            )
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, type):
            return value.__name__
        return repr(value)


class BuilderBackedExperimentPresetsBase(ExperimentPresetsBase):
    def __init__(
        self,
        preset_definitions: Mapping[object, PresetDefinition],
        *,
        builder_type: type[Any],
        default_preset: object,
        default_dataset: type[Any] = Mnist,
        runtime_factory: Callable[[dict[str, Any]], object] | None = None,
    ) -> None:
        super().__init__(preset_definitions)
        self._builder_type = builder_type
        self._default_preset = default_preset
        self._default_dataset = default_dataset
        self._runtime_factory = runtime_factory

    @property
    def default_preset(self) -> object:
        return self._default_preset

    def get_config(
        self,
        model_config_preset: object = _DEFAULT_MODEL_CONFIG_PRESET,
        dataset: type[Any] | object = _DEFAULT_DATASET,
        *,
        config_overrides: dict[str, Any] | None = None,
        experiment_task: ExperimentTask | None = None,
    ) -> list[ModelConfig]:
        if model_config_preset is _DEFAULT_MODEL_CONFIG_PRESET:
            model_config_preset = self._default_preset
        model_config_preset = self._normalize_model_config_preset(model_config_preset)
        if dataset is _DEFAULT_DATASET:
            dataset = self._default_dataset
        dataset_type = cast(type[Any], dataset)
        preset_callback = self._preset_callback_for_preset(model_config_preset)
        model_config_overrides = self._model_config_overrides(config_overrides)
        self._validate_preset_config_overrides(
            model_config_preset,
            model_config_overrides,
        )
        if self.dataset_validator is not None:
            self.dataset_validator(
                model_config_preset, dataset_type, model_config_overrides
            )
        dataset_config = self._dataset_config(dataset_type)
        base_config = {
            **dataset_config,
            **model_config_overrides,
        }
        if experiment_task is ExperimentTask.MASKED_IMAGE_PRETRAINING or issubclass(
            dataset_type, JointImageClassification
        ):
            for key in ("input_dim", "image_height", "input_channels", "output_dim"):
                if key in dataset_config and base_config[key] != dataset_config[key]:
                    raise ValueError(
                        f"{dataset_type.__name__} fixes {key}={dataset_config[key]}."
                    )
        return [
            self._build_for_dataset(
                dataset_type,
                base_config,
                preset_callback,
                experiment_task=experiment_task,
            )
        ]

    def _build_for_dataset(
        self,
        dataset: type[Any],
        values: dict[str, Any],
        build: Callable[..., ModelConfig],
        *,
        experiment_task: ExperimentTask | None = None,
    ) -> ModelConfig:
        if issubclass(dataset, MixedImageClassification):
            raise ValueError(
                f"{self._builder_type.__name__} does not support mixed image classification."
            )
        configuration = build(**values)
        if issubclass(dataset, JointImageClassification):
            from emperor.experiments.classifier import JointImageClassifierConfig

            return JointImageClassifierConfig.from_backbone(configuration, dataset)
        return configuration

    def _normalize_model_config_preset(
        self,
        model_config_preset: object,
    ) -> object:
        return model_config_preset

    def _preset_callback_for_preset(
        self,
        preset: object,
    ) -> Callable[..., ModelConfig]:
        self.definition_for_preset(preset)

        def materialize_preset(**kwargs: Any) -> ModelConfig:
            return self._preset_for_preset(preset, **kwargs)

        return materialize_preset

    def _preset_for_preset(
        self,
        preset: object,
        **kwargs: Any,
    ) -> ModelConfig:
        return self._preset(**{**kwargs, **self.overrides_for_preset(preset)})

    def _preset(self, **kwargs: Any) -> ModelConfig:
        if self._runtime_factory is not None:
            runtime = self._runtime_factory(kwargs)
            return self._builder_type(runtime=runtime).build()
        return self._builder_type(**kwargs).build()


class ImageClassifierPresetsBase(BuilderBackedExperimentPresetsBase):
    """Apply the shared mixed-image readout to an image package's native backbone."""

    _supports_mixed_output_scorer_depth = False

    @staticmethod
    def _mixed_source_names(
        dataset: type[Any], selection: object
    ) -> tuple[str, ...] | None:
        if selection is None:
            return None
        if not issubclass(dataset, MixedImageClassification):
            raise ValueError("mixed_image_sources requires a mixed image dataset.")
        if not isinstance(selection, str):
            raise ValueError("mixed_image_sources must be a comma-separated list.")
        names = tuple(name.strip() for name in selection.split(","))
        return tuple(dataset.selected_sources(names))

    def _build_for_dataset(
        self,
        dataset: type[Any],
        values: dict[str, Any],
        build: Callable[..., ModelConfig],
        *,
        experiment_task: ExperimentTask | None = None,
    ) -> ModelConfig:
        from emperor.experiments.classifier import (
            MIXED_IMAGE_HEAD_FIELDS,
            RECONSTRUCTION_HEAD_FIELDS,
            MaskedImageModelConfig,
            MixedImageClassifierConfig,
        )

        # The same saved settings can be replayed for another task on this package.
        bank_size = values.pop(
            "output_weight_mixture_num_experts",
            MixedImageClassifierConfig.DEFAULT_NUM_EXPERTS,
        )
        scorer_num_layers = MixedImageClassifierConfig.DEFAULT_SCORER_NUM_LAYERS
        if self._supports_mixed_output_scorer_depth:
            scorer_num_layers = values.pop(
                "output_weight_mixture_scorer_num_layers", scorer_num_layers
            )
        ratio = values.pop("mask_ratio", MaskedImageModelConfig.mask_ratio)
        block_size = values.pop(
            "mask_block_size", MaskedImageModelConfig.mask_block_size
        )
        reconstruction_head_settings = {
            key: values.pop(key) for key in RECONSTRUCTION_HEAD_FIELDS if key in values
        }
        mixed_image_head_settings = {
            key: values.pop(key) for key in MIXED_IMAGE_HEAD_FIELDS if key in values
        }
        source_names = self._mixed_source_names(
            dataset, values.pop("mixed_image_sources", None)
        )
        if experiment_task is ExperimentTask.MASKED_IMAGE_PRETRAINING:
            return MaskedImageModelConfig.from_backbone(
                build(**values),
                ratio,
                block_size,
                dataset=dataset,
                source_names=source_names,
                **reconstruction_head_settings,
            )
        if issubclass(dataset, MixedImageClassification):
            return MixedImageClassifierConfig.from_backbone(
                build(**values),
                num_experts=bank_size,
                scorer_num_layers=scorer_num_layers,
                dataset=dataset,
                source_names=source_names,
                **mixed_image_head_settings,
            )
        MixedImageClassifierConfig.validate_bank_size(bank_size)
        MixedImageClassifierConfig.validate_scorer_depth(scorer_num_layers)
        return super()._build_for_dataset(dataset, values, build)


__all__ = [
    "BuilderBackedExperimentPresetsBase",
    "ExperimentPresetsBase",
    "ImageClassifierPresetsBase",
    "PresetDefinition",
    "PresetLock",
]
