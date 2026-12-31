from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

from emperor.experiments import ExperimentTask
from model_runtime.packages import _cluster_regions
from model_runtime.packages._routing_fields import requires_configuration_validation
from model_runtime.packages.datasets import (
    dataset_cli_name,
    dataset_name,
    normalize_dataset_name,
)
from model_runtime.packages.identity import ModelIdentity
from model_runtime.packages.inspection_limits import (
    DEFAULT_INSPECTION_CONSTRUCTION_LIMITS,
    InspectionConstructionLimits,
)
from model_runtime.packages.metadata import ModelMetadata

if TYPE_CHECKING:
    from emperor.config import ModelConfig
    from model_runtime.packages.runtime_defaults import RuntimeDefaultsSpec
    from model_runtime.runs._handoff import RunExperiment
    from model_runtime.runs.artifacts import RunArtifacts


def _runtime_default_values(
    value: object,
) -> Mapping[str, object] | None:
    if value is not None and not isinstance(value, Mapping):
        raise TypeError("Runtime Defaults values must be a mapping.")
    return cast(Mapping[str, object] | None, value)


class _PackageAdapter(Protocol):
    def load_metadata(self) -> ModelMetadata: ...

    def load_runtime_options_type(self) -> type[Any]: ...

    def bind_runtime_defaults(self, values: Mapping[str, object] | None) -> Any: ...

    def load_preset_type(self) -> type[Any]: ...

    def load_presets(self) -> Any: ...

    def build_configuration(
        self,
        presets: Any,
        preset: Any,
        dataset: type[Any],
        **kwargs: Any,
    ) -> ModelConfig: ...

    def build_model(self, configuration: ModelConfig) -> Any: ...

    def build_experiment(
        self,
        preset: Any,
        *,
        experiment_task: ExperimentTask,
        model_package: ModelPackage,
        run_artifacts: RunArtifacts,
    ) -> RunExperiment: ...


_INITIALIZATION_MISSING = object()
_MODEL_PACKAGE_INITIALIZATION_LOCK = RLock()
_InitializationValue = TypeVar("_InitializationValue")
_CheckpointConfigInterpreter = Callable[
    [Mapping[str, tuple[int, ...]]],
    Mapping[str, Any],
]


@dataclass(frozen=True)
class ModelPackage:
    identity: ModelIdentity
    _adapter: _PackageAdapter = field(repr=False, compare=False)
    inspection_construction_limits: InspectionConstructionLimits = (
        DEFAULT_INSPECTION_CONSTRUCTION_LIMITS
    )
    _checkpoint_config_interpreter: _CheckpointConfigInterpreter | None = field(
        default=None,
        repr=False,
        compare=False,
        kw_only=True,
    )
    historical_experiment_tasks: frozenset[ExperimentTask] = field(
        default=frozenset(), kw_only=True
    )

    def __post_init__(self) -> None:
        self._validate_identity(self.identity)
        self._validate_inspection_limits(self.inspection_construction_limits)

    @staticmethod
    def _validate_identity(identity: object) -> None:
        if not isinstance(identity, ModelIdentity):
            raise TypeError("ModelPackage identity must be a ModelIdentity.")

    @staticmethod
    def _validate_inspection_limits(limits: object) -> None:
        if not isinstance(limits, InspectionConstructionLimits):
            raise TypeError(
                "ModelPackage inspection limits must be InspectionConstructionLimits."
            )

    def _initialize_once(
        self,
        attribute: str,
        loader: Callable[[], _InitializationValue],
    ) -> _InitializationValue:
        value = self.__dict__.get(attribute, _INITIALIZATION_MISSING)
        if value is not _INITIALIZATION_MISSING:
            return cast(_InitializationValue, value)
        with _MODEL_PACKAGE_INITIALIZATION_LOCK:
            value = self.__dict__.get(attribute, _INITIALIZATION_MISSING)
            if value is _INITIALIZATION_MISSING:
                value = loader()
                object.__setattr__(self, attribute, value)
            return cast(_InitializationValue, value)

    @property
    def catalog_key(self) -> str:
        return self.identity.catalog_key

    def to_identity_payload(self) -> dict[str, str]:
        return self.identity.to_payload()

    @property
    def metadata(self) -> ModelMetadata:
        return self._initialize_once("_metadata", self._adapter.load_metadata)

    @property
    def runtime_defaults_spec(self) -> RuntimeDefaultsSpec:
        from model_runtime.packages.runtime_defaults import (
            runtime_defaults_spec_for_package,
        )

        return self._initialize_once(
            "_runtime_defaults_spec",
            lambda: runtime_defaults_spec_for_package(self),
        )

    @property
    def runtime_options_type(self) -> type[Any]:
        return self._initialize_once(
            "_runtime_options_type",
            self._adapter.load_runtime_options_type,
        )

    def _validate_halting_overrides(self, values: Mapping[str, object]) -> None:
        from emperor.halting import (
            AdaptiveComputationTimeConfig,
            HaltingHiddenStateModeOptions,
        )

        for key, option in values.items():
            if option is not AdaptiveComputationTimeConfig or not key.endswith(
                "halting_option"
            ):
                continue
            prefix = key.removesuffix("halting_option")
            if prefix == "cluster_":
                continue
            defaults = self.runtime_defaults_spec
            required = [prefix + "stack_halting_flag"]
            if prefix.endswith("recurrent_"):
                required.append(prefix + "flag")
            for flag in required:
                if flag.upper() in defaults.supported_keys and not values.get(
                    flag, defaults.current_value(flag.upper())
                ):
                    raise ValueError(f"{key} requires {flag}.")
            if values.get(prefix + "ponder_cost_weight", 0.0) != 0.0:
                raise ValueError(f"{key} requires zero ponder cost.")
            if (
                values.get(prefix + "halting_dropout", 0.0) != 0.0
                or values.get(
                    prefix + "halting_hidden_state_mode",
                    HaltingHiddenStateModeOptions.RAW,
                )
                is not HaltingHiddenStateModeOptions.RAW
            ):
                raise ValueError(
                    f"{key} requires raw states and zero dedicated dropout."
                )

    def bind_runtime_defaults(
        self,
        values: Mapping[str, object] | None = None,
    ) -> Any:
        runtime_values = _runtime_default_values(values)
        if runtime_values:
            if "cluster_regions" in runtime_values:
                runtime_values = _cluster_regions.bind_region_defaults(
                    self, runtime_values
                )
            from emperor.experiments import (
                IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS,
            )
            from emperor.experiments.classifier import (
                MASKED_IMAGE_TASK_FIELDS,
                MIXED_IMAGE_HEAD_FIELDS,
            )

            self.runtime_defaults_spec.validate_typed_values(runtime_values)
            self._validate_halting_overrides(runtime_values)
            task_keys = {
                key
                for key in (
                    "output_weight_mixture_num_experts",
                    "output_weight_mixture_scorer_num_layers",
                    "mixed_image_sources",
                    *MASKED_IMAGE_TASK_FIELDS,
                    *MIXED_IMAGE_HEAD_FIELDS,
                    *IMAGE_CLASSIFICATION_RECONSTRUCTION_FIELDS,
                )
                if key.upper() in self.runtime_defaults_spec.supported_keys
            }
            runtime_values = {
                key: value
                for key, value in runtime_values.items()
                if key not in task_keys
            }
        runtime = self._adapter.bind_runtime_defaults(runtime_values)
        if type(runtime) is not self.runtime_options_type:
            raise TypeError(
                f"Model Package '{self.catalog_key}' returned "
                f"{type(runtime).__name__}, expected "
                f"{self.runtime_options_type.__name__}."
            )
        return runtime

    @property
    def default_experiment_task(self) -> ExperimentTask:
        return self.metadata.default_experiment_task

    @property
    def dataset_metadata(self) -> dict[ExperimentTask, list[type]]:
        return self.metadata.dataset_options_by_task

    @property
    def monitor_metadata(self) -> list[Any]:
        return self.metadata.monitor_options

    @property
    def search_metadata(self) -> dict[str, list[Any]]:
        return self.metadata.search_space_items

    @property
    def preset_type(self) -> type[Any]:
        return self._initialize_once("_preset_type", self._adapter.load_preset_type)

    @property
    def presets(self) -> Any:
        return self._initialize_once("_presets", self._adapter.load_presets)

    @property
    def default_preset(self) -> Any:
        return self.presets.default_preset

    def checkpoint_config_overrides(
        self,
        tensor_shapes: Mapping[str, tuple[int, ...]],
    ) -> dict[str, Any]:
        interpreter = self._checkpoint_config_interpreter
        if interpreter is None:
            return {}
        if not callable(interpreter):
            raise ValueError(
                f"Model package '{self.catalog_key}' has an invalid checkpoint "
                "interpreter."
            )
        untrusted_overrides = cast(object, interpreter(tensor_shapes))
        if not isinstance(untrusted_overrides, Mapping):
            raise ValueError(
                f"Model package '{self.catalog_key}' returned invalid checkpoint "
                "configuration overrides."
            )
        overrides_mapping = cast(Mapping[object, Any], untrusted_overrides)
        if any(not isinstance(key, str) for key in overrides_mapping):
            raise ValueError(
                f"Model package '{self.catalog_key}' returned invalid checkpoint "
                "configuration overrides."
            )
        return {cast(str, key): value for key, value in overrides_mapping.items()}

    def build_configuration(
        self,
        preset: Any = None,
        dataset: type[Any] | None = None,
        *,
        experiment_task: str | ExperimentTask | None = None,
        **kwargs: Any,
    ) -> ModelConfig:
        from emperor.datasets.image.classification import MixedImageClassification

        selected_preset = self.default_preset if preset is None else preset
        task = (
            self.resolve_experiment_task(experiment_task)
            if experiment_task is not None
            else None
        )
        selected_dataset = (
            self.resolve_dataset(None, task) if dataset is None else dataset
        )
        if task is not None and selected_dataset not in self.dataset_options_for_task(
            task
        ):
            raise ValueError(
                f"{selected_dataset.__name__} is not registered for {task.command_name}."
            )
        overrides: Mapping[str, Any] = kwargs.get("config_overrides") or {}
        if "cluster_regions" in overrides:
            kwargs["experiment_task"] = task
            return _cluster_regions.build_region_configuration(
                self, selected_preset, selected_dataset, kwargs
            )
        self._validate_halting_overrides(overrides)
        stopping = overrides.get("cluster_stopping_option")
        if stopping is not None:
            required = stopping.required_task
            if (task or self.default_experiment_task) is not required or (
                task is None and issubclass(selected_dataset, MixedImageClassification)
            ):
                raise ValueError(
                    f"{stopping.name} requires the {required.command_name} task."
                )
        self._apply_task_defaults(task, selected_dataset, kwargs)
        configuration = self._adapter.build_configuration(
            self.presets, selected_preset, selected_dataset, **kwargs
        )
        self.validate_expansion(configuration)
        return configuration

    def _apply_task_defaults(
        self,
        task: ExperimentTask | None,
        selected_dataset: type[Any],
        kwargs: dict[str, Any],
    ) -> None:
        from emperor.datasets.image.classification import MixedImageClassification

        task_fields: tuple[str, ...] = ()
        if task is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            kwargs["experiment_task"] = task
        elif task is ExperimentTask.MASKED_IMAGE_PRETRAINING:
            from emperor.experiments.classifier import MASKED_IMAGE_TASK_FIELDS

            kwargs["experiment_task"] = task
            task_fields = MASKED_IMAGE_TASK_FIELDS
        elif issubclass(selected_dataset, MixedImageClassification):
            from emperor.experiments.classifier import MIXED_IMAGE_HEAD_FIELDS

            self.resolve_experiment_task(ExperimentTask.MIXED_IMAGE_CLASSIFICATION)
            task_fields = MIXED_IMAGE_HEAD_FIELDS
        if task_fields:
            kwargs["config_overrides"] = {
                **{
                    key: self.runtime_defaults_spec.current_value(key.upper())
                    for key in task_fields
                },
                **(kwargs.get("config_overrides") or {}),
            }

    @staticmethod
    def validate_expansion(configuration: ModelConfig) -> None:
        from emperor.transformer.sequence_expansion import SequenceExpansion

        experiment = getattr(configuration, "experiment_config", None)
        SequenceExpansion.VALIDATOR.validate_hierarchy(experiment)
        validate = getattr(experiment, "validate_prediction", None)
        if callable(validate):
            validate(sequence_length=getattr(configuration, "sequence_length", None))

    def build_model(self, configuration: ModelConfig) -> Any:
        from emperor.experiments.classifier import (
            JointImageClassifier,
            JointImageClassifierConfig,
            MixedImageClassifier,
            MixedImageClassifierConfig,
        )

        self.validate_expansion(configuration)
        model = self._adapter.build_model(configuration)
        if isinstance(configuration, MixedImageClassifierConfig):
            return MixedImageClassifier(model)
        if isinstance(configuration, JointImageClassifierConfig):
            return JointImageClassifier(model, configuration.head_sizes)
        return model

    def validate_run_dataset(
        self,
        preset_name: str,
        dataset: type,
        overrides: Mapping[str, Any],
        *,
        experiment_task: str | None = None,
    ) -> str | None:
        """Validate a concrete run and return its resolved regional document, if any."""
        validate = self.presets.dataset_validator
        defaults = self.runtime_defaults_spec
        local = any(map(defaults.is_feedback_key, overrides))
        needs_build = requires_configuration_validation(overrides)
        if validate is None and not local and not needs_build:
            return
        parsed = defaults.parse_overrides(overrides)
        document = None
        if needs_build:
            configuration = self.build_configuration(
                self.resolve_preset(preset_name),
                dataset,
                config_overrides=parsed,
                experiment_task=experiment_task,
            )
            if parsed.get("cluster_regions") is not None:
                document = _cluster_regions.resolved_run_regions(
                    configuration, parsed["cluster_regions"]
                )
        elif local:
            self.bind_runtime_defaults(
                {
                    key: value
                    for key, value in parsed.items()
                    if defaults.is_feedback_key(key)
                    or key.startswith("cluster_")
                    or key == "sequence_expansion_flag"
                }
            )
        if validate is not None:
            validate(self.resolve_preset(preset_name), dataset, parsed)
        return document

    def build_experiment(
        self,
        preset: Any,
        *,
        experiment_task: ExperimentTask,
        run_artifacts: RunArtifacts,
    ) -> RunExperiment:
        return self._adapter.build_experiment(
            preset,
            experiment_task=experiment_task,
            model_package=self,
            run_artifacts=run_artifacts,
        )

    def resolve_preset(self, preset_name: str) -> Any:
        try:
            return cast(Any, self.preset_type).get_member(preset_name)
        except ValueError as exc:
            raise ValueError(
                f"Unknown preset '{preset_name}' for model '{self.catalog_key}'."
            ) from exc

    def preset_name(self, preset: Any) -> str:
        cli_name = getattr(self.preset_type, "cli_name", None)
        if callable(cli_name):
            return cast(str, cli_name(preset.name))
        return preset.name.lower().replace("_", "-")

    def preset_description(self, preset: Any) -> str:
        description_for_preset = getattr(self.presets, "description_for_preset", None)
        description = (
            description_for_preset(preset) if callable(description_for_preset) else None
        )
        if isinstance(description, str):
            return description
        return preset.value if isinstance(preset.value, str) else ""

    def preset_locks(self, preset: Any) -> dict[str, Any]:
        locked_fields = getattr(self.presets, "locked_fields", None)
        if not callable(locked_fields):
            return {}
        return dict(cast(Mapping[str, Any], locked_fields(preset)))

    def resolve_experiment_task(
        self,
        experiment_task: str | ExperimentTask | None,
    ) -> ExperimentTask:
        if experiment_task is None:
            return self.default_experiment_task
        try:
            task = ExperimentTask.resolve(experiment_task)
        except ValueError as exc:
            task = None
            cause = exc
        else:
            cause = None
        if task not in self.dataset_metadata:
            valid = ", ".join(
                candidate.command_name for candidate in self.dataset_metadata
            )
            error = ValueError(
                f"Unknown experiment task '{experiment_task}' for model "
                f"'{self.catalog_key}'. Valid tasks: {valid}."
            )
            if cause is not None:
                raise error from cause
            raise error
        assert task is not None
        return task

    def dataset_options_for_task(
        self,
        experiment_task: str | ExperimentTask | None = None,
    ) -> list[type[Any]]:
        task = self.resolve_experiment_task(experiment_task)
        return list(self.dataset_metadata[task])

    def task_name(self, task: ExperimentTask) -> str:
        return task.command_name

    def task_label(self, task: ExperimentTask) -> str:
        return task.label

    def resolve_dataset(
        self,
        dataset: str | None,
        experiment_task: str | ExperimentTask | None = None,
    ) -> type[Any]:
        options = self.dataset_options_for_task(experiment_task)
        if dataset is None:
            return options[0]
        stripped = dataset.strip()
        valid = ", ".join(dataset_name(item) for item in options)
        if "/" in stripped or "\\" in stripped:
            raise ValueError(
                f"Dataset input '{dataset}' for model '{self.catalog_key}' looks "
                "like a filesystem path. Use a server-known dataset name instead. "
                f"Valid datasets: {valid}."
            )
        normalized = normalize_dataset_name(dataset)
        for dataset_type in options:
            names = {
                dataset_name(dataset_type),
                dataset_name(dataset_type).lower(),
                dataset_cli_name(dataset_type),
            }
            if dataset in names or dataset.lower() in names or normalized in names:
                return dataset_type
        raise ValueError(
            f"Unknown dataset '{dataset}' for model '{self.catalog_key}'. "
            f"Valid datasets: {valid}."
        )

    def resolve_datasets(
        self,
        datasets: list[str] | None,
        experiment_task: str | ExperimentTask | None = None,
    ) -> list[type[Any]]:
        if not datasets:
            return [self.resolve_dataset(None, experiment_task)]
        resolved = [
            self.resolve_dataset(dataset, experiment_task) for dataset in datasets
        ]
        unique: list[type[Any]] = []
        seen: set[str] = set()
        for dataset in resolved:
            name = dataset_name(dataset)
            if name not in seen:
                seen.add(name)
                unique.append(dataset)
        return unique

    def monitor_options(self) -> list[Any]:
        return list(self.monitor_metadata)

    def resolve_monitors(self, monitor_names: list[str] | None) -> list[Any]:
        if not monitor_names:
            return []
        options_by_name = {option.name: option for option in self.monitor_options()}
        selected: list[Any] = []
        seen: set[str] = set()
        unknown: list[str] = []
        for name in monitor_names:
            if name in seen:
                continue
            seen.add(name)
            option = options_by_name.get(name)
            if option is None:
                unknown.append(name)
            else:
                selected.append(option)
        if unknown:
            valid = ", ".join(sorted(options_by_name)) or "none"
            raise ValueError(
                f"Unknown monitor option(s) for model '{self.catalog_key}': "
                f"{', '.join(unknown)}. Valid monitors: {valid}."
            )
        return selected


__all__ = ["ModelPackage"]
