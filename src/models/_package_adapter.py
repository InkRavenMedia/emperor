from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from model_runtime.packages import ModelIdentity, ModelMetadata

if TYPE_CHECKING:
    from torch.nn import Module

    from emperor.config import ConfigBase, ModelConfig
    from emperor.experiments import ExperimentTask
    from model_runtime.packages import ExperimentPresetsBase, ModelPackage
    from model_runtime.runs._handoff import RunExperiment
    from model_runtime.runs.artifacts import RunArtifacts
    from models._cluster_config import ClusterOptions


class ModelPackageAdapter:
    package_name: ClassVar[str]
    identity: ClassVar[ModelIdentity]
    cluster_stage: ClassVar[str | None] = None
    cluster_kind: ClassVar[Literal["sequence", "causal", "tensor"]] = "sequence"

    def load_metadata(self) -> ModelMetadata:
        from model_runtime.monitoring_catalog import monitors_for_model

        return ModelMetadata(
            identity=self.identity,
            runtime_defaults=import_module(".config", self.package_name),
            dataset_options=import_module(".dataset_options", self.package_name),
            monitor_options_source=monitors_for_model,
            search_space=import_module(".search_space", self.package_name),
        )

    def load_runtime_options_type(self) -> type[Any]:
        options = import_module(".runtime_options", self.package_name)
        return options.RuntimeOptions

    def bind_runtime_defaults(self, values: Mapping[str, object] | None) -> Any:
        if self.cluster_stage is not None and values:
            values, _ = self._split_cluster_overrides(values)
            values.pop("decoder_token_kl_threshold", None)
        return self._bind_backbone_defaults(values)

    def _bind_backbone_defaults(self, values: Mapping[str, object] | None) -> Any:
        defaults = import_module(".runtime_defaults", self.package_name)
        return defaults.runtime_from_flat(values)

    def _split_cluster_overrides(
        self, values: object
    ) -> tuple[dict[str, object], ClusterOptions | None]:
        from model_runtime.packages.runtime_values import runtime_default_mapping
        from models._cluster_config import pop_optional_cluster_options

        overrides = runtime_default_mapping(values, package=self.package_name)
        config_module = import_module(".config", self.package_name)
        options = pop_optional_cluster_options(overrides, config_module)
        return overrides, options

    def load_preset_type(self) -> type[Any]:
        presets = import_module(".presets", self.package_name)
        return presets.ExperimentPreset

    def load_presets(self) -> ExperimentPresetsBase:
        presets = import_module(".presets", self.package_name)
        return presets.ExperimentPresets()

    def build_configuration(
        self,
        presets: ExperimentPresetsBase,
        preset: object,
        dataset: type[Any],
        **kwargs: Any,
    ) -> ModelConfig:
        options = None
        token_threshold = None
        if self.cluster_stage is not None:
            overrides, options = self._split_cluster_overrides(
                kwargs.get("config_overrides")
            )
            if self.identity.model_type in ("gpt", "transformer"):
                module = import_module(".config", self.package_name)
                token_threshold = overrides.pop(
                    "decoder_token_kl_threshold",
                    getattr(module, "DECODER_TOKEN_KL_THRESHOLD", None),
                )
            kwargs["config_overrides"] = overrides
        configs = presets.get_config(preset, dataset, **kwargs)
        if len(configs) != 1:
            raise ValueError(
                f"Run materialization must produce exactly one configuration, got {len(configs)}."
            )
        config = configs[0]
        if token_threshold is not None:
            from emperor.halting import TokenConvergenceConfig
            from emperor.layers import (
                AppendOnlyThoughtRecurrentConfig,
                InnerThinkingRecurrentConfig,
                RecurrentCompositionConfig,
                SegmentMemoryRecurrentConfig,
            )
            from models._sequence_expansion import expanded_sequence_capacity

            if not isinstance(token_threshold, (int, float)) or isinstance(
                token_threshold, bool
            ):
                raise TypeError("Expected a numeric token KL threshold.")
            experiment = config.experiment_config
            decoder = getattr(experiment, "decoder_config", None)
            if (
                experiment is None
                or not isinstance(decoder, RecurrentCompositionConfig)
                or isinstance(
                    decoder,
                    (
                        InnerThinkingRecurrentConfig,
                        AppendOnlyThoughtRecurrentConfig,
                        SegmentMemoryRecurrentConfig,
                    ),
                )
                or decoder.halting_config is not None
                or expanded_sequence_capacity(decoder, 0)
                or getattr(experiment, "hierarchical_language_model_config", None)
                is not None
                or (options is not None and self.cluster_kind == "causal")
            ):
                raise ValueError(
                    "Token convergence requires a recurrent decoder with fixed positions and no weighted gate."
                )
            decoder = replace(
                decoder, stopping_config=TokenConvergenceConfig(token_threshold)
            )
            config = replace(
                config, experiment_config=replace(experiment, decoder_config=decoder)
            )
        if options is not None:
            config = self.cluster_configuration(config, options)
        # A BERT cluster wraps the resolved encoder here, after the preset builder.
        if hasattr(config.experiment_config, "supervision"):
            from models._supervision import EncoderSupervisionConfig

            EncoderSupervisionConfig.for_encoder(config)
        return config

    def cluster_configuration(
        self, config: ModelConfig, options: ClusterOptions
    ) -> ModelConfig:
        from emperor.layers import (
            AppendOnlyThoughtRecurrentConfig,
            FlowReasoningRecurrentConfig,
            LatentProgramRecurrentConfig,
        )

        assert self.cluster_stage is not None
        experiment = config.experiment_config
        if experiment is None or config.hidden_dim is None:
            raise ValueError(
                "Neuron clustering requires experiment_config and hidden_dim."
            )
        stage = getattr(experiment, self.cluster_stage, None)
        if stage is None:
            raise ValueError(f"{self.cluster_stage} is required for Neuron clustering.")
        if isinstance(
            stage,
            (
                AppendOnlyThoughtRecurrentConfig,
                FlowReasoningRecurrentConfig,
                LatentProgramRecurrentConfig,
            ),
        ):
            raise ValueError(
                f"Set cluster_flag=False for {type(stage).__name__}. "
                "Its package supplies the task context directly to the recurrent stage."
            )
        clustered = self.build_cluster_stage(
            stage,
            config.hidden_dim,
            options,
            sequence_length=getattr(
                experiment, "source_sequence_length", config.sequence_length
            ),
        )
        return replace(
            config,
            experiment_config=replace(experiment, **{self.cluster_stage: clustered}),
        )

    def build_cluster_stage(
        self,
        stage: ConfigBase,
        width: int,
        options: ClusterOptions,
        *,
        sequence_length: int | None = None,
    ) -> ConfigBase:
        from models._cluster_config import (
            build_cluster_config,
            build_position_preserving_cluster,
        )

        if self.cluster_kind == "sequence":
            return build_position_preserving_cluster(
                stage, width, options, sequence_length=sequence_length
            )
        return build_cluster_config(
            stage,
            width,
            options,
            tensor=self.cluster_kind == "tensor",
            sequence_length=sequence_length,
        )

    def build_model(self, configuration: ModelConfig) -> Module:
        from emperor.experiments.classifier import MaskedImageModelConfig

        model_type = import_module(".model", self.package_name).Model
        if isinstance(configuration, MaskedImageModelConfig):
            from models._masked_image import MaskedImagePretrainer

            return MaskedImagePretrainer(
                configuration, model_type, package_key=self.identity.catalog_key
            )
        model = model_type(configuration)
        if hasattr(model_type, "masked_backbone_type"):
            model.image_model_package = self.identity.catalog_key
        return model

    def build_experiment(
        self,
        preset: object,
        *,
        experiment_task: ExperimentTask,
        model_package: ModelPackage,
        run_artifacts: RunArtifacts,
    ) -> RunExperiment:
        presets = import_module(".presets", self.package_name)
        return presets.Experiment(
            preset,
            experiment_task=experiment_task,
            model_package=model_package,
            run_artifacts=run_artifacts,
        )
