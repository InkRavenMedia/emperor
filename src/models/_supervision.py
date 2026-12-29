"""Runtime settings shared by the masked ViT and bidirectional BERT tasks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Annotated, Any, cast

from emperor.config import ConfigBase, ModelConfig
from emperor.experiments import ImageClassificationReconstructionObjective
from emperor.supervision import (
    EmbeddingReconstructionSupervisionConfig,
    MaskingScopeOptions,
    SupervisionConfig,
    SupervisionGroupConfig,
    SupervisionLossOptions,
    SupervisionOptions,
    SupervisionPlan,
    SupervisionSite,
)
from model_runtime.packages.configuration_metadata import Section
from models._adaptive_config_types import supervision_config_types

_Objectives = tuple[SupervisionConfig, ...]


class EncoderSupervisionValidator:
    """Check resolved encoder requirements during configuration-only inspection."""

    @classmethod
    def validate(
        cls,
        experiment: ConfigBase,
        settings: dict[SupervisionSite, _Objectives],
        stages: list[ConfigBase],
        *,
        input_dim: int | None,
        output_dim: int | None,
    ) -> None:
        from emperor.compression import CompressionConfig
        from emperor.layers import RecurrentCompositionConfig
        from emperor.neuron import NeuronClusterConfig
        from emperor.sampler import RouterConfig

        if SupervisionSite.RECURRENT in settings and not any(
            isinstance(stage, RecurrentCompositionConfig) for stage in stages
        ):
            raise ValueError(
                "Recurrent supervision requires a recurrent encoder. Enable recurrent_flag."
            )
        if SupervisionSite.NEURON in settings and not any(
            isinstance(stage, NeuronClusterConfig) for stage in stages
        ):
            raise ValueError(
                "Neuron supervision requires a Neuron cluster. Enable cluster_flag."
            )
        if SupervisionSite.ROUTER in settings and not any(
            isinstance(stage, RouterConfig)
            for stage in EncoderSupervisionConfig.stages(experiment, token_paths=True)
        ):
            raise ValueError(
                "Router supervision requires a token router in the encoder."
            )
        groups = list(settings.values())
        for stage in stages:
            owner_terms = getattr(stage, "supervision_configs", None)
            if owner_terms is not None:
                groups.append(
                    SupervisionConfig.resolve_many(
                        owner_terms,
                        location=f"{type(stage).__name__}.supervision_configs",
                    )
                )
        needs_compression = (
            SupervisionSite.COMPRESSION in settings
            or SupervisionSite.SLOT in settings
            or any(
                objective.option is SupervisionOptions.COMPRESSION_DISTILLATION
                for group in groups
                for objective in group
            )
        )
        if needs_compression and not any(
            isinstance(stage, CompressionConfig) for stage in stages
        ):
            raise ValueError(
                "Slot and compression supervision require an encoder compressor."
            )
        if any(
            isinstance(stage, NeuronClusterConfig) and stage.learning_config is not None
            for stage in stages
        ):
            raise ValueError(
                "Encoder supervision requires ordinary backpropagation. Disable Neuron local learning."
            )
        if hasattr(experiment, "boundary_config"):
            cls.validate_bert(experiment, groups, stages, input_dim, output_dim)

    @staticmethod
    def validate_recurrence(stage: ConfigBase, site: SupervisionSite) -> None:
        from emperor.layers import (
            HierarchicalReasoningModelRecurrentConfig,
            RecurrentLayerConfig,
            TinyRecursiveModelRecurrentConfig,
        )

        if type(stage) not in (
            RecurrentLayerConfig,
            TinyRecursiveModelRecurrentConfig,
            HierarchicalReasoningModelRecurrentConfig,
        ):
            raise ValueError(
                f"{site.name} supervision in {type(stage).__name__} requires a standard, TRM or HRM state layout. Choose a completed output outside the reasoning loop."
            )

    @staticmethod
    def validate_bert(
        experiment: ConfigBase,
        groups: list[_Objectives],
        stages: list[ConfigBase],
        input_dim: int | None,
        output_dim: int | None,
    ) -> None:
        from emperor.layers import FlowReasoningRecurrentConfig
        from emperor.transformer import SequenceExpansionConfig

        if getattr(experiment, "continuation_length", 0):
            from emperor.supervision import MaskingOptions

            for group in groups:
                for objective in SupervisionConfig.resolve_many(group):
                    if (
                        objective.option
                        is not SupervisionOptions.EMBEDDING_RECONSTRUCTION
                    ):
                        raise ValueError(
                            "Predictive BERT supports aligned embedding reconstruction supervision."
                        )
                    mask = objective.mask_config
                    if (
                        mask is None
                        or objective.teacher_config is None
                        or mask.scope is not MaskingScopeOptions.INPUT
                        or mask.option is not MaskingOptions.SPATIAL
                        or objective.teacher_config.mask_fraction
                    ):
                        raise ValueError(
                            "Predictive supervision uses the same input mask and a clean context. Fresh local masks can expose saved history."
                        )
            return
        boundary = getattr(experiment, "boundary_config", None)
        embeddings = getattr(boundary, "embedding_options", None)
        if (
            getattr(experiment, "masked_word_decoder_config", None) is not None
            or getattr(embeddings, "contextual_embedding_config", None) is not None
            or getattr(embeddings, "hierarchical_embedding_config", None) is not None
            or input_dim != output_dim
        ):
            raise ValueError(
                "BERT supervision requires categorical MLM with matching input and output vocabularies."
            )
        if any(
            isinstance(stage, (SequenceExpansionConfig, FlowReasoningRecurrentConfig))
            for stage in stages
        ):
            raise ValueError(
                "BERT supervision requires fixed token positions without sequence expansion or flow."
            )
        if any(getattr(stage, "causal_attention_mask_flag", False) for stage in stages):
            raise ValueError(
                "BERT supervision requires bidirectional attention. Disable causal_attention_mask_flag."
            )
        allowed = _available_objectives(SupervisionSite.LAYER, image=False)
        for group in groups:
            for objective in group:
                if objective.option not in allowed:
                    raise ValueError(
                        f"BERT MLM supervision does not support {objective.option}."
                    )


@dataclass(kw_only=True)
class EncoderSupervisionConfig(ConfigBase):
    VALIDATOR = EncoderSupervisionValidator

    output_supervision_configs: _Objectives | None = None
    layer_supervision_configs: _Objectives | None = None
    stack_supervision_configs: _Objectives | None = None
    linear_supervision_configs: _Objectives | None = None
    block_supervision_configs: _Objectives | None = None
    recurrent_supervision_configs: _Objectives | None = None
    neuron_supervision_configs: _Objectives | None = None
    compression_supervision_configs: _Objectives | None = None
    slot_supervision_configs: _Objectives | None = None
    router_supervision_configs: _Objectives | None = None

    def settings(self) -> dict[SupervisionSite, _Objectives]:
        return {
            site: configs
            for site in SupervisionSite
            if (configs := getattr(self, f"{site.name.lower()}_supervision_configs"))
        }

    @staticmethod
    def stages(
        experiment: ConfigBase, *, token_paths: bool = False
    ) -> list[ConfigBase]:
        """Include nested and shared components even when supplied as typed overrides."""
        stages: list[ConfigBase] = []
        seen: set[int] = set()
        pending: list[object] = [getattr(experiment, "encoder_config", None)]
        while pending:
            stage = pending.pop()
            if not isinstance(stage, ConfigBase) or id(stage) in seen:
                continue
            seen.add(id(stage))
            stages.append(stage)
            for name, value in vars(stage).items():
                # Cluster entry and terminal samplers route entire examples.
                if token_paths and name in ("entry_sampler_config", "terminal_config"):
                    continue
                if isinstance(value, ConfigBase):
                    pending.append(value)
                elif isinstance(value, (tuple, list)):
                    pending.extend(cast(tuple[object, ...] | list[object], value))
        return stages

    @classmethod
    def for_encoder(
        cls, model: ModelConfig
    ) -> dict[SupervisionSite, _Objectives] | None:
        """Check package results and programmatically replaced templates before allocation."""
        experiment = model.experiment_config
        assert experiment is not None
        settings = supervision_settings(
            model, output=getattr(model, "supervision_configs", None)
        )
        stages = cls.stages(experiment)
        if not settings and not any(
            getattr(stage, "supervision_configs", None) for stage in stages
        ):
            return None
        cls.VALIDATOR.validate(
            experiment,
            settings,
            stages,
            input_dim=model.input_dim,
            output_dim=model.output_dim,
        )
        if model.hidden_dim is not None:
            cls.check_boundaries(
                settings,
                stages,
                model.hidden_dim,
                model.output_dim
                if getattr(model, "classifier_head_config", None) is not None
                else None,
            )
        return settings

    @staticmethod
    def stack_settings(
        stack: ConfigBase | None,
    ) -> list[tuple[SupervisionSite, _Objectives]]:
        from emperor.layers import LayerStackConfig

        groups: list[tuple[SupervisionSite, _Objectives]] = []
        if isinstance(stack, LayerStackConfig):
            if stack.supervision_configs:
                groups.append((SupervisionSite.STACK, tuple(stack.supervision_configs)))
            layer = stack.layer_config
            if layer is not None and layer.supervision_configs:
                groups.append((SupervisionSite.LAYER, tuple(layer.supervision_configs)))
        return groups

    @classmethod
    def check_boundaries(
        cls,
        settings: dict[SupervisionSite, _Objectives],
        stages: list[ConfigBase],
        width: int,
        classes: int | None,
    ) -> None:
        """Only infer sites whose owners are known before constructing the encoder."""
        from emperor.compression import CompressionConfig
        from emperor.layers import (
            LayerStackConfig,
            RecurrentCompositionConfig,
            RecurrentIterationSchedule,
        )
        from emperor.neuron import NeuronClusterConfig

        output = SupervisionSite.OUTPUT
        if output in settings:
            SupervisionPlan.validate_site(
                output, settings[output], hidden_dim=width, num_classes=classes
            )
        if not stages:
            return

        slot = SupervisionSite.SLOT
        if slot in settings:
            compressors = [c for c in stages if isinstance(c, CompressionConfig)]
            if compressors and all(c.max_slots is not None for c in compressors):
                SupervisionPlan.validate_site(
                    slot,
                    settings[slot],
                    hidden_dim=width,
                    slot_budget=max(c.slot_budget for c in compressors),
                )

        outer = stages[0]
        if isinstance(outer, NeuronClusterConfig):
            neuron = outer.neuron_config
            nucleus = neuron.nucleus_config if neuron is not None else None
            if nucleus is not None and nucleus.model_config is not None:
                outer = nucleus.model_config
        block_sites = (
            SupervisionSite.LAYER,
            SupervisionSite.BLOCK,
            SupervisionSite.STACK,
        )
        outer_groups = [
            (site, settings[site]) for site in block_sites if site in settings
        ]
        recurrent = SupervisionSite.RECURRENT
        for stage in stages:
            groups = outer_groups.copy() if stage is outer else []
            if isinstance(stage, RecurrentCompositionConfig):
                if recurrent in settings:
                    groups.append((recurrent, settings[recurrent]))
                if stage.supervision_configs:
                    groups.append((recurrent, tuple(stage.supervision_configs)))
                block = getattr(stage, "block_config", None) or getattr(
                    stage, "high_block_config", None
                )
                groups.extend(cls.stack_settings(block))
            elif stage is outer and isinstance(stage, LayerStackConfig):
                groups.extend(cls.stack_settings(stage))
            else:
                continue
            # A named setting on a reused owner may select only one of its
            # instances. Leave those checks to binding against actual paths.
            window = None
            for site, terms in groups:
                wildcard = tuple(term for term in terms if term.path in (None, "*"))
                if not wildcard:
                    continue
                if isinstance(stage, RecurrentCompositionConfig) and window is None:
                    cls.VALIDATOR.validate_recurrence(stage, site)
                    if (
                        stage.initial_iterations is None
                        or stage.iteration_increment is None
                    ):
                        continue
                    window = RecurrentIterationSchedule.describe(stage)
                SupervisionPlan.validate_site(
                    site, wildcard, hidden_dim=width, window=window
                )


@dataclass(frozen=True, kw_only=True)
class SupervisionRuntime:
    supervision: EncoderSupervisionConfig | None = None


def supervision_settings(
    config: ModelConfig,
    *,
    output: _Objectives
    | list[SupervisionConfig]
    | SupervisionGroupConfig
    | None = None,
) -> dict[SupervisionSite, _Objectives]:
    supervision: object = getattr(config.experiment_config, "supervision", None)
    if supervision is not None and not isinstance(
        supervision, EncoderSupervisionConfig
    ):
        raise TypeError(
            "experiment_config.supervision requires EncoderSupervisionConfig."
        )
    settings = supervision.settings() if supervision is not None else {}
    if output is not None:
        if SupervisionSite.OUTPUT in settings:
            raise ValueError(
                "Output supervision supplied on both the task and the encoder."
            )
        settings[SupervisionSite.OUTPUT] = SupervisionConfig.resolve_many(
            output, location="output"
        )
    return settings


def supervision_requested(values: Mapping[str, object], source: ModuleType) -> bool:
    return any(
        values.get(key.lower(), getattr(source, key)) is not None
        for key in getattr(source, "_SUPERVISION_FIELDS", ())
    )


_TEXT_SITES = (
    SupervisionSite.OUTPUT,
    SupervisionSite.LAYER,
    SupervisionSite.STACK,
    SupervisionSite.LINEAR,
    SupervisionSite.BLOCK,
    SupervisionSite.RECURRENT,
    SupervisionSite.NEURON,
)


def _available_objectives(
    site: SupervisionSite, *, image: bool
) -> tuple[SupervisionOptions, ...]:
    if site is SupervisionSite.ROUTER:
        return (SupervisionOptions.SIMILARITY_PRESERVING_ROUTING,)
    if site is SupervisionSite.SLOT:
        return (
            SupervisionOptions.EMBEDDING_RECONSTRUCTION,
            SupervisionOptions.RELATIONAL_DISTILLATION,
        )
    options = [
        SupervisionOptions.EMBEDDING_RECONSTRUCTION,
        SupervisionOptions.RELATIONAL_DISTILLATION,
        SupervisionOptions.DIFFICULTY_PREDICTION,
    ]
    if site is not SupervisionSite.OUTPUT:
        options.append(SupervisionOptions.FUTURE_PREDICTION)
    if image:
        options.append(SupervisionOptions.JACOBIAN_MATCHING)
        if site is not SupervisionSite.LINEAR:
            options.append(SupervisionOptions.CLASSIFICATION_CONSISTENCY)
            if site is SupervisionSite.OUTPUT:
                options.append(SupervisionOptions.AUXILIARY_TASK_DISCOVERY)
            else:
                options.append(SupervisionOptions.IMPROVEMENT_PREDICTION)
        if site not in (SupervisionSite.STACK, SupervisionSite.LINEAR):
            options.append(SupervisionOptions.COMPRESSION_DISTILLATION)
        if site is SupervisionSite.NEURON:
            options.append(SupervisionOptions.NEURON_COOPERATION)
    return tuple(options)


def _site_conditions(
    namespace: dict[str, Any], site: SupervisionSite, *, image: bool
) -> dict[str, tuple[object, ...]]:
    conditions: dict[str, tuple[object, ...]] = {"SEQUENCE_EXPANSION_FLAG": (False,)}
    if image:
        conditions["OBJECTIVE"] = (
            ImageClassificationReconstructionObjective.RECONSTRUCTION,
            ImageClassificationReconstructionObjective.BOTH,
        )
    else:
        for key in (
            "HIERARCHICAL_EMBEDDING_FLAG",
            "CONTEXTUAL_EMBEDDING_FLAG",
            "HIERARCHICAL_MASKED_WORD_FLAG",
            "CAUSAL_ATTENTION_MASK_FLAG",
        ):
            if key in namespace and key not in namespace.get(
                "CONFIG_SCHEMA_SKIP_KEYS", ()
            ):
                conditions[key] = (False,)
    if "CONTINUATION_LENGTH" in namespace and site is not SupervisionSite.LINEAR:
        for key in (
            "SEQUENCE_EXPANSION_FLAG",
            "HIERARCHICAL_EMBEDDING_FLAG",
            "HIERARCHICAL_MASKED_WORD_FLAG",
        ):
            conditions.pop(key, None)
    if site is SupervisionSite.RECURRENT:
        conditions["RECURRENT_FLAG"] = (True,)
    if site is SupervisionSite.NEURON:
        conditions["CLUSTER_FLAG"] = (True,)
    return conditions


def declare_supervision_options(namespace: dict[str, Any]) -> None:
    """Keep shorthand settings and the native group on one configuration branch per site."""
    image = namespace["__name__"].startswith("models.vit.")
    sites = tuple(SupervisionSite) if image else _TEXT_SITES
    annotations = namespace["__annotations__"]
    applicability = namespace.setdefault("CONFIG_FIELD_APPLICABILITY", {})
    enum_choices = namespace.setdefault("_CONFIG_ENUM_CHOICES", {})
    object_types = namespace.setdefault("_CONFIG_OBJECT_TYPES", {})
    fields: list[str] = []
    for site in sites:
        prefix = f"{site.name}_SUPERVISION"
        section = Section(("Supervision", site.name.title()))
        controls = _site_conditions(namespace, site, image=image)
        group = f"{prefix}_CONFIGS"
        namespace[group] = None
        fields.append(group)
        annotations[group] = Annotated[SupervisionGroupConfig | None, section]
        object_types[group] = supervision_config_types()
        applicability[group] = controls
        # A raw projection needs an explicit path.
        if site is SupervisionSite.LINEAR:
            continue
        selector = f"{prefix}_OPTION"
        choices = _available_objectives(site, image=image)
        enum_choices[selector] = choices
        applicability[group] = {**controls, selector: (None,)}
        if site is SupervisionSite.ROUTER:
            enum_choices[f"{prefix}_LOSS"] = (SupervisionLossOptions.MSE,)
        elif site is SupervisionSite.SLOT:
            enum_choices[f"{prefix}_LOSS"] = (
                EmbeddingReconstructionSupervisionConfig.VALIDATOR.LOSSES
            )
        elif not image:
            enum_choices[f"{prefix}_LOSS"] = tuple(
                loss
                for loss in SupervisionLossOptions
                if loss
                not in (
                    SupervisionLossOptions.KL_DIVERGENCE,
                    SupervisionLossOptions.JS_DIVERGENCE,
                    SupervisionLossOptions.CROSS_ENTROPY,
                )
            )
        for suffix, annotation in (
            ("OPTION", Annotated[SupervisionOptions | None, section]),
            ("WEIGHT", Annotated[float | None, section]),
            ("LOSS", Annotated[SupervisionLossOptions | None, section]),
        ):
            key = f"{prefix}_{suffix}"
            fields.append(key)
            namespace[key] = None
            annotations[key] = annotation
            applicability[key] = controls if key == selector else {selector: choices}
    namespace["_SUPERVISION_FIELDS"] = tuple(fields)
    namespace["_SUPERVISION_SITES"] = sites


def supervision_updates(
    values: dict[str, Any], source: ModuleType
) -> dict[str, EncoderSupervisionConfig | None]:
    """Pop exactly the fields declared by this package, preserving omitted owners."""
    raw = {
        key.lower(): values.pop(key.lower(), getattr(source, key))
        for key in source._SUPERVISION_FIELDS
    }
    if all(value is None for value in raw.values()):
        return {"supervision": None}
    image = source.__name__.startswith("models.vit.")
    configured: dict[str, _Objectives] = {}
    for site in source._SUPERVISION_SITES:
        prefix = f"{site.name.lower()}_supervision"
        group = f"{prefix}_configs"
        objectives = SupervisionConfig.resolve_many(
            raw[group],
            option=raw.get(f"{prefix}_option"),
            weight=raw.get(f"{prefix}_weight"),
            loss=raw.get(f"{prefix}_loss"),
            location=prefix,
            shorthand_scope=MaskingScopeOptions.LOCAL
            if site is SupervisionSite.SLOT
            else MaskingScopeOptions.INPUT,
        )
        if not objectives:
            continue
        allowed = _available_objectives(site, image=image)
        for objective in objectives:
            if objective.option not in allowed:
                raise ValueError(
                    f"{prefix} does not support {objective.option} in this package."
                )
            if site is SupervisionSite.LINEAR and objective.path == "*":
                raise ValueError(f"{prefix} requires a named path to a projection.")
            if site is SupervisionSite.SLOT and (
                objective.mask_config is None
                or objective.mask_config.scope is not MaskingScopeOptions.LOCAL
            ):
                raise ValueError(
                    f"{prefix} requires a local mask (scope=LOCAL) for slot alignment."
                )
        configured[group] = objectives
    return {
        "supervision": EncoderSupervisionConfig(**configured) if configured else None
    }
