from __future__ import annotations

from model_runtime.inspection import ConfigurationSchema, SearchSpace

from emperor_workbench.api.v1.model_packages._config_sections import (
    configuration_section_metadata,
)
from emperor_workbench.api.v1.model_packages._contracts import (
    ConfigFieldConditionResponse,
    ConfigFieldResponse,
    ConfigSchemaResponse,
    DatasetGroupResponse,
    DatasetResponse,
    DatasetsResponse,
    GateCompositionResponse,
    ModelIdentityResponse,
    ModelsResponse,
    MonitorOptionResponse,
    MonitorsResponse,
    PresetResponse,
    PresetsResponse,
    SearchAxisResponse,
    SearchSpaceResponse,
)
from emperor_workbench.api.v1.model_packages._flat_controls import (
    has_flat_config_controls,
)
from emperor_workbench.model_packages import (
    ModelMetadata,
    ModelPackageIdentity,
)


def models_response(
    identities: tuple[ModelPackageIdentity, ...],
) -> ModelsResponse:
    return ModelsResponse(
        models=[
            ModelIdentityResponse(
                modelType=identity.model_type,
                model=identity.model,
            )
            for identity in identities
        ]
    )


def presets_response(
    identity: ModelPackageIdentity,
    metadata: ModelMetadata,
) -> PresetsResponse:
    return PresetsResponse(
        modelType=identity.model_type,
        model=identity.model,
        presets=[
            PresetResponse(
                name=preset.name,
                label=preset.label,
                description=preset.description,
            )
            for preset in metadata.presets
        ],
    )


def datasets_response(
    identity: ModelPackageIdentity,
    metadata: ModelMetadata,
) -> DatasetsResponse:
    return DatasetsResponse(
        modelType=identity.model_type,
        model=identity.model,
        defaultExperimentTask=metadata.default_experiment_task,
        datasetGroups=[
            DatasetGroupResponse(
                experimentTask=group.experiment_task,
                label=group.label,
                historical=group.historical,
                datasets=[
                    DatasetResponse(
                        name=dataset.name,
                        label=dataset.label,
                        inputDim=dataset.input_dim,
                        outputDim=dataset.output_dim,
                    )
                    for dataset in group.datasets
                ],
            )
            for group in metadata.dataset_groups
        ],
    )


def monitors_response(
    identity: ModelPackageIdentity,
    metadata: ModelMetadata,
) -> MonitorsResponse:
    return MonitorsResponse(
        modelType=identity.model_type,
        model=identity.model,
        monitors=[
            MonitorOptionResponse(
                name=monitor.name,
                label=monitor.label,
                description=monitor.description,
                kinds=list(monitor.kinds),
                defaultEnabled=monitor.default_enabled,
            )
            for monitor in metadata.monitors
        ],
    )


_CONFIG_LABELS = {
    "CLUSTER_HALTING_OPTION": "Weighted halting",
    "CLUSTER_HALTING_MODEL_OPTION": "Gate projection",
    "CLUSTER_HALTING_MODEL_CONFIG": "Gate template",
    "CLUSTER_HALTING_MODEL_GENERATOR_WIDTH": "Generator width",
    "CLUSTER_HALTING_MODEL_GENERATOR_DEPTH": "Generator depth",
    "CLUSTER_NUCLEUS_ACCELERATION_THRESHOLD": "Nucleus acceleration threshold",
    "CLUSTER_STOPPING_OPTION": "Cluster stopping",
    "CLUSTER_STOPPING_MIN_STEPS": "First eligible round",
    "CLUSTER_STOPPING_ENTROPY_THRESHOLD": "Entropy threshold",
    "CLUSTER_STOPPING_INITIAL_THRESHOLD": "Initial confidence",
    "CLUSTER_STOPPING_AGREEMENT_STEPS": "Agreement steps",
    "CLUSTER_STOPPING_DISCOUNT": "Threshold discount",
    "CLUSTER_STOPPING_SMOOTHING": "Threshold smoothing",
    "DECODER_TOKEN_KL_THRESHOLD": "Token KL threshold",
    "CLUSTER_STOPPING_SCALE": "Logit scale",
    "CLUSTER_STOPPING_THRESHOLD": "Confidence threshold",
    "CLUSTER_STOPPING_CONFIDENCE_THRESHOLD": "Minimum confidence",
    "CLUSTER_STOPPING_JS_THRESHOLD": "Mean JS threshold",
    "CLUSTER_STOPPING_WINDOW": "Answer window",
    "CLUSTER_STOPPING_DISTANCE_THRESHOLD": "Reconstruction MSE threshold",
    "CLUSTER_STOPPING_KL_THRESHOLD": "KL threshold",
    "CLUSTER_ENTRY_TOP_K": "Entry top-k",
    "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG": "Entry projection (JSON)",
    "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG": "Terminal projection (JSON)",
    "CLUSTER_TERMINAL_ROUTER_OPTION": "Terminal router",
    "CLUSTER_TERMINAL_CENTROID_GAIN": "Centroid gain",
    "CLUSTER_TERMINAL_CENTROID_RETENTION": "Centroid retention",
    "CLUSTER_TERMINAL_BALANCING_OPTION": "Terminal balancing",
    "CLUSTER_TERMINAL_BALANCING_GAIN": "Balancing gain",
    "CLUSTER_TERMINAL_DERIVATIVE_GAIN": "Derivative gain",
    "CLUSTER_TERMINAL_SQUARE_ROOT": "Square root decay",
    "CLUSTER_TERMINAL_HISTOGRAM_BINS": "Histogram bins",
    "CLUSTER_TERMINAL_SELECTION_OPTION": "Terminal selection",
    "CLUSTER_TERMINAL_PRICE_ITERATIONS": "Price iterations",
    "CLUSTER_TERMINAL_TRANSPORT_PROBABILITY": "Transport probability",
    "CLUSTER_TERMINAL_TRANSPORT_TEMPERATURE": "Transport temperature",
    "CLUSTER_TERMINAL_TRANSPORT_SOFTMAX": "Transport softmax",
    "CLUSTER_HALTING_OWNER": "Route ACT owner",
    "RECURRENT_HALTING_MODEL_OPTION": "Nucleus ACT predictor",
    "CLUSTER_RESIDUAL_QUERY_MODEL_OPTION": "Route history query",
    "FEEDBACK_OPTION": "Neuron feedback",
    "UPDATE_OPTION": "Neuron update",
}


def _config_label(key: str) -> str:
    return _CONFIG_LABELS.get(key, key.lower().replace("_", " "))


def config_schema_response(schema: ConfigurationSchema) -> ConfigSchemaResponse:
    section_metadata = configuration_section_metadata(
        schema.fields, model_type=schema.identity.model_type
    )
    fields_by_key = {field.key: field for field in schema.fields}
    return ConfigSchemaResponse(
        modelType=schema.identity.model_type,
        model=schema.identity.model,
        fields=[
            ConfigFieldResponse(
                preserveExplicit=field.preserve_explicit,
                gateParent=field.gate_parent,
                gateActivationSource=field.gate_activation_source,
                gateCompositions=[
                    GateCompositionResponse(
                        name=choice.name,
                        parallel=choice.parallel,
                        valueActivation=choice.value_activation,
                        gateActivation=choice.gate_activation,
                        operation=choice.operation,
                    )
                    for choice in field.gate_compositions
                ],
                key=field.key,
                configKey=field.key,
                flag=field.flag,
                label=_config_label(field.key),
                section=field.section_path[-1],
                sectionPath=list(field.section_path),
                sectionIdPath=section_metadata[field.section_path][0],
                sectionControlFieldKey=section_metadata[field.section_path][1],
                description=field.description,
                type=field.value_type,
                hasFlatControls=has_flat_config_controls(field, fields_by_key),
                default=field.default,
                nullable=field.nullable,
                choices=list(field.choices),
                applicableWhen=[
                    ConfigFieldConditionResponse(
                        key=condition.key,
                        values=list(condition.values),
                    )
                    for condition in field.applicable_when
                ],
                maximum=field.maximum,
                locked=field.locked,
                lockedValue=field.locked_value,
                lockedReason=field.locked_reason,
            )
            for field in schema.fields
        ],
    )


def search_space_response(search_space: SearchSpace) -> SearchSpaceResponse:
    return SearchSpaceResponse(
        modelType=search_space.identity.model_type,
        model=search_space.identity.model,
        preset=search_space.preset,
        axes=[
            SearchAxisResponse(
                key=axis.key,
                configKey=axis.key,
                searchKey=axis.search_key,
                label=_config_label(axis.key),
                section=axis.section,
                type=axis.value_type,
                values=list(axis.values),
                locked=axis.locked,
                lockedValue=axis.locked_value,
                lockedReason=axis.locked_reason,
                lockedByPresets=list(axis.locked_by_presets),
                lockReasons=list(axis.lock_reasons),
            )
            for axis in search_space.axes
        ],
    )


__all__ = [
    "config_schema_response",
    "datasets_response",
    "models_response",
    "monitors_response",
    "presets_response",
    "search_space_response",
]
