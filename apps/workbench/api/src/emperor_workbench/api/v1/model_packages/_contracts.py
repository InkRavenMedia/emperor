from __future__ import annotations

from pydantic import Field

from emperor_workbench.api.v1._base_contracts import ApiResponseModel, ConfigValue


class ModelIdentityResponse(ApiResponseModel):
    modelType: str
    model: str


class ModelsResponse(ApiResponseModel):
    models: list[ModelIdentityResponse]


class PresetResponse(ApiResponseModel):
    name: str
    label: str
    description: str


class PresetsResponse(ApiResponseModel):
    modelType: str
    model: str
    presets: list[PresetResponse]


class DatasetResponse(ApiResponseModel):
    name: str
    label: str
    inputDim: int
    outputDim: int


class DatasetGroupResponse(ApiResponseModel):
    experimentTask: str
    label: str
    datasets: list[DatasetResponse]
    historical: bool = False


class DatasetsResponse(ApiResponseModel):
    modelType: str
    model: str
    defaultExperimentTask: str
    datasetGroups: list[DatasetGroupResponse]


class MonitorOptionResponse(ApiResponseModel):
    name: str
    label: str
    description: str
    kinds: list[str]
    defaultEnabled: bool = False


class MonitorsResponse(ApiResponseModel):
    modelType: str
    model: str
    monitors: list[MonitorOptionResponse]


class ConfigFieldConditionResponse(ApiResponseModel):
    key: str
    values: list[ConfigValue]


class GateCompositionResponse(ApiResponseModel):
    name: str
    parallel: bool
    valueActivation: str | None
    gateActivation: str | None
    operation: str | None


class ConfigFieldResponse(ApiResponseModel):
    preserveExplicit: bool = False
    gateParent: str | None = None
    gateActivationSource: str | None = None
    gateCompositions: list[GateCompositionResponse] = Field(default_factory=list)
    key: str
    configKey: str
    flag: str
    label: str
    section: str
    sectionPath: list[str] = Field(min_length=1)
    sectionIdPath: list[str] = Field(min_length=1)
    sectionControlFieldKey: str | None
    description: str = ""
    type: str
    hasFlatControls: bool
    default: ConfigValue
    nullable: bool
    choices: list[ConfigValue]
    applicableWhen: list[ConfigFieldConditionResponse]
    maximum: int | float | None = None
    locked: bool = False
    lockedValue: ConfigValue = None
    lockedReason: str = ""


class ConfigSchemaResponse(ApiResponseModel):
    modelType: str
    model: str
    fields: list[ConfigFieldResponse]


class SearchAxisResponse(ApiResponseModel):
    key: str
    configKey: str
    searchKey: str
    label: str
    section: str
    type: str
    values: list[ConfigValue]
    locked: bool = False
    lockedValue: ConfigValue = None
    lockedReason: str = ""
    lockedByPresets: list[str] = Field(default_factory=list)
    lockReasons: list[str] = Field(default_factory=list)


class SearchSpaceResponse(ApiResponseModel):
    modelType: str
    model: str
    preset: str | None = None
    axes: list[SearchAxisResponse]


__all__ = [
    "ConfigFieldConditionResponse",
    "ConfigFieldResponse",
    "ConfigSchemaResponse",
    "DatasetGroupResponse",
    "DatasetResponse",
    "DatasetsResponse",
    "ModelIdentityResponse",
    "ModelsResponse",
    "MonitorOptionResponse",
    "MonitorsResponse",
    "PresetResponse",
    "PresetsResponse",
    "SearchAxisResponse",
    "SearchSpaceResponse",
]
