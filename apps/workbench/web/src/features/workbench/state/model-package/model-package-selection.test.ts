import { configFieldSectionFixture } from "../../../../../tests/fixtures/config-sections";
import { describe, expect, it } from "vitest";
import {
  deriveModelPackageSelection,
} from "@/features/workbench/state/model-package/model-package-selection";
import type { ConfigField, Dataset, Preset } from "@/lib/api/models";
import { configSectionsFields } from "@/lib/config";
import {
  applicableConfigFields,
  runtimeDefaultsEditor,
} from "@/features/workbench/state/runtime-defaults/runtime-defaults";
import { type ConfigSnapshot } from "@/lib/config-snapshots";

function field(overrides: Partial<ConfigField> & Pick<ConfigField, "key">): ConfigField {
  const section = overrides.section ?? "General";
  return {
    key: overrides.key,
    configKey: overrides.configKey ?? overrides.key.toUpperCase(),
    flag: overrides.flag ?? `--${overrides.key.replace(/_/g, "-")}`,
    label: overrides.label ?? overrides.key,
    section,
    ...configFieldSectionFixture(overrides.sectionPath ?? [section || "General"]),
    sectionPath: overrides.sectionPath ?? [section || "General"],
    type: overrides.type ?? "int",
    default: overrides.default ?? 0,
    nullable: overrides.nullable ?? false,
    choices: overrides.choices ?? [],
    applicableWhen: overrides.applicableWhen ?? [],
    locked: overrides.locked ?? false,
    lockedValue: overrides.lockedValue,
    lockedReason: overrides.lockedReason,
  };
}

function dataset(name: string): Dataset {
  return {
    name,
    label: name,
    inputDim: 8,
    outputDim: 2,
  };
}

function preset(name: string, description = ""): Preset {
  return {
    name,
    label: name,
    description,
  };
}

function snapshot(overrides: Partial<ConfigSnapshot> & Pick<ConfigSnapshot, "id">): ConfigSnapshot {
  return {
    id: overrides.id,
    name: overrides.name ?? overrides.id,
    modelType: overrides.modelType ?? "linears",
    model: overrides.model ?? "linear",
    preset: overrides.preset ?? "baseline",
    overrides: overrides.overrides ?? {},
    createdAt: overrides.createdAt ?? "2026-06-01T00:00:00.000Z",
  };
}

describe("target selection", () => {
  it("keeps a supervision group or one objective only while its site is active", () => {
    const option = "RECURRENT_SUPERVISION_OPTION";
    const configs = "RECURRENT_SUPERVISION_CONFIGS";
    const weight = "RECURRENT_SUPERVISION_WEIGHT";
    const recurrent = [{ key: "RECURRENT_FLAG", values: [true] }];
    const choices = ["FUTURE_PREDICTION"];
    const schema = [
      field({ key: "RECURRENT_FLAG", type: "bool", default: false }),
      { ...field({ key: option, nullable: true, type: "enum", choices, applicableWhen: recurrent }), default: null },
      field({ key: configs, type: "json", applicableWhen: [...recurrent, { key: option, values: [null] }] }),
      field({ key: weight, type: "float", applicableWhen: [{ key: option, values: choices }] }),
    ];
    const grouped = {
      RECURRENT_FLAG: "true",
      [configs]: JSON.stringify({
        type: "SupervisionGroupConfig",
        configs: [{ type: "FuturePredictionSupervisionConfig", weight: 0.05 }],
      }),
    };
    const single = { RECURRENT_FLAG: "true", [option]: choices[0], [weight]: "0.025" };
    expect(applicableConfigFields(schema, {}).map((entry) => entry.key)).toEqual(["RECURRENT_FLAG"]);
    expect(runtimeDefaultsEditor.replace(schema, grouped)).toEqual(grouped);
    expect(runtimeDefaultsEditor.normalize(schema, { ...grouped, ...single })).toEqual(single);
    expect(runtimeDefaultsEditor.normalize(schema, { ...grouped, RECURRENT_FLAG: "false" }))
      .toEqual({ RECURRENT_FLAG: "false" });
  });

  it("only keeps ViT supervision defaults for reconstruction-enabled joint tasks", () => {
    const option = "OUTPUT_SUPERVISION_OPTION";
    const configs = "LAYER_SUPERVISION_CONFIGS";
    const reconstruct = [{ key: "OBJECTIVE", values: ["RECONSTRUCTION", "BOTH"] }];
    const schemaFields = [
      field({ key: "OBJECTIVE", type: "enum", default: "BOTH" }),
      field({ key: option, type: "enum", applicableWhen: reconstruct }),
      field({ key: configs, type: "json", applicableWhen: reconstruct }),
    ];
    function visible(experimentTask: string, objective: string) {
      const { configFields } = deriveModelPackageSelection({
        schemaFields, configSnapshots: [], experimentTask,
        selectedModelType: "vit", selectedModel: "linear", selectedPreset: "baseline",
      });
      return applicableConfigFields(configFields, { OBJECTIVE: objective }).map((entry) => entry.key);
    }
    const joint = "image-classification-reconstruction";
    expect(visible(joint, "BOTH")).toEqual(["OBJECTIVE", option, configs]);
    expect(visible(joint, "CLASSIFICATION")).toEqual(["OBJECTIVE"]);
    expect(visible("image-classification", "BOTH")).toEqual([]);
    expect(visible("masked-image-pretraining", "RECONSTRUCTION")).toEqual([]);
  });

  it("scopes ViT readouts to the image task and active objective", () => {
    const reconstruct = [{ key: "OBJECTIVE", values: ["RECONSTRUCTION", "BOTH"] }];
    const schemaFields = [
      field({ key: "OBJECTIVE", type: "enum", default: "BOTH" }),
      field({ key: "CLASSIFIER_HEAD_OPTION", applicableWhen: [
        { key: "OBJECTIVE", values: ["CLASSIFICATION", "BOTH"] },
      ] }),
      field({ key: "RECONSTRUCTION_LOSS_WEIGHT", applicableWhen: [
        { key: "OBJECTIVE", values: ["BOTH"] },
      ] }),
      field({ key: "MASK_RATIO", applicableWhen: reconstruct }),
      field({ key: "RECONSTRUCTION_HEAD_OPTION", applicableWhen: reconstruct }),
      field({ key: "RECONSTRUCTION_HEAD_BANK_SIZE", applicableWhen: [
        { key: "RECONSTRUCTION_HEAD_OPTION", values: ["ADAPTIVE_LINEAR"] },
      ] }),
    ];
    function visible(experimentTask: string, overrides: Record<string, string> = {}) {
      const { configFields } = deriveModelPackageSelection({
        schemaFields, configSnapshots: [], experimentTask,
        selectedModelType: "vit", selectedModel: "linear", selectedPreset: "baseline",
      });
      return applicableConfigFields(configFields, overrides).map((entry) => entry.key).sort();
    }
    const joint = "image-classification-reconstruction";
    const adaptive = { RECONSTRUCTION_HEAD_OPTION: "ADAPTIVE_LINEAR" };
    expect(visible(joint, { OBJECTIVE: "CLASSIFICATION" })).toEqual([
      "CLASSIFIER_HEAD_OPTION", "OBJECTIVE",
    ]);
    expect(visible(joint, { OBJECTIVE: "RECONSTRUCTION" })).toEqual([
      "MASK_RATIO", "OBJECTIVE", "RECONSTRUCTION_HEAD_OPTION",
    ]);
    expect(visible(joint, adaptive)).toEqual(schemaFields.map((f) => f.key).sort());
    expect(visible("masked-image-pretraining", adaptive)).toEqual([
      "MASK_RATIO", "RECONSTRUCTION_HEAD_BANK_SIZE", "RECONSTRUCTION_HEAD_OPTION",
    ]);
    expect(visible("image-classification")).toEqual([]);
  });

  it("removes stale ViT task settings from inspection and training overrides", () => {
    const saved = {
      HIDDEN_DIM: "32",
      OBJECTIVE: "BOTH",
      MASK_RATIO: "0.25",
      OUTPUT_SUPERVISION_OPTION: "EMBEDDING_RECONSTRUCTION",
      LAYER_SUPERVISION_CONFIGS: '{"type":"SupervisionGroupConfig","configs":[]}',
      MIXED_IMAGE_SOURCES: "mnist,cifar10",
      MIXED_IMAGE_HEAD_OPTION: "ADAPTIVE_LINEAR",
      OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS: "3",
    };
    const overridesFor = (experimentTask: string) => {
      const { configFields } = deriveModelPackageSelection({
        schemaFields: Object.keys(saved).map((key) => field({ key })),
        configSnapshots: [],
        experimentTask,
        selectedModelType: "vit",
        selectedModel: "linear_adaptive",
        selectedPreset: "baseline",
      });
      return runtimeDefaultsEditor.normalize(configFields, saved);
    };
    expect(overridesFor("image-classification")).toEqual({ HIDDEN_DIM: "32" });
    expect(overridesFor("mixed-image-classification")).toEqual({
      HIDDEN_DIM: "32",
      MIXED_IMAGE_SOURCES: "mnist,cifar10",
      MIXED_IMAGE_HEAD_OPTION: "ADAPTIVE_LINEAR",
      OUTPUT_WEIGHT_MIXTURE_NUM_EXPERTS: "3",
    });
  });

  it("restricts stopping choices to the selected task and clears stale fields", () => {
    const selector = "CLUSTER_STOPPING_OPTION";
    const threshold = "CLUSTER_STOPPING_DISTANCE_THRESHOLD";
    const settings = { [selector]: "CONTINUOUS_STABILITY", [threshold]: "0.01" };
    function fields(experimentTask: string) {
      return deriveModelPackageSelection({
        schemaFields: [
          field({ key: selector, choices: ["RAVEN", "CONTINUOUS_STABILITY"] }),
          field({ key: threshold, applicableWhen: [{ key: selector, values: ["CONTINUOUS_STABILITY"] }] }),
        ],
        configSnapshots: [],
        selectedModelType: "linears",
        selectedModel: "linear",
        selectedPreset: "baseline",
        experimentTask,
      }).configFields;
    }
    const masked = fields("masked-image-pretraining");
    expect(masked.find((entry) => entry.key === selector)?.choices).toEqual(["CONTINUOUS_STABILITY"]);
    expect(runtimeDefaultsEditor.replace(masked, settings)).toEqual(settings);
    const classifier = fields("image-classification");
    expect(classifier.find((entry) => entry.key === selector)?.choices).toEqual(["RAVEN"]);
    expect(runtimeDefaultsEditor.replace(classifier, settings)).toEqual({});
    const joint = fields("image-classification-reconstruction");
    expect(joint.some((entry) => entry.key === selector)).toBe(false);
    expect(runtimeDefaultsEditor.replace(joint, settings)).toEqual({});
  });

  it("derives target, preset, dataset, and config counts", () => {
    const state = deriveModelPackageSelection({
      datasets: [dataset("Mnist"), dataset("Cifar10")],
      presets: [preset("baseline"), preset("fast", "Fast preset")],
      schemaFields: [
        field({ key: "hidden_dim", section: "Model" }),
        field({
          key: "layer_norm",
          label: "Layer Norm",
          section: "Preset",
          locked: true,
          lockedValue: true,
        }),
        field({ key: "dropout", section: "" }),
      ],
      configSnapshots: [
        snapshot({ id: "fast", preset: "fast" }),
        snapshot({ id: "baseline", preset: "baseline" }),
        snapshot({ id: "other-preset", preset: "rare" }),
        snapshot({ id: "other-model", model: "bert", preset: "fast" }),
      ],
      selectedModelType: "linears",
      selectedModel: "linear",
      selectedPreset: "fast",
    });

    expect(state.datasetNames).toEqual(["Mnist", "Cifar10"]);
    expect(state.presetNames).toEqual(["baseline", "fast"]);
    expect(state.selectedPresetMeta?.description).toBe("Fast preset");
    expect(state.configSections.map((section) => section.title)).toEqual([
      "Model",
      "Preset",
      "General",
    ]);
    expect(state.configFields.map((configField) => configField.key)).toEqual([
      "hidden_dim",
      "layer_norm",
      "dropout",
    ]);
    expect(state.presetOwnedFieldCount).toBe(1);
    expect(state.fieldCount).toBe(3);
    expect(state.modelConfigSnapshots.map((item) => item.id)).toEqual([
      "fast",
      "baseline",
      "other-preset",
    ]);
    expect(state.modelConfigSnapshotGroups).toEqual([
      { preset: "baseline", snapshots: [snapshot({ id: "baseline", preset: "baseline" })] },
      { preset: "fast", snapshots: [snapshot({ id: "fast", preset: "fast" })] },
      { preset: "rare", snapshots: [snapshot({ id: "other-preset", preset: "rare" })] },
    ]);
  });

  it("preserves recurrent controller schema sections from config comments", () => {
    const state = deriveModelPackageSelection({
      datasets: [],
      presets: [],
      schemaFields: [
        field({
          key: "recurrent_flag",
          section: "Recurrent Layer Options",
          type: "bool",
        }),
        field({
          key: "recurrent_layer_norm_position",
          section: "Recurrent Layer Options",
          type: "enum",
          default: "DISABLED",
          choices: ["DISABLED", "BEFORE", "DEFAULT", "AFTER"],
        }),
        field({
          key: "recurrent_gate_stack_hidden_dim",
          section: "Recurrent Gate Stack Options",
        }),
        field({
          key: "recurrent_halting_threshold",
          section: "Recurrent Halting Options",
          type: "float",
        }),
      ],
      configSnapshots: [],
      selectedModelType: "linears",
      selectedModel: "linear",
      selectedPreset: "baseline",
    });

    expect(state.configSections.map((section) => section.title)).toEqual([
      "Recurrent Layer Options",
      "Recurrent Gate Stack Options",
      "Recurrent Halting Options",
    ]);
    expect(configSectionsFields(state.configSections).map((field) => field.key))
      .toEqual([
        "recurrent_flag",
        "recurrent_layer_norm_position",
        "recurrent_gate_stack_hidden_dim",
        "recurrent_halting_threshold",
      ]);
    expect(
      configSectionsFields(state.configSections).map(
        (configField) => configField.section,
      ),
    ).toEqual([
      "Recurrent Layer Options",
      "Recurrent Layer Options",
      "Recurrent Gate Stack Options",
      "Recurrent Halting Options",
    ]);
  });

  it("builds nested config sections from backend section paths", () => {
    const state = deriveModelPackageSelection({
      datasets: [],
      presets: [],
      schemaFields: [
        field({
          key: "recurrent_flag",
          section: "Recurrent Layer Options",
          ...configFieldSectionFixture(["Recurrent Layer Options"]),
          sectionPath: ["Recurrent Layer Options"],
        }),
        field({
          key: "recurrent_stack_gate_flag",
          section: "Recurrent Gate Options",
          ...configFieldSectionFixture(["Recurrent Layer Options", "Recurrent Gate Options"]),
          sectionPath: ["Recurrent Layer Options", "Recurrent Gate Options"],
        }),
        field({
          key: "recurrent_gate_stack_hidden_dim",
          section: "Recurrent Gate Stack Options",
          ...configFieldSectionFixture([
            "Recurrent Layer Options",
            "Recurrent Gate Options",
            "Recurrent Gate Stack Options",
          ]),
          sectionPath: [
            "Recurrent Layer Options",
            "Recurrent Gate Options",
            "Recurrent Gate Stack Options",
          ],
        }),
      ],
      configSnapshots: [],
      selectedModelType: "linears",
      selectedModel: "linear",
      selectedPreset: "baseline",
    });

    expect(state.configSections).toHaveLength(1);
    expect(state.configSections[0].title).toBe("Recurrent Layer Options");
    expect(state.configSections[0].children?.[0].title).toBe(
      "Recurrent Gate Options",
    );
    expect(state.configSections[0].children?.[0].children?.[0].title).toBe(
      "Recurrent Gate Stack Options",
    );
    expect(configSectionsFields(state.configSections).map((item) => item.key))
      .toEqual([
        "recurrent_flag",
        "recurrent_stack_gate_flag",
        "recurrent_gate_stack_hidden_dim",
      ]);
  });
});
