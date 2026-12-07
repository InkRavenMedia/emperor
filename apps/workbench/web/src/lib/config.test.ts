import { configFieldSectionFixture } from "../../tests/fixtures/config-sections";
import { describe, expect, it } from "vitest";

import {
  boundaryModelFieldGroups,
  configFieldSelectOptions,
  defaultConfigFieldValue,
  deriveNestedConfigSections,
  disabledConfigFieldReasons,
  displayConfigFieldLabel,
  filterConfigSectionsForSearch,
  inheritedHiddenModelFieldHint,
  inheritedStackSectionHint,
  normalizeConfigFieldValue,
  overrideDigest,
  overrideValueForConfigField,
  type ConfigSection,
} from "@/lib/config";
import { configSnapshotOverrideEntries } from "@/lib/config-snapshots";
import type { ConfigField } from "@/lib/api/models";
import {
  runtimeDefaultsEditor,
} from "@/features/workbench/state/runtime-defaults/runtime-defaults";

const FIXTURE_SECTION_PATHS_BY_TITLE = new Map<string, string[]>([
  ["Gate Stack Options", ["Gate Options", "Gate Stack Options"]],
  ["Halting Stack Options", ["Halting Options", "Halting Stack Options"]],
  ["Memory Stack Options", ["Memory Options", "Memory Stack Options"]],
  ["Recurrent Gate Options", ["Recurrent Layer Options", "Recurrent Gate Options"]],
  [
    "Recurrent Gate Stack Options",
    ["Recurrent Layer Options", "Recurrent Gate Options", "Recurrent Gate Stack Options"],
  ],
  [
    "Recurrent Halting Options",
    ["Recurrent Layer Options", "Recurrent Halting Options"],
  ],
  [
    "Recurrent Halting Stack Options",
    [
      "Recurrent Layer Options",
      "Recurrent Halting Options",
      "Recurrent Halting Stack Options",
    ],
  ],
  [
    "Expert Stack Options",
    ["Mixture Of Experts Model Options", "Expert Stack Options"],
  ],
  [
    "Expert Gate Options",
    ["Mixture Of Experts Model Options", "Expert Gate Options"],
  ],
  [
    "Expert Gate Stack Options",
    ["Mixture Of Experts Model Options", "Expert Gate Options", "Expert Gate Stack Options"],
  ],
  [
    "Expert Memory Options",
    ["Mixture Of Experts Model Options", "Expert Memory Options"],
  ],
  [
    "Expert Memory Stack Options",
    [
      "Mixture Of Experts Model Options",
      "Expert Memory Options",
      "Expert Memory Stack Options",
    ],
  ],
  [
    "Expert Recurrent Layer Options",
    ["Mixture Of Experts Model Options", "Expert Recurrent Layer Options"],
  ],
  [
    "Expert Recurrent Gate Options",
    [
      "Mixture Of Experts Model Options",
      "Expert Recurrent Layer Options",
      "Expert Recurrent Gate Options",
    ],
  ],
  [
    "Expert Recurrent Gate Stack Options",
    [
      "Mixture Of Experts Model Options",
      "Expert Recurrent Layer Options",
      "Expert Recurrent Gate Options",
      "Expert Recurrent Gate Stack Options",
    ],
  ],
  [
    "Feed-Forward Gate Options",
    ["Feed-Forward Stack Options", "Feed-Forward Gate Options"],
  ],
  [
    "Feed-Forward Gate Stack Options",
    [
      "Feed-Forward Stack Options",
      "Feed-Forward Gate Options",
      "Feed-Forward Gate Stack Options",
    ],
  ],
  [
    "Feed-Forward Memory Options",
    ["Feed-Forward Stack Options", "Feed-Forward Memory Options"],
  ],
  [
    "Feed-Forward Memory Stack Options",
    [
      "Feed-Forward Stack Options",
      "Feed-Forward Memory Options",
      "Feed-Forward Memory Stack Options",
    ],
  ],
  [
    "Feed-Forward Recurrent Layer Options",
    ["Feed-Forward Stack Options", "Feed-Forward Recurrent Layer Options"],
  ],
  [
    "Feed-Forward Recurrent Gate Options",
    [
      "Feed-Forward Stack Options",
      "Feed-Forward Recurrent Layer Options",
      "Feed-Forward Recurrent Gate Options",
    ],
  ],
  [
    "Feed-Forward Recurrent Gate Stack Options",
    [
      "Feed-Forward Stack Options",
      "Feed-Forward Recurrent Layer Options",
      "Feed-Forward Recurrent Gate Options",
      "Feed-Forward Recurrent Gate Stack Options",
    ],
  ],
  [
    "Attention Projection Gate Options",
    ["Attention Projection Stack Options", "Attention Projection Gate Options"],
  ],
  [
    "Attention Projection Gate Stack Options",
    [
      "Attention Projection Stack Options",
      "Attention Projection Gate Options",
      "Attention Projection Gate Stack Options",
    ],
  ],
  [
    "Attention Projection Memory Options",
    ["Attention Projection Stack Options", "Attention Projection Memory Options"],
  ],
  [
    "Attention Projection Memory Stack Options",
    [
      "Attention Projection Stack Options",
      "Attention Projection Memory Options",
      "Attention Projection Memory Stack Options",
    ],
  ],
  [
    "Attention Projection Recurrent Layer Options",
    [
      "Attention Projection Stack Options",
      "Attention Projection Recurrent Layer Options",
    ],
  ],
  [
    "Attention Projection Recurrent Gate Options",
    [
      "Attention Projection Stack Options",
      "Attention Projection Recurrent Layer Options",
      "Attention Projection Recurrent Gate Options",
    ],
  ],
  [
    "Attention Projection Recurrent Gate Stack Options",
    [
      "Attention Projection Stack Options",
      "Attention Projection Recurrent Layer Options",
      "Attention Projection Recurrent Gate Options",
      "Attention Projection Recurrent Gate Stack Options",
    ],
  ],
  [
    "Router Options",
    ["Sampler Model Options", "Router Options"],
  ],
  [
    "Router Stack Options",
    ["Sampler Model Options", "Router Options", "Router Stack Options"],
  ],
  [
    "Router Gate Options",
    ["Sampler Model Options", "Router Options", "Router Gate Options"],
  ],
  [
    "Router Gate Stack Options",
    ["Sampler Model Options", "Router Options", "Router Gate Options", "Router Gate Stack Options"],
  ],
  [
    "Router Memory Options",
    ["Sampler Model Options", "Router Options", "Router Memory Options"],
  ],
  [
    "Router Recurrent Layer Options",
    ["Sampler Model Options", "Router Options", "Router Recurrent Layer Options"],
  ],
  [
    "Router Recurrent Gate Options",
    [
      "Sampler Model Options",
      "Router Options",
      "Router Recurrent Layer Options",
      "Router Recurrent Gate Options",
    ],
  ],
  [
    "Router Recurrent Gate Stack Options",
    [
      "Sampler Model Options",
      "Router Options",
      "Router Recurrent Layer Options",
      "Router Recurrent Gate Options",
      "Router Recurrent Gate Stack Options",
    ],
  ],
  [
    "Weight Generator Stack Options",
    ["Weight Generator Options", "Weight Generator Stack Options"],
  ],
  [
    "Bias Generator Stack Options",
    ["Bias Generator Options", "Bias Generator Stack Options"],
  ],
  [
    "Diagonal Generator Stack Options",
    ["Diagonal Generator Options", "Diagonal Generator Stack Options"],
  ],
  ["Mask Stack Options", ["Mask Options", "Mask Stack Options"]],
  [
    "Router Weight Generator Options",
    ["Sampler Model Options", "Router Options", "Router Weight Generator Options"],
  ],
  [
    "Router Weight Generator Stack Options",
    [
      "Sampler Model Options",
      "Router Options",
      "Router Weight Generator Options",
      "Router Weight Generator Stack Options",
    ],
  ],
]);

function fixtureSectionPath(section: string) {
  return FIXTURE_SECTION_PATHS_BY_TITLE.get(section) ?? [section || "General"];
}

function field(overrides: Partial<ConfigField> & Pick<ConfigField, "key">): ConfigField {
  const section = overrides.section ?? "Gate Stack Options";
  return {
    key: overrides.key,
    configKey: overrides.configKey ?? overrides.key.toUpperCase(),
    flag: overrides.flag ?? `--${overrides.key.replace(/_/g, "-")}`,
    label: overrides.label ?? overrides.key,
    section,
    ...configFieldSectionFixture(overrides.sectionPath ?? fixtureSectionPath(section)),
    sectionPath: overrides.sectionPath ?? fixtureSectionPath(section),
    type: overrides.type ?? "int",
    default: "default" in overrides ? overrides.default ?? null : 0,
    nullable: overrides.nullable ?? false,
    choices: overrides.choices ?? [],
    applicableWhen: overrides.applicableWhen ?? [],
    locked: overrides.locked ?? false,
    lockedValue: overrides.lockedValue,
    lockedReason: overrides.lockedReason,
  };
}

function stackFieldFromCanonical(
  canonicalFields: ConfigField[],
  overrides: Partial<ConfigField> & Pick<ConfigField, "key">,
): ConfigField {
  const suffix = overrides.key.split("_stack_", 2)[1];
  const canonical = canonicalFields.find((item) => item.key === `stack_${suffix}`);
  if (!canonical) {
    throw new Error(`Missing canonical stack fixture for ${overrides.key}`);
  }

  return field({
    ...overrides,
    type: canonical.type,
    choices: canonical.choices,
  });
}

function inheritedStackHintSection(
  title: string,
  controlFieldKey: string,
  controlFieldLabel: string,
): ConfigSection {
  return {
    title,
    controlFieldKey,
    fields: [
      field({
        key: controlFieldKey,
        label: controlFieldLabel,
        type: "bool",
        default: false,
        choices: [true, false],
        section: title,
      }),
    ],
  };
}

const adaptiveOptionFields = [
  field({
    key: "weight_option_flag",
    type: "bool",
    default: false,
    choices: [true, false],
    section: "Weight Generator Options",
  }),
  field({
    key: "weight_option",
    type: "class",
    default: null,
    nullable: true,
    choices: ["OuterProductDynamicWeightConfig"],
    section: "Weight Generator Options",
  }),
  field({
    key: "bias_option_flag",
    type: "bool",
    default: false,
    choices: [true, false],
    section: "Bias Generator Options",
  }),
  field({
    key: "bias_option",
    type: "class",
    default: null,
    nullable: true,
    choices: ["AffineTransformDynamicBiasConfig", "AdditiveDynamicBiasConfig"],
    section: "Bias Generator Options",
  }),
  field({
    key: "diagonal_option_flag",
    type: "bool",
    default: false,
    choices: [true, false],
    section: "Diagonal Generator Options",
  }),
  field({
    key: "diagonal_option",
    type: "class",
    default: null,
    nullable: true,
    choices: ["StandardDynamicDiagonalConfig", "AntiDynamicDiagonalConfig"],
    section: "Diagonal Generator Options",
  }),
  field({
    key: "mask_option_flag",
    type: "bool",
    default: false,
    choices: [true, false],
    section: "Mask Options",
  }),
  field({
    key: "row_mask_option",
    type: "class",
    default: null,
    nullable: true,
    choices: ["DiagonalAxisMaskConfig", "OuterProductMaskConfig"],
    section: "Mask Options",
  }),
];

describe("config field value normalization", () => {
  it("matches int defaults against equivalent string input", () => {
    const intField = field({
      key: "hidden_dim",
      type: "int",
      default: 256,
    });

    expect(normalizeConfigFieldValue(intField, "256")).toBe("256");
    expect(
      runtimeDefaultsEditor.edit([intField], {}, "hidden_dim", "256"),
    ).toEqual({});
  });

  it("matches float defaults against equivalent string input", () => {
    const floatField = field({
      key: "dropout",
      type: "float",
      default: 0.2,
    });

    expect(normalizeConfigFieldValue(floatField, "0.2")).toBe("0.2");
    expect(
      runtimeDefaultsEditor.edit([floatField], {}, "dropout", "0.2"),
    ).toEqual({});
  });

  it("preserves invalid numeric text as a raw override value", () => {
    const intField = field({
      key: "hidden_dim",
      type: "int",
      default: 256,
    });
    const floatField = field({
      key: "dropout",
      type: "float",
      default: 0.2,
    });

    expect(normalizeConfigFieldValue(intField, "abc")).toBe("abc");
    expect(
      runtimeDefaultsEditor.edit([intField], {}, "hidden_dim", "abc"),
    ).toEqual({ hidden_dim: "abc" });
    expect(overrideValueForConfigField(floatField, "abc")).toBe("abc");
  });

  it("matches bool defaults against equivalent string input", () => {
    const boolField = field({
      key: "stack_gate_flag",
      type: "bool",
      default: false,
    });

    expect(normalizeConfigFieldValue(boolField, "false")).toBe("false");
    expect(
      runtimeDefaultsEditor.edit([boolField], {}, "stack_gate_flag", "false"),
    ).toEqual({});
  });

  it("normalizes nullable null and empty UI values consistently", () => {
    const nullableField = field({
      key: "optional_hidden_dim",
      type: "int",
      default: null,
      nullable: true,
    });

    expect(defaultConfigFieldValue(nullableField)).toBe("null");
    expect(normalizeConfigFieldValue(nullableField, null)).toBe("null");
    expect(normalizeConfigFieldValue(nullableField, "")).toBe("null");
    expect(
      runtimeDefaultsEditor.edit(
        [nullableField],
        {},
        "optional_hidden_dim",
        "",
      ),
    ).toEqual({});
    expect(overrideValueForConfigField(nullableField, "")).toBe("");
  });

  it("keeps a scoped normalization override when its value is None", () => {
    const scopedMethod = field({
      key: "output_layer_weight_normalization_option",
      type: "enum",
      default: null,
      nullable: true,
      choices: ["SOFTSIGN"],
    });
    expect(configFieldSelectOptions(scopedMethod, {})).toEqual([
      { value: "use-default", label: "Default" },
      { value: "", label: "None" },
      { value: "SOFTSIGN", label: "SOFTSIGN" },
    ]);
    const overrides = runtimeDefaultsEditor.edit([scopedMethod], {}, scopedMethod.key, "");
    expect(overrides).toEqual({ [scopedMethod.key]: "" });
    expect(configSnapshotOverrideEntries([scopedMethod], overrides).entries).toEqual([
      expect.objectContaining({ key: scopedMethod.key, value: "", displayValue: "None" }),
    ]);
    expect(runtimeDefaultsEditor.clear([scopedMethod], overrides, scopedMethod.key)).toEqual({});
  });
});

describe("inherited hidden model field hint", () => {
  it("shows the global hidden dim source for layer stack options", () => {
    const hiddenDim = field({
      key: "hidden_dim",
      configKey: "HIDDEN_DIM",
      label: "hidden dim",
      section: "Global",
      default: 32,
    });
    const stackSection: ConfigSection = {
      idPath: ["stack_num_layers"],
      title: "Layer Stack Options",
      fields: [
        field({
          key: "stack_num_layers",
          configKey: "STACK_NUM_LAYERS",
          section: "Layer Stack Options",
        }),
      ],
    };

    expect(inheritedHiddenModelFieldHint(stackSection, [hiddenDim])).toEqual({
      label: "hidden dim",
      title: "hidden dim comes from Global / HIDDEN_DIM.",
      sourceTitle: "Global",
      sourceField: hiddenDim,
    });
  });

  it("does not show the hint when the stack owns its own hidden dim", () => {
    const stackSection: ConfigSection = {
      idPath: ["stack_num_layers"],
      title: "Layer Stack Options",
      fields: [
        field({
          key: "hidden_dim",
          configKey: "HIDDEN_DIM",
          section: "Layer Stack Options",
        }),
      ],
    };

    expect(inheritedHiddenModelFieldHint(stackSection, [])).toBeUndefined();
  });
});

describe("adaptive option override helpers", () => {
  it("selects the first concrete option when an adaptive flag is enabled", () => {
    const cases = [
      {
        flagKey: "weight_option_flag",
        optionKey: "weight_option",
        optionValue: "OuterProductDynamicWeightConfig",
      },
      {
        flagKey: "bias_option_flag",
        optionKey: "bias_option",
        optionValue: "AffineTransformDynamicBiasConfig",
      },
      {
        flagKey: "diagonal_option_flag",
        optionKey: "diagonal_option",
        optionValue: "StandardDynamicDiagonalConfig",
      },
      {
        flagKey: "mask_option_flag",
        optionKey: "row_mask_option",
        optionValue: "DiagonalAxisMaskConfig",
      },
    ];

    for (const { flagKey, optionKey, optionValue } of cases) {
      const normalized = runtimeDefaultsEditor.replace(adaptiveOptionFields, {
        [flagKey]: "true",
      });

      expect(normalized).toMatchObject({
        [flagKey]: "true",
        [optionKey]: optionValue,
      });
    }
  });

  it("selects and clears router adaptive options with their own flags", () => {
    const routerFields = [
      field({
        key: "router_weight_option_flag",
        type: "bool",
        default: false,
        choices: [true, false],
        section: "Router Weight Generator Options",
      }),
      field({
        key: "router_weight_option",
        type: "class",
        default: null,
        nullable: true,
        choices: [
          "OuterProductDynamicWeightConfig",
          "LayeredWeightedBankDynamicWeightConfig",
        ],
        section: "Router Weight Generator Options",
      }),
    ];

    expect(
      runtimeDefaultsEditor.replace(routerFields, {
        router_weight_option_flag: "true",
      }),
    ).toMatchObject({
      router_weight_option_flag: "true",
      router_weight_option: "OuterProductDynamicWeightConfig",
    });

    expect(
      runtimeDefaultsEditor.replace(routerFields, {
        router_weight_option_flag: "false",
        router_weight_option: "LayeredWeightedBankDynamicWeightConfig",
      }),
    ).toEqual({ router_weight_option_flag: "false" });
  });

  it("clears only the paired adaptive option when a flag is disabled", () => {
    const normalized = runtimeDefaultsEditor.replace(adaptiveOptionFields, {
      weight_option_flag: "false",
      weight_option: "OuterProductDynamicWeightConfig",
      hidden_dim: "128",
    });

    expect(normalized).toEqual({
      weight_option_flag: "false",
      hidden_dim: "128",
    });
  });

  it("clears paired adaptive options when the flag is at its inactive default", () => {
    const normalized = runtimeDefaultsEditor.replace(adaptiveOptionFields, {
      row_mask_option: "OuterProductMaskConfig",
      hidden_dim: "128",
    });

    expect(normalized).toEqual({ hidden_dim: "128" });
  });

  it("omits the nullable None option only while the adaptive flag is enabled", () => {
    const optionField = adaptiveOptionFields.find(
      (item) => item.key === "weight_option",
    );
    if (!optionField) {
      throw new Error("Missing weight option field fixture");
    }

    expect(configFieldSelectOptions(optionField, {}).at(0)).toEqual({
      value: "",
      label: "None",
    });
    expect(
      configFieldSelectOptions(optionField, { weight_option_flag: "true" }).map(
        (option) => option.label,
      ),
    ).toEqual(["OuterProductDynamicWeightConfig"]);
  });
});

describe("override digest", () => {
  it("builds a stable digest independent of object insertion order", () => {
    expect(overrideDigest({ b: "2", a: "1" })).toBe(
      overrideDigest({ a: "1", b: "2" }),
    );
  });
});

describe("config section controls", () => {
  it("does not let a false stack gate control Controller Options", () => {
    const sections: ConfigSection[] = [
      {
        title: "Controller Options",
        fields: [
          field({
            key: "stack_gate_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Controller Options",
            sectionPath: ["Controller Options"],
          }),
        ],
      },
      {
        title: "Recurrent Layer Options",
        fields: [
          field({
            key: "recurrent_flag",
            label: "recurrent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Recurrent Layer Options",
            sectionPath: ["Controller Options", "Recurrent Layer Options"],
          }),
          field({
            key: "recurrent_composition_option",
            type: "class",
            default: "RecurrentLayerConfig",
            choices: ["RecurrentLayerConfig"],
            section: "Recurrent Layer Options",
            sectionPath: ["Controller Options", "Recurrent Layer Options"],
          }),
        ],
      },
    ];

    const [controller] = deriveNestedConfigSections(sections);
    const recurrent = controller.children?.[0];
    const disabled = disabledConfigFieldReasons(sections, {
      stack_gate_flag: "false",
    });

    expect(controller.controlFieldKey).toBeNull();
    expect(recurrent?.controlFieldKey).toBe("recurrent_flag");
    expect(disabled.has("recurrent_flag")).toBe(false);
    expect(disabled.get("recurrent_composition_option")).toContain(
      "recurrent flag",
    );
  });

  it("reports controller stack inheritance while its independent flag is off", () => {
    const section = inheritedStackHintSection(
      "Gate Stack Options",
      "gate_stack_independent_flag",
      "gate stack independent flag",
    );

    expect(inheritedStackSectionHint(section, {})).toEqual({
      label: "Inherits Layer Stack Submodule",
      title:
        "Uses Layer Stack Submodule Options while gate stack independent flag is off. Enable it to use Gate Stack Options values.",
      sourceTitle: "Layer Stack Submodule Options",
      isCustom: false,
    });
  });

  it("reports controller stack customization while its independent flag is on", () => {
    const section = inheritedStackHintSection(
      "Gate Stack Options",
      "gate_stack_independent_flag",
      "gate stack independent flag",
    );

    expect(
      inheritedStackSectionHint(section, {
        gate_stack_independent_flag: "true",
      }),
    ).toEqual({
      label: "Custom Stack",
      title:
        "Uses Gate Stack Options values while gate stack independent flag is on. Disable it to inherit Layer Stack Submodule Options.",
      sourceTitle: "Layer Stack Submodule Options",
      isCustom: true,
    });
  });

  it("reports immediate inherited sources for recurrent stack sections", () => {
    const recurrentGateSection = inheritedStackHintSection(
      "Recurrent Gate Stack Options",
      "recurrent_gate_stack_independent_flag",
      "recurrent gate stack independent flag",
    );
    const recurrentHaltingSection = inheritedStackHintSection(
      "Recurrent Halting Stack Options",
      "recurrent_halting_stack_independent_flag",
      "recurrent halting stack independent flag",
    );

    expect(inheritedStackSectionHint(recurrentGateSection, {})).toMatchObject({
      label: "Inherits Gate Stack",
      sourceTitle: "Gate Stack Options",
      isCustom: false,
    });
    expect(inheritedStackSectionHint(recurrentHaltingSection, {})).toMatchObject({
      label: "Inherits Halting Stack",
      sourceTitle: "Halting Stack Options",
      isCustom: false,
    });
  });

  it("reports expert controller stack inheritance from expert stack options", () => {
    const expertGateSection = inheritedStackHintSection(
      "Expert Gate Stack Options",
      "expert_gate_stack_independent_flag",
      "expert gate stack independent flag",
    );
    const expertRecurrentGateSection = inheritedStackHintSection(
      "Expert Recurrent Gate Stack Options",
      "expert_recurrent_gate_stack_independent_flag",
      "expert recurrent gate stack independent flag",
    );

    expect(inheritedStackSectionHint(expertGateSection, {})).toMatchObject({
      label: "Inherits Expert Stack",
      sourceTitle: "Expert Stack Options",
      isCustom: false,
    });
    expect(
      inheritedStackSectionHint(expertRecurrentGateSection, {
        expert_recurrent_gate_stack_independent_flag: "true",
      }),
    ).toMatchObject({
      label: "Custom Stack",
      sourceTitle: "Expert Stack Options",
      isCustom: true,
    });
  });

  it("reports feed-forward controller stack inheritance from feed-forward stack options", () => {
    const feedForwardGateSection = inheritedStackHintSection(
      "Feed-Forward Gate Stack Options",
      "ff_gate_stack_independent_flag",
      "ff gate stack independent flag",
    );
    const feedForwardRecurrentGateSection = inheritedStackHintSection(
      "Feed-Forward Recurrent Gate Stack Options",
      "ff_recurrent_gate_stack_independent_flag",
      "ff recurrent gate stack independent flag",
    );

    expect(inheritedStackSectionHint(feedForwardGateSection, {})).toMatchObject({
      label: "Inherits Feed-Forward Stack",
      sourceTitle: "Feed-Forward Stack Options",
      isCustom: false,
    });
    expect(inheritedStackSectionHint(feedForwardRecurrentGateSection, {}))
      .toMatchObject({
        label: "Inherits Feed-Forward Stack",
        sourceTitle: "Feed-Forward Stack Options",
        isCustom: false,
      });
    expect(
      inheritedStackSectionHint(feedForwardRecurrentGateSection, {
        ff_recurrent_gate_stack_independent_flag: "true",
      }),
    ).toMatchObject({
      label: "Custom Stack",
      sourceTitle: "Feed-Forward Stack Options",
      isCustom: true,
    });
  });

  it("reports attention projection controller stack inheritance from attention projection stack options", () => {
    const attentionGateSection = inheritedStackHintSection(
      "Attention Projection Gate Stack Options",
      "attn_gate_stack_independent_flag",
      "attn gate stack independent flag",
    );
    const attentionRecurrentGateSection = inheritedStackHintSection(
      "Attention Projection Recurrent Gate Stack Options",
      "attn_recurrent_gate_stack_independent_flag",
      "attn recurrent gate stack independent flag",
    );

    expect(inheritedStackSectionHint(attentionGateSection, {})).toMatchObject({
      label: "Inherits Attention Projection Stack",
      sourceTitle: "Attention Projection Stack Options",
      isCustom: false,
    });
    expect(inheritedStackSectionHint(attentionRecurrentGateSection, {}))
      .toMatchObject({
        label: "Inherits Attention Projection Stack",
        sourceTitle: "Attention Projection Stack Options",
        isCustom: false,
      });
    expect(
      inheritedStackSectionHint(attentionRecurrentGateSection, {
        attn_recurrent_gate_stack_independent_flag: "true",
      }),
    ).toMatchObject({
      label: "Custom Stack",
      sourceTitle: "Attention Projection Stack Options",
      isCustom: true,
    });
  });

  it("nests feed-forward controller sections under feed-forward stack options", () => {
    const sections: ConfigSection[] = [
      {
        title: "Feed-Forward Stack Options",
        fields: [
          field({
            key: "ff_stack_hidden_dim",
            label: "ff stack hidden dim",
            section: "Feed-Forward Stack Options",
          }),
        ],
      },
      {
        title: "Feed-Forward Gate Options",
        fields: [
          field({
            key: "ff_stack_gate_flag",
            label: "ff gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Feed-Forward Gate Options",
          }),
        ],
      },
      {
        title: "Feed-Forward Gate Stack Options",
        fields: [
          field({
            key: "ff_gate_stack_independent_flag",
            label: "ff gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Feed-Forward Gate Stack Options",
          }),
          field({
            key: "ff_gate_stack_hidden_dim",
            label: "ff gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Feed-Forward Gate Stack Options",
          }),
        ],
      },
      {
        title: "Feed-Forward Recurrent Layer Options",
        fields: [
          field({
            key: "ff_recurrent_flag",
            label: "ff recurrent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Feed-Forward Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Feed-Forward Recurrent Gate Options",
        fields: [
          field({
            key: "ff_recurrent_stack_gate_flag",
            label: "ff recurrent gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Feed-Forward Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Feed-Forward Recurrent Gate Stack Options",
        fields: [
          field({
            key: "ff_recurrent_gate_stack_independent_flag",
            label: "ff recurrent gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Feed-Forward Recurrent Gate Stack Options",
          }),
          field({
            key: "ff_recurrent_gate_stack_hidden_dim",
            label: "ff recurrent gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Feed-Forward Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const [feedForwardSection] = deriveNestedConfigSections(sections);
    const gateSection = feedForwardSection.children?.find(
      (section) => section.title === "Feed-Forward Gate Options",
    );
    const recurrentSection = feedForwardSection.children?.find(
      (section) => section.title === "Feed-Forward Recurrent Layer Options",
    );
    const disabledByDefault = disabledConfigFieldReasons(sections, {});

    expect(feedForwardSection.title).toBe("Feed-Forward Stack Options");
    expect(feedForwardSection.fields.map((item) => item.key)).toEqual([
      "ff_stack_hidden_dim",
    ]);
    expect(feedForwardSection.children?.map((section) => section.title)).toEqual([
      "Feed-Forward Gate Options",
      "Feed-Forward Recurrent Layer Options",
    ]);
    expect(gateSection?.controlFieldKey).toBe("ff_stack_gate_flag");
    expect(gateSection?.children?.[0]?.title).toBe(
      "Feed-Forward Gate Stack Options",
    );
    expect(recurrentSection?.controlFieldKey).toBe("ff_recurrent_flag");
    expect(recurrentSection?.children?.[0]?.title).toBe(
      "Feed-Forward Recurrent Gate Options",
    );
    expect(
      recurrentSection?.children?.[0]?.children?.[0]?.title,
    ).toBe("Feed-Forward Recurrent Gate Stack Options");
    expect(disabledByDefault.get("ff_gate_stack_independent_flag")).toContain(
      "ff gate flag",
    );
    expect(
      disabledByDefault.get("ff_recurrent_gate_stack_independent_flag"),
    ).toContain("ff recurrent flag");
    expect(
      disabledConfigFieldReasons(sections, {
        ff_stack_gate_flag: "true",
      }).get("ff_gate_stack_hidden_dim"),
    ).toContain("ff gate stack independent flag");
    expect(
      disabledConfigFieldReasons(sections, {
        ff_stack_gate_flag: "true",
        ff_gate_stack_independent_flag: "true",
      }).has("ff_gate_stack_hidden_dim"),
    ).toBe(false);
  });

  it("nests attention projection controller sections under attention projection stack options", () => {
    const sections: ConfigSection[] = [
      {
        title: "Attention Projection Stack Options",
        fields: [
          field({
            key: "attn_stack_hidden_dim",
            label: "attn stack hidden dim",
            section: "Attention Projection Stack Options",
          }),
        ],
      },
      {
        title: "Attention Projection Gate Options",
        fields: [
          field({
            key: "attn_stack_gate_flag",
            label: "attn gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Attention Projection Gate Options",
          }),
        ],
      },
      {
        title: "Attention Projection Gate Stack Options",
        fields: [
          field({
            key: "attn_gate_stack_independent_flag",
            label: "attn gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Attention Projection Gate Stack Options",
          }),
          field({
            key: "attn_gate_stack_hidden_dim",
            label: "attn gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Attention Projection Gate Stack Options",
          }),
        ],
      },
      {
        title: "Attention Projection Recurrent Layer Options",
        fields: [
          field({
            key: "attn_recurrent_flag",
            label: "attn recurrent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Attention Projection Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Attention Projection Recurrent Gate Options",
        fields: [
          field({
            key: "attn_recurrent_stack_gate_flag",
            label: "attn recurrent gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Attention Projection Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Attention Projection Recurrent Gate Stack Options",
        fields: [
          field({
            key: "attn_recurrent_gate_stack_independent_flag",
            label: "attn recurrent gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Attention Projection Recurrent Gate Stack Options",
          }),
          field({
            key: "attn_recurrent_gate_stack_hidden_dim",
            label: "attn recurrent gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Attention Projection Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const [attentionSection] = deriveNestedConfigSections(sections);
    const gateSection = attentionSection.children?.find(
      (section) => section.title === "Attention Projection Gate Options",
    );
    const recurrentSection = attentionSection.children?.find(
      (section) => section.title === "Attention Projection Recurrent Layer Options",
    );
    const disabledByDefault = disabledConfigFieldReasons(sections, {});

    expect(attentionSection.title).toBe("Attention Projection Stack Options");
    expect(attentionSection.fields.map((item) => item.key)).toEqual([
      "attn_stack_hidden_dim",
    ]);
    expect(attentionSection.children?.map((section) => section.title)).toEqual([
      "Attention Projection Gate Options",
      "Attention Projection Recurrent Layer Options",
    ]);
    expect(gateSection?.controlFieldKey).toBe("attn_stack_gate_flag");
    expect(gateSection?.children?.[0]?.title).toBe(
      "Attention Projection Gate Stack Options",
    );
    expect(recurrentSection?.controlFieldKey).toBe("attn_recurrent_flag");
    expect(recurrentSection?.children?.[0]?.title).toBe(
      "Attention Projection Recurrent Gate Options",
    );
    expect(
      recurrentSection?.children?.[0]?.children?.[0]?.title,
    ).toBe("Attention Projection Recurrent Gate Stack Options");
    expect(
      disabledByDefault.get("attn_gate_stack_independent_flag"),
    ).toContain("attn gate flag");
    expect(
      disabledByDefault.get("attn_recurrent_gate_stack_independent_flag"),
    ).toContain("attn recurrent flag");
    expect(
      disabledConfigFieldReasons(sections, {
        attn_stack_gate_flag: "true",
      }).get("attn_gate_stack_hidden_dim"),
    ).toContain("attn gate stack independent flag");
    expect(
      disabledConfigFieldReasons(sections, {
        attn_stack_gate_flag: "true",
        attn_gate_stack_independent_flag: "true",
      }).has("attn_gate_stack_hidden_dim"),
    ).toBe(false);
  });

  it("does not report inheritance hints for non-inherited sections", () => {
    const section: ConfigSection = {
      idPath: ["stack_num_layers"],
      title: "Layer Stack Options",
      fields: [
        field({
          key: "hidden_dim",
          section: "Layer Stack Options",
        }),
      ],
    };

    expect(inheritedStackSectionHint(section, {})).toBeUndefined();
  });

  it("keeps exact comment-section ancestors visible for nested search matches", () => {
    const sections: ConfigSection[] = [
      {
        title: "Recurrent Layer Options",
        fields: [
          field({
            key: "recurrent_flag",
            type: "bool",
            default: false,
            section: "Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Recurrent Gate Options",
        fields: [
          field({
            key: "recurrent_stack_gate_flag",
            type: "bool",
            default: false,
            section: "Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Recurrent Gate Stack Options",
        fields: [
          field({
            key: "recurrent_gate_stack_hidden_dim",
            label: "recurrent gate stack hidden dim",
            section: "Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "recurrent gate stack hidden",
    });
    const [recurrentSection] = deriveNestedConfigSections(filtered, nestedSections);

    expect(filtered.map((section) => section.title)).toEqual([
      "Recurrent Layer Options",
    ]);
    expect(recurrentSection.title).toBe("Recurrent Layer Options");
    expect(recurrentSection.children?.[0]?.title).toBe("Recurrent Gate Options");
    expect(recurrentSection.children?.[0]?.children?.[0]?.title).toBe(
      "Recurrent Gate Stack Options",
    );
  });

  it("nests experts sampler router sections under the sampler model section", () => {
    const sections: ConfigSection[] = [
      {
        title: "Sampler Model Options",
        fields: [
          field({
            key: "sampler_threshold",
            type: "float",
            default: 0,
            section: "Sampler Model Options",
          }),
          field({
            key: "sampler_switch_loss_weight",
            type: "float",
            default: 0,
            section: "Sampler Model Options",
          }),
        ],
      },
      {
        title: "Router Options",
        fields: [
          field({
            key: "router_noisy_topk_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Options",
          }),
        ],
      },
      {
        title: "Router Stack Options",
        fields: [
          field({
            key: "router_stack_hidden_dim",
            default: 32,
            nullable: false,
            section: "Router Stack Options",
          }),
          field({
            key: "router_stack_num_layers",
            default: 2,
            nullable: false,
            section: "Router Stack Options",
          }),
          field({
            key: "router_bias_flag",
            type: "bool",
            default: true,
            choices: [true, false],
            section: "Router Stack Options",
          }),
        ],
      },
    ];

    const [samplerSection] = deriveNestedConfigSections(sections);
    const routerSection = samplerSection.children?.[0];
    const routerStackSection = routerSection?.children?.[0];

    expect(samplerSection.title).toBe("Sampler Model Options");
    expect(samplerSection.fields.map((item) => item.key)).toEqual([
      "sampler_threshold",
      "sampler_switch_loss_weight",
    ]);
    expect(samplerSection.children?.map((section) => section.title)).toEqual([
      "Router Options",
    ]);
    expect(routerSection?.fields.map((item) => item.key)).toEqual([
      "router_noisy_topk_flag",
    ]);
    expect(routerSection?.children?.map((section) => section.title)).toEqual([
      "Router Stack Options",
    ]);
    expect(routerStackSection?.controlFieldKey).toBeNull();
    expect(routerStackSection?.fields.map((item) => item.key)).toEqual([
      "router_stack_hidden_dim",
      "router_stack_num_layers",
      "router_bias_flag",
    ]);
    expect(routerStackSection?.children).toBeUndefined();

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.has("router_stack_hidden_dim")).toBe(false);
    expect(disabledByDefault.has("router_stack_num_layers")).toBe(false);
    expect(disabledByDefault.has("router_bias_flag")).toBe(false);
  });

  it("keeps experts sampler and router ancestors visible for router stack search matches", () => {
    const sections: ConfigSection[] = [
      {
        title: "Sampler Model Options",
        fields: [
          field({
            key: "sampler_threshold",
            type: "float",
            default: 0,
            section: "Sampler Model Options",
          }),
        ],
      },
      {
        title: "Router Options",
        fields: [
          field({
            key: "router_noisy_topk_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Options",
          }),
        ],
      },
      {
        title: "Router Stack Options",
        fields: [
          field({
            key: "router_stack_hidden_dim",
            label: "router stack hidden dim",
            default: 32,
            nullable: false,
            section: "Router Stack Options",
          }),
        ],
      },
    ];

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "router stack hidden dim",
    });
    const [samplerSection] = deriveNestedConfigSections(filtered, nestedSections);

    expect(filtered.map((section) => section.title)).toEqual([
      "Sampler Model Options",
    ]);
    expect(samplerSection.title).toBe("Sampler Model Options");
    expect(samplerSection.children?.[0]?.title).toBe("Router Options");
    expect(samplerSection.children?.[0]?.children?.[0]?.title).toBe(
      "Router Stack Options",
    );
  });

  it("nests router controller sections under router options alongside router stack options", () => {
    const sections: ConfigSection[] = [
      {
        title: "Sampler Model Options",
        fields: [
          field({
            key: "sampler_threshold",
            type: "float",
            default: 0,
            section: "Sampler Model Options",
          }),
        ],
      },
      {
        title: "Router Options",
        fields: [
          field({
            key: "router_noisy_topk_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Options",
          }),
        ],
      },
      {
        title: "Router Stack Options",
        fields: [
          field({
            key: "router_stack_hidden_dim",
            default: 32,
            nullable: false,
            section: "Router Stack Options",
          }),
        ],
      },
      {
        title: "Router Gate Options",
        fields: [
          field({
            key: "router_stack_gate_flag",
            label: "router gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Gate Options",
          }),
        ],
      },
      {
        title: "Router Gate Stack Options",
        fields: [
          field({
            key: "router_gate_stack_independent_flag",
            label: "router gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Gate Stack Options",
          }),
          field({
            key: "router_gate_stack_hidden_dim",
            label: "router gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Router Gate Stack Options",
          }),
        ],
      },
      {
        title: "Router Memory Options",
        fields: [
          field({
            key: "router_memory_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Memory Options",
          }),
        ],
      },
      {
        title: "Router Recurrent Layer Options",
        fields: [
          field({
            key: "router_recurrent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Router Recurrent Gate Options",
        fields: [
          field({
            key: "router_recurrent_stack_gate_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Router Recurrent Gate Stack Options",
        fields: [
          field({
            key: "router_recurrent_gate_stack_independent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Recurrent Gate Stack Options",
          }),
          field({
            key: "router_recurrent_gate_stack_hidden_dim",
            label: "router recurrent gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Router Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const [samplerSection] = deriveNestedConfigSections(sections);
    const routerSection = samplerSection.children?.[0];
    const routerStackSection = routerSection?.children?.find(
      (section) => section.title === "Router Stack Options",
    );
    const routerGateSection = routerSection?.children?.find(
      (section) => section.title === "Router Gate Options",
    );
    const routerMemorySection = routerSection?.children?.find(
      (section) => section.title === "Router Memory Options",
    );
    const routerRecurrentSection = routerSection?.children?.find(
      (section) => section.title === "Router Recurrent Layer Options",
    );

    expect(routerSection?.children?.map((section) => section.title)).toEqual([
      "Router Stack Options",
      "Router Gate Options",
      "Router Memory Options",
      "Router Recurrent Layer Options",
    ]);
    expect(routerStackSection?.children).toBeUndefined();
    const routerGateStackSection = routerGateSection?.children?.[0];
    expect(routerGateStackSection?.title).toBe("Router Gate Stack Options");
    expect(routerMemorySection?.controlFieldKey).toBe("router_memory_flag");
    expect(routerRecurrentSection?.children?.[0]?.title).toBe(
      "Router Recurrent Gate Options",
    );
    expect(
      routerRecurrentSection?.children?.[0]?.children?.[0]?.title,
    ).toBe("Router Recurrent Gate Stack Options");

    if (!routerGateStackSection) {
      throw new Error("Expected router gate stack section to render");
    }

    expect(inheritedStackSectionHint(routerGateStackSection, {})).toMatchObject({
      label: "Inherits Layer Stack Submodule",
      sourceTitle: "Layer Stack Submodule Options",
      isCustom: false,
    });

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.get("router_gate_stack_independent_flag")).toContain(
      "router gate flag",
    );

    const gateEnabled = disabledConfigFieldReasons(sections, {
      router_stack_gate_flag: "true",
    });
    expect(gateEnabled.has("router_gate_stack_independent_flag")).toBe(false);
    expect(gateEnabled.get("router_gate_stack_hidden_dim")).toContain(
      "router gate stack independent flag",
    );

    const customGateStack = disabledConfigFieldReasons(sections, {
      router_stack_gate_flag: "true",
      router_gate_stack_independent_flag: "true",
    });
    expect(customGateStack.has("router_gate_stack_hidden_dim")).toBe(false);

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "router recurrent gate stack hidden dim",
    });

    expect(filtered.map((section) => section.title)).toEqual([
      "Sampler Model Options",
    ]);
  });

  it("nests expert stack options under mixture of experts model options", () => {
    const mixtureFields = [
      field({
        key: "top_k",
        type: "int",
        default: 2,
        section: "Mixture Of Experts Model Options",
      }),
      field({
        key: "num_experts",
        type: "int",
        default: 4,
        section: "Mixture Of Experts Model Options",
      }),
      field({
        key: "compute_expert_mixture_flag",
        type: "bool",
        default: true,
        choices: [true, false],
        section: "Mixture Of Experts Model Options",
      }),
      field({
        key: "weighted_parameters_flag",
        type: "bool",
        default: true,
        choices: [true, false],
        section: "Mixture Of Experts Model Options",
      }),
    ];
    const expertStackFields = [
      field({
        key: "expert_stack_hidden_dim",
        type: "int",
        default: 256,
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_num_layers",
        type: "int",
        default: 2,
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_activation",
        type: "enum",
        default: "GELU",
        choices: ["GELU", "TANH"],
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_residual_connection_option",
        type: "class",
        default: null,
        nullable: true,
        choices: [
          "AdditiveResidualConfig",
          "AttentionResidualConfig",
          "WeightedBlendResidualConfig",
          "WeightedResidualConfig",
        ],
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_dropout_probability",
        type: "float",
        default: 0,
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_layer_norm_position",
        type: "enum",
        default: "DISABLED",
        choices: ["DISABLED", "BEFORE", "AFTER"],
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_last_layer_bias_option",
        type: "enum",
        default: "DEFAULT",
        choices: ["DEFAULT", "DISABLED"],
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_stack_apply_output_postprocessing_flag",
        type: "bool",
        default: true,
        choices: [true, false],
        section: "Expert Stack Options",
      }),
      field({
        key: "expert_bias_flag",
        type: "bool",
        default: true,
        choices: [true, false],
        section: "Expert Stack Options",
      }),
    ];
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: mixtureFields,
      },
      {
        title: "Expert Stack Options",
        fields: expertStackFields,
      },
    ];

    const [mixtureSection] = deriveNestedConfigSections(sections);
    const expertStackSection = mixtureSection.children?.[0];

    expect(mixtureSection.title).toBe("Mixture Of Experts Model Options");
    expect(mixtureSection.fields.map((item) => item.key)).toEqual(
      mixtureFields.map((item) => item.key),
    );
    expect(mixtureSection.children?.map((section) => section.title)).toEqual([
      "Expert Stack Options",
    ]);
    expect(expertStackSection?.controlFieldKey).toBeNull();
    expect(expertStackSection?.fields.map((item) => item.key)).toEqual(
      expertStackFields.map((item) => item.key),
    );
    expect(expertStackSection?.children).toBeUndefined();
    expect(disabledConfigFieldReasons(sections, {}).size).toBe(0);
  });

  it("nests expert attention mode under mixture options and controls dependent fields", () => {
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: [
          field({
            key: "expert_attention_flag",
            label: "expert attention flag",
            type: "bool",
            default: true,
            choices: [true, false],
            section: "Mixture Of Experts Model Options",
          }),
          field({
            key: "expert_attention_use_kv_expert_models_flag",
            label: "expert attention use kv expert models flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Mixture Of Experts Model Options",
          }),
          field({
            key: "top_k",
            type: "int",
            default: 2,
            section: "Mixture Of Experts Model Options",
          }),
        ],
      },
    ];

    const [mixtureSection] = deriveNestedConfigSections(sections);
    const attentionModeSection = mixtureSection.children?.find(
      (section) => section.title === "Attention Mode",
    );
    const disabledReasons = disabledConfigFieldReasons(sections, {});
    const disabledReasonsWhenOff = disabledConfigFieldReasons(sections, {
      expert_attention_flag: "false",
    });

    expect(mixtureSection.fields.map((item) => item.key)).toEqual([
      "top_k",
    ]);
    expect(attentionModeSection?.controlFieldKey).toBe("expert_attention_flag");
    expect(attentionModeSection?.fields.map((item) => item.key)).toEqual([
      "expert_attention_flag",
      "expert_attention_use_kv_expert_models_flag",
    ]);
    expect(
      disabledReasons.get("expert_attention_use_kv_expert_models_flag"),
    ).toBeUndefined();
    expect(
      disabledReasonsWhenOff.get("expert_attention_use_kv_expert_models_flag"),
    ).toMatch(/enable expert attention flag/i);
    expect(
      displayConfigFieldLabel(attentionModeSection!.fields[0]!, attentionModeSection!),
    ).toBe("Use MixtureOfAttentionHeads");
    expect(
      displayConfigFieldLabel(attentionModeSection!.fields[1]!, attentionModeSection!),
    ).toBe("Expert K/V projections");
  });

  it("nests expert-internal controller sections under mixture options alongside expert stack options", () => {
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: [
          field({
            key: "top_k",
            type: "int",
            default: 2,
            section: "Mixture Of Experts Model Options",
          }),
        ],
      },
      {
        title: "Expert Stack Options",
        fields: [
          field({
            key: "expert_stack_hidden_dim",
            type: "int",
            default: 32,
            section: "Expert Stack Options",
          }),
        ],
      },
      {
        title: "Expert Gate Options",
        fields: [
          field({
            key: "expert_stack_gate_flag",
            label: "expert gate flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Gate Options",
          }),
        ],
      },
      {
        title: "Expert Gate Stack Options",
        fields: [
          field({
            key: "expert_gate_stack_independent_flag",
            label: "expert gate stack independent flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Gate Stack Options",
          }),
          field({
            key: "expert_gate_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Expert Gate Stack Options",
          }),
        ],
      },
      {
        title: "Expert Memory Options",
        fields: [
          field({
            key: "expert_memory_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Memory Options",
          }),
        ],
      },
      {
        title: "Expert Memory Stack Options",
        fields: [
          field({
            key: "expert_memory_stack_independent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Memory Stack Options",
          }),
          field({
            key: "expert_memory_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Expert Memory Stack Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Layer Options",
        fields: [
          field({
            key: "expert_recurrent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Gate Options",
        fields: [
          field({
            key: "expert_recurrent_stack_gate_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Gate Stack Options",
        fields: [
          field({
            key: "expert_recurrent_gate_stack_independent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Recurrent Gate Stack Options",
          }),
          field({
            key: "expert_recurrent_gate_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Expert Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const [mixtureSection] = deriveNestedConfigSections(sections);
    const expertStackSection = mixtureSection.children?.find(
      (section) => section.title === "Expert Stack Options",
    );
    const expertGateSection = mixtureSection.children?.find(
      (section) => section.title === "Expert Gate Options",
    );
    const expertMemorySection = mixtureSection.children?.find(
      (section) => section.title === "Expert Memory Options",
    );
    const expertRecurrentSection = mixtureSection.children?.find(
      (section) => section.title === "Expert Recurrent Layer Options",
    );

    expect(mixtureSection.title).toBe("Mixture Of Experts Model Options");
    expect(mixtureSection.children?.map((section) => section.title)).toEqual([
      "Expert Stack Options",
      "Expert Gate Options",
      "Expert Memory Options",
      "Expert Recurrent Layer Options",
    ]);
    expect(expertStackSection?.children).toBeUndefined();
    expect(expertGateSection?.children?.[0]?.title).toBe(
      "Expert Gate Stack Options",
    );
    expect(expertMemorySection?.children?.[0]?.title).toBe(
      "Expert Memory Stack Options",
    );
    expect(expertRecurrentSection?.children?.[0]?.title).toBe(
      "Expert Recurrent Gate Options",
    );
    expect(
      expertRecurrentSection?.children?.[0]?.children?.[0]?.title,
    ).toBe("Expert Recurrent Gate Stack Options");

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.get("expert_gate_stack_independent_flag")).toContain(
      "expert gate flag",
    );

    const gateEnabled = disabledConfigFieldReasons(sections, {
      expert_stack_gate_flag: "true",
    });
    expect(gateEnabled.has("expert_gate_stack_independent_flag")).toBe(false);
    expect(gateEnabled.get("expert_gate_stack_hidden_dim")).toContain(
      "expert gate stack independent flag",
    );

    const customGateStack = disabledConfigFieldReasons(sections, {
      expert_stack_gate_flag: "true",
      expert_gate_stack_independent_flag: "true",
    });
    expect(customGateStack.has("expert_gate_stack_hidden_dim")).toBe(false);
  });

  it("keeps mixture and expert stack ancestors visible for expert stack search matches", () => {
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: [
          field({
            key: "top_k",
            type: "int",
            default: 2,
            section: "Mixture Of Experts Model Options",
          }),
        ],
      },
      {
        title: "Expert Stack Options",
        fields: [
          field({
            key: "expert_stack_hidden_dim",
            label: "expert stack hidden dim",
            type: "int",
            default: 256,
            section: "Expert Stack Options",
          }),
          field({
            key: "expert_bias_flag",
            label: "expert bias flag",
            type: "bool",
            default: true,
            choices: [true, false],
            section: "Expert Stack Options",
          }),
        ],
      },
    ];

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "expert bias flag",
    });
    const [mixtureSection] = deriveNestedConfigSections(filtered, nestedSections);

    expect(filtered.map((section) => section.title)).toEqual([
      "Mixture Of Experts Model Options",
    ]);
    expect(mixtureSection.title).toBe("Mixture Of Experts Model Options");
    expect(mixtureSection.children?.[0]?.fields.map((item) => item.key)).toEqual([
      "expert_bias_flag",
    ]);
    expect(mixtureSection.children?.[0]?.title).toBe("Expert Stack Options");
    expect(mixtureSection.children?.[0]?.fields.map((item) => item.key)).toEqual([
      "expert_bias_flag",
    ]);
  });

  it("keeps the mixture expert controller path visible for expert controller search matches", () => {
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: [
          field({
            key: "top_k",
            type: "int",
            default: 2,
            section: "Mixture Of Experts Model Options",
          }),
        ],
      },
      {
        title: "Expert Stack Options",
        fields: [
          field({
            key: "expert_stack_hidden_dim",
            section: "Expert Stack Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Layer Options",
        fields: [
          field({
            key: "expert_recurrent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Recurrent Layer Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Gate Options",
        fields: [
          field({
            key: "expert_recurrent_stack_gate_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Expert Recurrent Gate Options",
          }),
        ],
      },
      {
        title: "Expert Recurrent Gate Stack Options",
        fields: [
          field({
            key: "expert_recurrent_gate_stack_hidden_dim",
            label: "expert recurrent gate stack hidden dim",
            default: null,
            nullable: true,
            section: "Expert Recurrent Gate Stack Options",
          }),
        ],
      },
    ];

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "expert recurrent gate stack hidden dim",
    });
    const [mixtureSection] = deriveNestedConfigSections(filtered, nestedSections);

    expect(filtered.map((section) => section.title)).toEqual([
      "Mixture Of Experts Model Options",
    ]);
    expect(mixtureSection.children?.[0]?.title).toBe(
      "Expert Recurrent Layer Options",
    );
    expect(
      mixtureSection.children?.[0]?.children?.[0]?.title,
    ).toBe("Expert Recurrent Gate Options");
    expect(
      mixtureSection.children?.[0]?.children?.[0]?.children?.[0]?.title,
    ).toBe("Expert Recurrent Gate Stack Options");
  });

  it("uses independent stack flags to enable controller stack fields", () => {
    const sections: ConfigSection[] = [
      {
        title: "Gate Options",
        fields: [
          field({
            key: "stack_gate_flag",
            type: "bool",
            default: true,
            section: "Gate Options",
          }),
        ],
      },
      {
        title: "Gate Stack Options",
        fields: [
          field({
            key: "gate_stack_independent_flag",
            type: "bool",
            default: false,
            section: "Gate Stack Options",
          }),
          field({
            key: "gate_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Gate Stack Options",
          }),
        ],
      },
    ];

    const [gateSection] = deriveNestedConfigSections(sections);
    const gateStackSection = gateSection.children?.find(
      (section) => section.title === "Gate Stack Options",
    );

    expect(gateSection.children?.map((section) => section.title)).toEqual([
      "Gate Stack Options",
    ]);
    expect(gateStackSection?.controlFieldKey).toBe("gate_stack_independent_flag");

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.has("gate_stack_independent_flag")).toBe(false);
    expect(disabledByDefault.get("gate_stack_hidden_dim")).toContain(
      "gate_stack_independent_flag",
    );

    const enabled = disabledConfigFieldReasons(sections, {
      gate_stack_independent_flag: "true",
    });
    expect(enabled.has("gate_stack_hidden_dim")).toBe(false);
  });

  it("preserves canonical boolean metadata on derived stack child fields", () => {
    const canonicalStackFields = [
      field({
        key: "stack_bias_flag",
        section: "Layer Stack Options",
        type: "bool",
        default: true,
        choices: [true, false],
      }),
      field({
        key: "stack_apply_output_postprocessing_flag",
        section: "Layer Stack Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
    ];
    const sections: ConfigSection[] = [
      {
        title: "Gate Options",
        fields: [
          field({
            key: "stack_gate_flag",
            type: "bool",
            default: true,
            section: "Gate Options",
          }),
        ],
      },
      {
        title: "Gate Stack Options",
        fields: [
          field({
            key: "gate_stack_independent_flag",
            type: "bool",
            default: false,
            section: "Gate Stack Options",
          }),
          stackFieldFromCanonical(canonicalStackFields, {
            key: "gate_stack_bias_flag",
            default: true,
            nullable: true,
            section: "Gate Stack Options",
          }),
          stackFieldFromCanonical(canonicalStackFields, {
            key: "gate_stack_apply_output_postprocessing_flag",
            default: null,
            nullable: true,
            section: "Gate Stack Options",
          }),
        ],
      },
    ];

    const [gateSection] = deriveNestedConfigSections(sections);
    const gateStackSection = gateSection.children?.find(
      (section) => section.title === "Gate Stack Options",
    );
    const gateBias = gateStackSection?.fields.find(
      (item) => item.key === "gate_stack_bias_flag",
    );
    const gatePipeline = gateStackSection?.fields.find(
      (item) => item.key === "gate_stack_apply_output_postprocessing_flag",
    );

    expect(gateBias?.type).toBe("bool");
    expect(gateBias?.choices).toEqual([true, false]);
    expect(gateBias?.default).toBe(true);
    expect(gateBias?.nullable).toBe(true);
    expect(gatePipeline?.type).toBe("bool");
    expect(gatePipeline?.choices).toEqual([true, false]);
    expect(gatePipeline?.default).toBeNull();
    expect(gatePipeline?.nullable).toBe(true);
  });

  it("does not infer stack child sections from config field prefixes", () => {
    const sections: ConfigSection[] = [
      {
        title: "Experimental Options",
        fields: [
          field({
            key: "custom_rate",
            type: "float",
            default: 0.1,
            section: "Experimental Options",
          }),
          field({
            key: "custom_stack_independent_flag",
            type: "bool",
            default: false,
            section: "Experimental Options",
          }),
          field({
            key: "custom_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Experimental Options",
          }),
          field({
            key: "custom_stack_num_layers",
            default: null,
            nullable: true,
            section: "Experimental Options",
          }),
        ],
      },
    ];

    const [section] = deriveNestedConfigSections(sections);
    expect(section.children).toBeUndefined();
    expect(section.fields.map((item) => item.key)).toEqual([
      "custom_rate",
      "custom_stack_independent_flag",
      "custom_stack_hidden_dim",
      "custom_stack_num_layers",
    ]);

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.has("custom_stack_independent_flag")).toBe(false);
    expect(disabledByDefault.has("custom_stack_hidden_dim")).toBe(false);
    expect(disabledByDefault.has("custom_rate")).toBe(false);
  });

  it("keeps layer stack fields on their owning section", () => {
    const sections: ConfigSection[] = [
      {
        idPath: ["stack_num_layers"],
        title: "Layer Stack Options",
        fields: [
          field({
            key: "hidden_dim",
            section: "Layer Stack Options",
          }),
          field({
            key: "stack_num_layers",
            section: "Layer Stack Options",
          }),
          field({
            key: "stack_activation",
            type: "enum",
            default: "GELU",
            choices: ["GELU", "MISH"],
            section: "Layer Stack Options",
          }),
        ],
      },
    ];

    const [section] = deriveNestedConfigSections(sections);

    expect(section.title).toBe("Layer Stack Options");
    expect(section.fields.map((item) => item.key)).toEqual([
      "hidden_dim",
      "stack_num_layers",
      "stack_activation",
    ]);
    expect(section.children?.some((child) => child.title === "Layer Stack"))
      .not.toBe(true);
  });

  it("keeps layer stack submodule fields on their owning section", () => {
    const sections: ConfigSection[] = [
      {
        title: "Layer Stack Submodule Options",
        fields: [
          field({
            key: "submodule_stack_hidden_dim",
            section: "Layer Stack Submodule Options",
          }),
          field({
            key: "submodule_stack_activation",
            type: "enum",
            default: "GELU",
            choices: ["GELU", "MISH"],
            section: "Layer Stack Submodule Options",
          }),
        ],
      },
    ];

    const [section] = deriveNestedConfigSections(sections);

    expect(section.title).toBe("Layer Stack Submodule Options");
    expect(section.fields.map((item) => item.key)).toEqual([
      "submodule_stack_hidden_dim",
      "submodule_stack_activation",
    ]);
    expect(
      section.children?.some((child) => child.title === "Submodule Stack Options"),
    ).not.toBe(true);
  });

  it("keeps adaptive generator stack fields on their comment-titled section", () => {
    const sections: ConfigSection[] = [
      {
        title: "Adaptive Generator Stack Options",
        fields: [
          field({
            key: "adaptive_generator_stack_hidden_dim",
            section: "Adaptive Generator Stack Options",
          }),
          field({
            key: "adaptive_generator_stack_num_layers",
            section: "Adaptive Generator Stack Options",
          }),
        ],
      },
    ];

    const [section] = deriveNestedConfigSections(sections);

    expect(section.title).toBe("Adaptive Generator Stack Options");
    expect(section.children).toBeUndefined();
    expect(section.fields.map((item) => item.key)).toEqual([
      "adaptive_generator_stack_hidden_dim",
      "adaptive_generator_stack_num_layers",
    ]);
    expect(disabledConfigFieldReasons(sections, {}).size).toBe(0);
  });

  it("uses adaptive option flags and generator stack flags for component sections", () => {
    const sections: ConfigSection[] = [
      {
        title: "Weight Generator Options",
        fields: [
          field({
            key: "weight_option_flag",
            type: "bool",
            default: false,
            section: "Weight Generator Options",
          }),
          field({
            key: "weight_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Weight Generator Options",
          }),
        ],
      },
      {
        title: "Weight Generator Stack Options",
        fields: [
          field({
            key: "weight_generator_stack_independent_flag",
            type: "bool",
            default: false,
            section: "Weight Generator Stack Options",
          }),
          field({
            key: "weight_generator_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Weight Generator Stack Options",
          }),
        ],
      },
      {
        title: "Mask Options",
        fields: [
          field({
            key: "mask_option_flag",
            type: "bool",
            default: false,
            section: "Mask Options",
          }),
          field({
            key: "row_mask_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Mask Options",
          }),
        ],
      },
      {
        title: "Mask Stack Options",
        fields: [
          field({
            key: "mask_generator_stack_independent_flag",
            type: "bool",
            default: false,
            section: "Mask Stack Options",
          }),
          field({
            key: "mask_generator_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Mask Stack Options",
          }),
        ],
      },
    ];

    const [weightSection, maskSection] = deriveNestedConfigSections(sections);
    const weightGeneratorSection = weightSection.children?.find(
      (section) => section.title === "Weight Generator Stack Options",
    );
    const maskGeneratorSection = maskSection.children?.find(
      (section) => section.title === "Mask Stack Options",
    );

    expect(weightSection.controlFieldKey).toBe("weight_option_flag");
    expect(weightGeneratorSection?.controlFieldKey).toBe(
      "weight_generator_stack_independent_flag",
    );
    expect(maskSection.controlFieldKey).toBe("mask_option_flag");
    expect(maskGeneratorSection?.controlFieldKey).toBe(
      "mask_generator_stack_independent_flag",
    );

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.has("weight_option_flag")).toBe(false);
    expect(disabledByDefault.get("weight_option")).toContain("weight_option_flag");
    expect(
      disabledByDefault.get("weight_generator_stack_independent_flag"),
    ).toContain("weight_option_flag");
    expect(disabledByDefault.get("row_mask_option")).toContain(
      "mask_option_flag",
    );

    const componentEnabled = disabledConfigFieldReasons(sections, {
      weight_option_flag: "true",
      mask_option_flag: "true",
    });
    expect(componentEnabled.has("weight_option")).toBe(false);
    expect(componentEnabled.has("weight_generator_stack_independent_flag")).toBe(
      false,
    );
    expect(componentEnabled.get("weight_generator_stack_hidden_dim")).toContain(
      "weight_generator_stack_independent_flag",
    );
    expect(componentEnabled.get("mask_generator_stack_hidden_dim")).toContain(
      "mask_generator_stack_independent_flag",
    );

    const stackEnabled = disabledConfigFieldReasons(sections, {
      weight_option_flag: "true",
      weight_generator_stack_independent_flag: "true",
      mask_option_flag: "true",
      mask_generator_stack_independent_flag: "true",
    });
    expect(stackEnabled.has("weight_generator_stack_hidden_dim")).toBe(false);
    expect(stackEnabled.has("mask_generator_stack_hidden_dim")).toBe(false);
  });

  it("nests expert and router adaptive sections alongside their stack owners", () => {
    const sections: ConfigSection[] = [
      {
        title: "Mixture Of Experts Model Options",
        fields: [
          field({
            key: "top_k",
            type: "int",
            default: 2,
            section: "Mixture Of Experts Model Options",
          }),
        ],
      },
      {
        title: "Expert Stack Options",
        fields: [
          field({
            key: "expert_stack_num_layers",
            type: "int",
            default: 2,
            section: "Expert Stack Options",
          }),
        ],
      },
      {
        title: "Weight Generator Options",
        fields: [
          field({
            key: "weight_option_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Weight Generator Options",
          }),
          field({
            key: "weight_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Weight Generator Options",
          }),
        ],
      },
      {
        title: "Weight Generator Stack Options",
        fields: [
          field({
            key: "weight_generator_stack_independent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Weight Generator Stack Options",
          }),
          field({
            key: "weight_generator_stack_hidden_dim",
            default: null,
            nullable: true,
            section: "Weight Generator Stack Options",
          }),
        ],
      },
      {
        title: "Sampler Model Options",
        fields: [
          field({
            key: "sampler_threshold",
            type: "float",
            default: 0,
            section: "Sampler Model Options",
          }),
        ],
      },
      {
        title: "Router Options",
        fields: [
          field({
            key: "router_noisy_topk_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Options",
          }),
        ],
      },
      {
        title: "Router Stack Options",
        fields: [
          field({
            key: "router_stack_hidden_dim",
            default: 32,
            nullable: false,
            section: "Router Stack Options",
          }),
        ],
      },
      {
        title: "Router Weight Generator Options",
        fields: [
          field({
            key: "router_weight_option_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Weight Generator Options",
          }),
          field({
            key: "router_weight_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Router Weight Generator Options",
          }),
        ],
      },
      {
        title: "Router Weight Generator Stack Options",
        fields: [
          field({
            key: "router_weight_generator_stack_independent_flag",
            type: "bool",
            default: false,
            choices: [true, false],
            section: "Router Weight Generator Stack Options",
          }),
          field({
            key: "router_weight_generator_stack_hidden_dim",
            label: "router weight generator stack hidden dim",
            default: null,
            nullable: true,
            section: "Router Weight Generator Stack Options",
          }),
        ],
      },
    ];

    const [mixtureSection, expertWeightSection, samplerSection] =
      deriveNestedConfigSections(sections);
    const expertStackSection = mixtureSection.children?.find(
      (section) => section.title === "Expert Stack Options",
    );
    const expertWeightStackSection = expertWeightSection?.children?.[0];
    const routerSection = samplerSection.children?.[0];
    const routerStackSection = routerSection?.children?.find(
      (section) => section.title === "Router Stack Options",
    );
    const routerWeightSection = routerSection?.children?.find(
      (section) => section.title === "Router Weight Generator Options",
    );
    const routerWeightStackSection = routerWeightSection?.children?.[0];

    expect(expertStackSection?.children).toBeUndefined();
    expect(expertWeightSection?.controlFieldKey).toBe("weight_option_flag");
    expect(expertWeightStackSection?.controlFieldKey).toBe(
      "weight_generator_stack_independent_flag",
    );
    expect(routerStackSection?.children).toBeUndefined();
    expect(routerWeightSection?.controlFieldKey).toBe(
      "router_weight_option_flag",
    );
    expect(routerWeightStackSection?.controlFieldKey).toBe(
      "router_weight_generator_stack_independent_flag",
    );
    expect(inheritedStackSectionHint(routerWeightStackSection!, {})).toMatchObject({
      sourceTitle: "Adaptive Generator Stack Options",
      isCustom: false,
    });

    const nestedSections = deriveNestedConfigSections(sections);
    const filtered = filterConfigSectionsForSearch(nestedSections, {
      query: "router weight generator stack hidden dim",
    });
    expect(filtered.map((section) => section.title)).toEqual([
      "Sampler Model Options",
    ]);
  });

  it("uses divider groups for boundary model sections", () => {
    const sections: ConfigSection[] = [
      {
        idPath: ["input_layer_weight_option"],
        title: "Input Boundary Model Options",
        fields: [
          field({
            key: "input_layer_weight_option",
            type: "class",
            default: null,
            nullable: true,
            choices: ["OuterProductDynamicWeightConfig"],
            section: "Input Boundary Model Options",
          }),
          field({
            key: "input_layer_weight_decay_warmup_batches",
            type: "int",
            default: 0,
            section: "Input Boundary Model Options",
          }),
          field({
            key: "input_layer_bias_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Input Boundary Model Options",
          }),
          field({
            key: "input_layer_diagonal_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Input Boundary Model Options",
          }),
          field({
            key: "input_layer_row_mask_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Input Boundary Model Options",
          }),
        ],
      },
      {
        idPath: ["output_layer_weight_option"],
        title: "Output Boundary Model Options",
        fields: [
          field({
            key: "output_layer_weight_option",
            type: "class",
            default: null,
            nullable: true,
            section: "Output Boundary Model Options",
          }),
        ],
      },
    ];

    const [inputSection, outputSection] = deriveNestedConfigSections(sections);
    const groups = boundaryModelFieldGroups(
      inputSection,
      inputSection.fields,
    );

    expect(inputSection.controlFieldKey).toBeNull();
    expect(outputSection.controlFieldKey).toBeNull();
    expect(inputSection.children ?? []).toEqual([]);
    expect(outputSection.children ?? []).toEqual([]);
    expect(groups?.map((group) => group.title)).toEqual([
      "Weight",
      "Bias",
      "Diagonal",
      "Mask",
    ]);
    expect(groups?.map((group) => group.fields.map((item) => item.key))).toEqual([
      ["input_layer_weight_option", "input_layer_weight_decay_warmup_batches"],
      ["input_layer_bias_option"],
      ["input_layer_diagonal_option"],
      ["input_layer_row_mask_option"],
    ]);
    expect(groups?.[0]?.controlField?.key).toBe("input_layer_weight_option");
    expect(groups?.[0]?.isEnabled).toBe(false);
    for (const group of groups ?? []) {
      expect(group.stackHint).toMatchObject({
        label: "Uses Adaptive Stack",
        sourceTitle: "Adaptive Generator Stack Options",
      });
    }

    const outputGroups = boundaryModelFieldGroups(
      outputSection,
      outputSection.fields,
    );
    expect(outputGroups?.[0]?.stackHint).toMatchObject({
      label: "Uses Adaptive Stack",
      sourceTitle: "Adaptive Generator Stack Options",
    });

    const disabledByDefault = disabledConfigFieldReasons(sections, {});
    expect(disabledByDefault.has("input_layer_weight_option")).toBe(false);
    expect(
      disabledByDefault.get("input_layer_weight_decay_warmup_batches"),
    ).toContain("input_layer_weight_option");
    expect(disabledByDefault.has("output_layer_weight_option")).toBe(false);

    const enabledGroups = boundaryModelFieldGroups(
      inputSection,
      inputSection.fields,
      { input_layer_weight_option: "OuterProductDynamicWeightConfig" },
    );
    expect(enabledGroups?.[0]?.isEnabled).toBe(true);
    expect(
      disabledConfigFieldReasons(sections, {
        input_layer_weight_option: "OuterProductDynamicWeightConfig",
      }).has("input_layer_weight_decay_warmup_batches"),
    ).toBe(false);

    const inputWeightOption = inputSection.fields.find(
      (item) => item.key === "input_layer_weight_option",
    );
    if (!inputWeightOption) {
      throw new Error("Missing input boundary weight option fixture");
    }
    expect(configFieldSelectOptions(inputWeightOption, {}).at(0)).toEqual({
      value: "",
      label: "None",
    });
    expect(
      configFieldSelectOptions(inputWeightOption, {
        input_layer_weight_option: "OuterProductDynamicWeightConfig",
      }).map((option) => option.label),
    ).toEqual(["OuterProductDynamicWeightConfig"]);
  });
});
