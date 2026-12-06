import { configFieldSectionFixture } from "../fixtures/config-sections";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ConfigField } from "@/lib/api/models";
import { configHarness } from "./support";

const {
  setup: setupConfigScenario,
  app: { render: renderWorkbench, reset: resetWorkbenchAppTestState },
  fixtures: {
    schema: schemaResponse,
    schemaWithDescriptions: schemaResponseWithDescriptions,
  },
  config: {
    commandField,
    fieldGridFor: configFieldGridFor,
    fieldRowFor: configFieldRowFor,
    fullSectionGridFor: fullConfigSectionGridFor,
    open: openFullConfig,
    openTrainingCommand,
    responsiveFieldGrid: expectResponsiveConfigFieldGrid,
    searchPopup: fullConfigSearchPopup,
    searchResultRow: fullConfigSearchResultRow,
    sectionFor: fullConfigSectionFor,
    sectionGrid: expectFullConfigSectionGrid,
    sectionNavRowFor: fullConfigSectionNavRowFor,
    typeFieldValue: typeConfigFieldValue,
    waitForOpenButton: waitForOpenFullConfigButton,
  },
  dropdown: { selectOption: selectSearchableDropdownOption },
  target: {
    selectOption: selectTargetOption,
    waitForValue: waitForTargetValue,
  },
} = configHarness;

function accordionPanelFor(accordion: HTMLElement) {
  const panelId = accordion.getAttribute("aria-controls");
  const panel = panelId ? document.getElementById(panelId) : null;

  if (!(panel instanceof HTMLElement)) {
    throw new Error("Expected accordion panel to render");
  }

  return panel;
}

function directFieldGridFor(accordion: HTMLElement) {
  const panel = accordionPanelFor(accordion);
  const grid = Array.from(panel.children).find(
    (child): child is HTMLElement =>
      child instanceof HTMLElement && child.classList.contains("md:grid-cols-2"),
  );

  if (!(grid instanceof HTMLElement)) {
    throw new Error("Expected accordion body to contain a direct field grid");
  }

  return grid;
}

function configFieldGroupFor(accordion: HTMLElement, title: string) {
  const panel = accordionPanelFor(accordion);
  const group = panel.querySelector(`[data-config-field-group="${title}"]`);

  if (!(group instanceof HTMLElement)) {
    throw new Error(`Expected ${title} config field group to render`);
  }

  return group;
}

function configFieldLabelFor(container: HTMLElement, name: string | RegExp) {
  const labels = Array.from(
    container.querySelectorAll<HTMLElement>("[data-config-field-label]"),
  );
  const label = labels.find((candidate) => {
    const text = candidate.textContent ?? "";
    return typeof name === "string" ? text.trim() === name : name.test(text);
  });

  if (!(label instanceof HTMLElement)) {
    throw new Error(`Expected config field label matching ${String(name)}`);
  }

  return label;
}

function configFieldOverrideIconFor(container: HTMLElement) {
  const icon = container.querySelector("[data-config-field-override-icon]");

  if (!icon) {
    throw new Error("Expected config field override icon to render");
  }

  return icon;
}

function queryConfigFieldOverrideIcon(container: HTMLElement) {
  return container.querySelector("[data-config-field-override-icon]");
}

function expectNoModifiedFieldInset(row: HTMLElement) {
  expect(row).not.toHaveClass("border-l-2");
  expect(row).not.toHaveClass("border-violet/40");
  expect(row).not.toHaveClass("pl-2");
}

function expectModifiedFieldControl(control: HTMLElement) {
  expect(control).toHaveClass("border-violet/55", "bg-modified-field");
  expect(control).not.toHaveClass("border-line-hover", "border-violet/40");
}

function expectUnmodifiedFieldControl(control: HTMLElement) {
  expect(control).not.toHaveClass("border-violet/55", "bg-modified-field");
}

function expectHeaderControlBeforeMetric(
  section: HTMLElement,
  controlLabel: string,
  metricLabel: string,
) {
  const headerControl = Array.from(
    section.querySelectorAll<HTMLElement>("[data-config-section-header-control]"),
  ).find((candidate) => candidate.closest("section") === section);

  if (!(headerControl instanceof HTMLElement)) {
    throw new Error(`Expected ${controlLabel} header control to render`);
  }

  const switchControl = within(headerControl).getByRole("switch", {
    name: controlLabel,
  });
  const headerActions = headerControl?.parentElement;

  if (!(headerActions instanceof HTMLElement)) {
    throw new Error(`Expected ${controlLabel} header actions to render`);
  }

  const metric = within(headerActions).getByLabelText(metricLabel);

  expect(switchControl).toBeInTheDocument();
  expect(headerControl).toContainElement(switchControl);
  expect(within(headerControl).queryByText(controlLabel)).not.toBeInTheDocument();
  expect(within(headerControl).queryByText("Enabled")).not.toBeInTheDocument();
  expect(within(headerControl).queryByText("Off")).not.toBeInTheDocument();
  expect(
    Boolean(switchControl.compareDocumentPosition(metric) & Node.DOCUMENT_POSITION_FOLLOWING),
  ).toBe(true);
}

function sectionHeaderSwitchFor(section: HTMLElement, controlLabel: string | RegExp) {
  const headerControl = Array.from(
    section.querySelectorAll<HTMLElement>("[data-config-section-header-control]"),
  ).find((candidate) => candidate.closest("section") === section);

  if (!(headerControl instanceof HTMLElement)) {
    throw new Error(`Expected ${String(controlLabel)} header control to render`);
  }

  return within(headerControl).getByRole("switch", { name: controlLabel });
}

function expectNoHeaderControlInAccordionBody(
  accordion: HTMLElement,
  controlLabel: string,
) {
  const panel = accordionPanelFor(accordion);

  expect(within(panel).queryByRole("switch", { name: controlLabel }))
    .not.toBeInTheDocument();
  expect(within(panel).queryByText(controlLabel)).not.toBeInTheDocument();
}

function makeScrollable(element: HTMLElement) {
  Object.defineProperty(element, "clientHeight", {
    configurable: true,
    value: 180,
  });
  Object.defineProperty(element, "scrollHeight", {
    configurable: true,
    value: 5000,
  });
  element.scrollTop = 1500;
}

function expectBooleanSegmentedControl(container: HTMLElement, name: string | RegExp) {
  const control = within(container).getByRole("radiogroup", { name });
  const radios = within(control).getAllByRole("radio");
  const on = within(control).getByRole("radio", { name: "On" });
  const off = within(control).getByRole("radio", { name: "Off" });

  expect(radios).toEqual([on, off]);
  expect(within(control).queryByRole("radio", { name: "None" })).not.toBeInTheDocument();
  expect(within(container).queryByRole("switch", { name })).not.toBeInTheDocument();
  expect(within(container).queryByRole("combobox", { name })).not.toBeInTheDocument();

  return { control, on, off };
}

type ConfigFieldFixture = Partial<ConfigField> &
  Pick<ConfigField, "key" | "section" | "type" | "default">;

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
    "Weight Generator Stack Options",
    ["Weight Generator Options", "Weight Generator Stack Options"],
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

function configFixtureField({
  key,
  configKey,
  flag,
  label,
  section,
  sectionPath,
  description,
  type,
  hasFlatControls,
  default: defaultValue,
  nullable,
  choices,
  locked,
  lockedValue,
  lockedReason,
}: ConfigFieldFixture): ConfigField {
  return {
    key,
    configKey: configKey ?? key.toUpperCase(),
    flag: flag ?? `--${key.replace(/_/g, "-")}`,
    label: label ?? key.replace(/_/g, " "),
    section,
    ...configFieldSectionFixture(sectionPath ?? fixtureSectionPath(section)),
    sectionPath: sectionPath ?? fixtureSectionPath(section),
    description: description ?? "",
    type,
    hasFlatControls: hasFlatControls ?? false,
    default: defaultValue,
    nullable: nullable ?? defaultValue === null,
    choices: choices ?? [],
    applicableWhen: [],
    locked,
    lockedValue,
    lockedReason,
  };
}

const canonicalStackFixtureFields = [
  configFixtureField({
    key: "hidden_dim",
    section: "Layer Stack Options",
    type: "int",
    default: 256,
  }),
  configFixtureField({
    key: "stack_num_layers",
    section: "Layer Stack Options",
    type: "int",
    default: 5,
  }),
  configFixtureField({
    key: "stack_activation",
    section: "Layer Stack Options",
    type: "enum",
    default: "GELU",
    choices: ["DISABLED", "RELU", "GELU", "SIGMOID", "TANH"],
  }),
  configFixtureField({
    key: "layer_norm_position",
    section: "Layer Stack Options",
    type: "enum",
    default: "BEFORE",
    choices: ["DISABLED", "DEFAULT", "BEFORE", "AFTER"],
  }),
  configFixtureField({
    key: "stack_apply_output_postprocessing_flag",
    section: "Layer Stack Options",
    type: "bool",
    default: false,
    choices: [true, false],
  }),
  configFixtureField({
    key: "stack_bias_flag",
    section: "Layer Stack Options",
    type: "bool",
    default: true,
    choices: [true, false],
  }),
];

function stackFixtureField(
  overrides: Partial<ConfigField> & Pick<ConfigField, "key" | "section" | "default">,
): ConfigField {
  const suffix = overrides.key.split("_stack_", 2)[1];
  if (suffix === "hidden_dim") {
    return configFixtureField({
      ...overrides,
      type: "int",
      choices: [],
    });
  }
  const canonicalKey =
    suffix === "layer_norm_position" ? suffix : `stack_${suffix}`;
  const canonical = canonicalStackFixtureFields.find(
    (field) => field.key === canonicalKey,
  );

  if (!canonical) {
    throw new Error(`Missing canonical stack field fixture for ${overrides.key}`);
  }

  return configFixtureField({
    ...overrides,
    type: canonical.type,
    choices: canonical.choices,
  });
}

function nestedControlledSchemaResponse() {
  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      configFixtureField({
        key: "stack_halting_flag",
        configKey: "STACK_HALTING_FLAG",
        flag: "--stack-halting-flag",
        label: "halting flag",
        section: "Halting Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "halting_threshold",
        configKey: "HALTING_THRESHOLD",
        flag: "--halting-threshold",
        label: "halting threshold",
        section: "Halting Options",
        type: "float",
        default: 0.99,
        nullable: false,
        choices: [],
      }),
      stackFixtureField({
        key: "halting_stack_num_layers",
        section: "Halting Stack Options",
        default: 2,
        nullable: false,
      }),
      stackFixtureField({
        key: "halting_stack_hidden_dim",
        section: "Halting Stack Options",
        default: 64,
        nullable: false,
      }),
      stackFixtureField({
        key: "halting_stack_layer_norm_position",
        section: "Halting Stack Options",
        default: "BEFORE",
        nullable: false,
      }),
      configFixtureField({
        key: "memory_flag",
        configKey: "MEMORY_FLAG",
        flag: "--memory-flag",
        label: "memory flag",
        section: "Memory Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "memory_option",
        configKey: "MEMORY_OPTION",
        flag: "--memory-option",
        label: "memory option",
        section: "Memory Options",
        type: "class",
        default: "GatedResidualDynamicMemoryConfig",
        nullable: false,
        choices: [
          "GatedResidualDynamicMemoryConfig",
          "WeightedDynamicMemoryConfig",
        ],
      }),
      configFixtureField({
        key: "memory_position_option",
        configKey: "MEMORY_POSITION_OPTION",
        flag: "--memory-position-option",
        label: "memory position option",
        section: "Memory Options",
        type: "enum",
        default: "AFTER_AFFINE",
        nullable: false,
        choices: ["BEFORE_AFFINE", "AFTER_AFFINE"],
      }),
      configFixtureField({
        key: "memory_test_time_training_learning_rate",
        configKey: "MEMORY_TEST_TIME_TRAINING_LEARNING_RATE",
        flag: "--memory-test-time-training-learning-rate",
        label: "memory test time training learning rate",
        section: "Memory Options",
        type: "float",
        default: null,
        nullable: true,
        choices: [],
      }),
      stackFixtureField({
        key: "memory_stack_hidden_dim",
        section: "Memory Stack Options",
        default: 128,
        nullable: false,
      }),
      stackFixtureField({
        key: "memory_stack_layer_norm_position",
        section: "Memory Stack Options",
        default: "BEFORE",
        nullable: false,
      }),
      stackFixtureField({
        key: "memory_stack_num_layers",
        section: "Memory Stack Options",
        default: 2,
        nullable: false,
      }),
      stackFixtureField({
        key: "memory_stack_activation",
        section: "Memory Stack Options",
        default: "GELU",
        nullable: false,
      }),
      configFixtureField({
        key: "memory_stack_dropout_probability",
        configKey: "MEMORY_STACK_DROPOUT_PROBABILITY",
        flag: "--memory-stack-dropout-probability",
        label: "memory stack dropout probability",
        section: "Memory Stack Options",
        type: "float",
        default: 0,
        nullable: false,
        choices: [],
      }),
      configFixtureField({
        key: "recurrent_flag",
        configKey: "RECURRENT_FLAG",
        flag: "--recurrent-flag",
        label: "recurrent flag",
        section: "Recurrent Layer Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "recurrent_max_steps",
        configKey: "RECURRENT_MAX_STEPS",
        flag: "--recurrent-max-steps",
        label: "recurrent max steps",
        section: "Recurrent Layer Options",
        type: "int",
        default: 4,
        nullable: false,
        choices: [],
      }),
      configFixtureField({
        key: "recurrent_stack_gate_flag",
        configKey: "RECURRENT_STACK_GATE_FLAG",
        flag: "--recurrent-stack-gate-flag",
        label: "recurrent gate flag",
        section: "Recurrent Gate Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      stackFixtureField({
        key: "recurrent_gate_stack_hidden_dim",
        section: "Recurrent Gate Stack Options",
        default: 128,
        nullable: false,
      }),
      configFixtureField({
        key: "recurrent_stack_halting_flag",
        configKey: "RECURRENT_STACK_HALTING_FLAG",
        flag: "--recurrent-stack-halting-flag",
        label: "recurrent halting flag",
        section: "Recurrent Halting Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "recurrent_halting_threshold",
        configKey: "RECURRENT_HALTING_THRESHOLD",
        flag: "--recurrent-halting-threshold",
        label: "recurrent halting threshold",
        section: "Recurrent Halting Options",
        type: "float",
        default: 0.95,
        nullable: false,
        choices: [],
      }),
      stackFixtureField({
        key: "recurrent_halting_stack_num_layers",
        section: "Recurrent Halting Stack Options",
        default: 2,
        nullable: false,
      }),
      stackFixtureField({
        key: "recurrent_halting_stack_hidden_dim",
        section: "Recurrent Halting Stack Options",
        default: 64,
        nullable: false,
      }),
      stackFixtureField({
        key: "recurrent_halting_stack_layer_norm_position",
        section: "Recurrent Halting Stack Options",
        default: "BEFORE",
        nullable: false,
      }),
    ],
  };
}

function expertsSamplerSchemaResponse() {
  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      configFixtureField({
        key: "sampler_threshold",
        configKey: "SAMPLER_THRESHOLD",
        flag: "--sampler-threshold",
        label: "sampler threshold",
        section: "Sampler Model Options",
        type: "float",
        default: 0,
      }),
      configFixtureField({
        key: "sampler_switch_loss_weight",
        configKey: "SAMPLER_SWITCH_LOSS_WEIGHT",
        flag: "--sampler-switch-loss-weight",
        label: "sampler switch loss weight",
        section: "Sampler Model Options",
        type: "float",
        default: 0,
      }),
      configFixtureField({
        key: "router_noisy_topk_flag",
        configKey: "ROUTER_NOISY_TOPK_FLAG",
        flag: "--router-noisy-topk-flag",
        label: "router noisy topk flag",
        section: "Router Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      stackFixtureField({
        key: "router_stack_hidden_dim",
        configKey: "ROUTER_STACK_HIDDEN_DIM",
        flag: "--router-stack-hidden-dim",
        label: "router stack hidden dim",
        section: "Router Stack Options",
        default: 32,
        nullable: false,
      }),
      stackFixtureField({
        key: "router_stack_num_layers",
        configKey: "ROUTER_STACK_NUM_LAYERS",
        flag: "--router-stack-num-layers",
        label: "router stack num layers",
        section: "Router Stack Options",
        default: 2,
        nullable: false,
      }),
      configFixtureField({
        key: "router_bias_flag",
        configKey: "ROUTER_BIAS_FLAG",
        flag: "--router-bias-flag",
        label: "router bias flag",
        section: "Router Stack Options",
        type: "bool",
        default: true,
        nullable: false,
        choices: [true, false],
      }),
    ],
  };
}

function expertsSamplerRouterControllerSchemaResponse() {
  const response = expertsSamplerSchemaResponse();
  return {
    ...response,
    fields: [
      ...response.fields,
      configFixtureField({
        key: "router_stack_gate_flag",
        section: "Router Gate Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "router_gate_stack_independent_flag",
        section: "Router Gate Stack Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      stackFixtureField({
        key: "router_gate_stack_hidden_dim",
        section: "Router Gate Stack Options",
        default: null,
        nullable: true,
      }),
    ],
  };
}

function expertsMixtureSchemaResponse() {
  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      configFixtureField({
        key: "expert_attention_flag",
        configKey: "EXPERT_ATTENTION_FLAG",
        flag: "--expert-attention-flag",
        label: "expert attention flag",
        section: "Mixture Of Experts Model Options",
        type: "bool",
        default: true,
        choices: [true, false],
      }),
      configFixtureField({
        key: "expert_attention_use_kv_expert_models_flag",
        configKey: "EXPERT_ATTENTION_USE_KV_EXPERT_MODELS_FLAG",
        flag: "--expert-attention-use-kv-expert-models-flag",
        label: "expert attention use kv expert models flag",
        section: "Mixture Of Experts Model Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "top_k",
        configKey: "TOP_K",
        flag: "--expert-top-k",
        label: "expert top k",
        section: "Mixture Of Experts Model Options",
        type: "int",
        default: 2,
      }),
      configFixtureField({
        key: "num_experts",
        configKey: "NUM_EXPERTS",
        flag: "--expert-num-experts",
        label: "expert num experts",
        section: "Mixture Of Experts Model Options",
        type: "int",
        default: 4,
      }),
      configFixtureField({
        key: "compute_expert_mixture_flag",
        configKey: "COMPUTE_EXPERT_MIXTURE_FLAG",
        flag: "--expert-compute-expert-mixture-flag",
        label: "expert compute expert mixture flag",
        section: "Mixture Of Experts Model Options",
        type: "bool",
        default: true,
        choices: [true, false],
      }),
      stackFixtureField({
        key: "expert_stack_hidden_dim",
        configKey: "EXPERT_STACK_HIDDEN_DIM",
        flag: "--expert-stack-hidden-dim",
        label: "expert stack hidden dim",
        section: "Expert Stack Options",
        default: 256,
      }),
      stackFixtureField({
        key: "expert_stack_num_layers",
        configKey: "EXPERT_STACK_NUM_LAYERS",
        flag: "--expert-stack-num-layers",
        label: "expert stack num layers",
        section: "Expert Stack Options",
        default: 2,
      }),
      configFixtureField({
        key: "expert_bias_flag",
        configKey: "EXPERT_BIAS_FLAG",
        flag: "--expert-bias-flag",
        label: "expert bias flag",
        section: "Expert Stack Options",
        type: "bool",
        default: true,
        choices: [true, false],
      }),
    ],
  };
}

function expertsMixtureWithoutAttentionModeFlagSchemaResponse() {
  const response = expertsMixtureSchemaResponse();
  return {
    ...response,
    fields: response.fields.filter(
      (field) => field.key !== "expert_attention_flag",
    ),
  };
}

function expertsMixtureControllerSchemaResponse() {
  const response = expertsMixtureSchemaResponse();
  return {
    ...response,
    fields: [
      ...response.fields,
      configFixtureField({
        key: "expert_stack_gate_flag",
        section: "Expert Gate Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "expert_gate_stack_independent_flag",
        section: "Expert Gate Stack Options",
        type: "bool",
        default: false,
        choices: [true, false],
      }),
      stackFixtureField({
        key: "expert_gate_stack_hidden_dim",
        section: "Expert Gate Stack Options",
        default: null,
        nullable: true,
      }),
    ],
  };
}

function gateOptionSchemaResponse() {
  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      configFixtureField({
        key: "gate_option",
        configKey: "GATE_OPTION",
        flag: "--gate-option",
        label: "gate option",
        section: "Gate Options",
        type: "enum",
        default: "MULTIPLIER",
        nullable: true,
        choices: ["MULTIPLIER", "ADDITION"],
      }),
      configFixtureField({
        key: "gate_activation",
        configKey: "GATE_ACTIVATION",
        flag: "--gate-activation",
        label: "gate activation",
        section: "Gate Options",
        type: "enum",
        default: "SIGMOID",
        nullable: true,
        choices: ["None", "SIGMOID", "TANH"],
      }),
      stackFixtureField({
        key: "gate_stack_hidden_dim",
        section: "Gate Stack Options",
        default: 128,
        nullable: false,
      }),
      stackFixtureField({
        key: "gate_stack_layer_norm_position",
        section: "Gate Stack Options",
        default: "BEFORE",
        nullable: false,
      }),
      stackFixtureField({
        key: "gate_stack_bias_flag",
        section: "Gate Stack Options",
        default: true,
        nullable: false,
      }),
      stackFixtureField({
        key: "gate_stack_num_layers",
        section: "Gate Stack Options",
        default: 2,
        nullable: false,
      }),
      configFixtureField({
        key: "recurrent_stack_gate_flag",
        configKey: "RECURRENT_STACK_GATE_FLAG",
        flag: "--recurrent-stack-gate-flag",
        label: "recurrent gate flag",
        section: "Recurrent Gate Options",
        type: "bool",
        default: false,
        nullable: false,
        choices: [true, false],
      }),
      configFixtureField({
        key: "recurrent_gate_option",
        configKey: "RECURRENT_GATE_OPTION",
        flag: "--recurrent-gate-option",
        label: "recurrent gate option",
        section: "Recurrent Gate Options",
        type: "enum",
        default: "MULTIPLIER",
        nullable: true,
        choices: ["MULTIPLIER", "ADDITION"],
      }),
      configFixtureField({
        key: "recurrent_gate_activation",
        configKey: "RECURRENT_GATE_ACTIVATION",
        flag: "--recurrent-gate-activation",
        label: "recurrent gate activation",
        section: "Recurrent Gate Options",
        type: "enum",
        default: "SIGMOID",
        nullable: true,
        choices: ["None", "SIGMOID", "TANH"],
      }),
      stackFixtureField({
        key: "recurrent_gate_stack_hidden_dim",
        section: "Recurrent Gate Stack Options",
        default: 128,
        nullable: false,
      }),
      stackFixtureField({
        key: "recurrent_gate_stack_layer_norm_position",
        section: "Recurrent Gate Stack Options",
        default: "BEFORE",
        nullable: false,
      }),
      stackFixtureField({
        key: "recurrent_gate_stack_bias_flag",
        section: "Recurrent Gate Stack Options",
        default: true,
        nullable: false,
      }),
      stackFixtureField({
        key: "recurrent_gate_stack_num_layers",
        section: "Recurrent Gate Stack Options",
        default: 2,
        nullable: false,
      }),
    ],
  };
}

function adaptiveComponentSchemaResponse() {
  const adaptiveField = (
    key: string,
    section: string,
    type: "bool" | "class" | "int",
    defaultValue: boolean | string | number | null,
    choices: Array<boolean | string> = [],
  ) => configFixtureField({
    key,
    configKey: key.toUpperCase(),
    flag: `--${key.replace(/_/g, "-")}`,
    label: key.replace(/_/g, " "),
    section,
    type,
    default: defaultValue,
    nullable: defaultValue === null,
    choices,
  });

  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      adaptiveField("weight_option_flag", "Weight Generator Options", "bool", false, [
        true,
        false,
      ]),
      adaptiveField("weight_option", "Weight Generator Options", "class", null, [
        "OuterProductDynamicWeightConfig",
      ]),
      adaptiveField(
        "weight_generator_stack_independent_flag",
        "Weight Generator Stack Options",
        "bool",
        false,
        [true, false],
      ),
      stackFixtureField({
        key: "weight_generator_stack_hidden_dim",
        section: "Weight Generator Stack Options",
        default: null,
      }),
      adaptiveField("bias_option_flag", "Bias Generator Options", "bool", false, [
        true,
        false,
      ]),
      adaptiveField("bias_option", "Bias Generator Options", "class", null, [
        "AdditiveDynamicBiasConfig",
      ]),
      adaptiveField("diagonal_option_flag", "Diagonal Generator Options", "bool", false, [
        true,
        false,
      ]),
      adaptiveField("diagonal_option", "Diagonal Generator Options", "class", null, [
        "CombinedDynamicDiagonalConfig",
      ]),
      adaptiveField("mask_option_flag", "Mask Options", "bool", false, [
        true,
        false,
      ]),
      adaptiveField("row_mask_option", "Mask Options", "class", null, [
        "WeightInformedScoreAxisMaskConfig",
      ]),
      adaptiveField(
        "mask_generator_stack_independent_flag",
        "Mask Stack Options",
        "bool",
        false,
        [true, false],
      ),
      stackFixtureField({
        key: "mask_generator_stack_hidden_dim",
        section: "Mask Stack Options",
        default: null,
      }),
      stackFixtureField({
        key: "adaptive_generator_stack_hidden_dim",
        section: "Adaptive Generator Stack Options",
        default: 256,
      }),
      stackFixtureField({
        key: "adaptive_generator_stack_num_layers",
        section: "Adaptive Generator Stack Options",
        default: 2,
      }),
    ],
  };
}

function boundaryModelSchemaResponse() {
  const boundaryField = (
    key: string,
    section: string,
    type: "bool" | "class" | "float" | "int",
    defaultValue: boolean | string | number | null,
    choices: Array<boolean | string> = [],
  ) => configFixtureField({
    key,
    configKey: key.toUpperCase(),
    flag: `--${key.replace(/_/g, "-")}`,
    label: key.replace(/_/g, " "),
    section,
    type,
    default: defaultValue,
    nullable: defaultValue === null,
    choices,
  });

  return {
    ...schemaResponse,
    fields: [
      ...schemaResponse.fields,
      boundaryField(
        "input_layer_weight_option",
        "Input Boundary Model Options",
        "class",
        null,
        ["OuterProductDynamicWeightConfig"],
      ),
      boundaryField(
        "input_layer_weight_decay_warmup_batches",
        "Input Boundary Model Options",
        "int",
        0,
      ),
      boundaryField(
        "input_layer_weight_decay_rate",
        "Input Boundary Model Options",
        "float",
        0,
      ),
      boundaryField(
        "input_layer_bias_option",
        "Input Boundary Model Options",
        "class",
        null,
        ["AdditiveDynamicBiasConfig"],
      ),
      boundaryField(
        "input_layer_diagonal_option",
        "Input Boundary Model Options",
        "class",
        null,
        ["CombinedDynamicDiagonalConfig"],
      ),
      boundaryField(
        "input_layer_row_mask_option",
        "Input Boundary Model Options",
        "class",
        null,
        ["WeightInformedScoreAxisMaskConfig"],
      ),
      boundaryField(
        "output_layer_weight_option",
        "Output Boundary Model Options",
        "class",
        null,
        ["OuterProductDynamicWeightConfig"],
      ),
      boundaryField(
        "output_layer_bias_option",
        "Output Boundary Model Options",
        "class",
        null,
        ["AdditiveDynamicBiasConfig"],
      ),
      boundaryField(
        "output_layer_diagonal_option",
        "Output Boundary Model Options",
        "class",
        null,
        ["CombinedDynamicDiagonalConfig"],
      ),
      boundaryField(
        "output_layer_row_mask_option",
        "Output Boundary Model Options",
        "class",
        null,
        ["WeightInformedScoreAxisMaskConfig"],
      ),
    ],
  };
}

describe("WorkbenchApp Full Config", () => {
  beforeEach(resetWorkbenchAppTestState);

  it("keeps full config controls out of the left sidebar", async () => {
    setupConfigScenario();
    renderWorkbench();

    expect(
      await screen.findByText("main_model.layers.0", undefined, { timeout: 5000 }),
    ).toBeInTheDocument();
    expect(
      await screen.findByRole(
        "button",
        { name: /open full config/i },
        { timeout: 5000 },
      ),
    ).toBeEnabled();
    expect(screen.queryByText("Sections")).not.toBeInTheDocument();
    expect(screen.queryByText("Fields")).not.toBeInTheDocument();
    expect(screen.queryByText("Changed")).not.toBeInTheDocument();
    expect(screen.queryByText("Layer Stack Options")).not.toBeInTheDocument();
    expect(screen.queryByText("Gate Stack Options")).not.toBeInTheDocument();
    expect(screen.queryByText("Modified Overrides")).not.toBeInTheDocument();
    expect(screen.queryByText("No overrides set")).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
  });

  it("keeps Full Config while browsing Runs and hides it for a selected historical target", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await waitForOpenFullConfigButton(user);

    await user.click(
      screen.getByRole("radio", { name: /^experiments$/i }),
    );

    await waitFor(() => {
      expect(screen.getByRole("radio", { name: /^experiments$/i }))
        .toHaveAttribute("aria-checked", "true");
      expect(screen.getByRole("button", { name: /open full config/i }))
        .toBeInTheDocument();
    });

    await selectTargetOption(user, "experiment", "test_model");
    await selectTargetOption(user, "dataset", "Mnist");
    await selectTargetOption(user, "preset", "BASELINE");
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: /open full config/i }))
        .not.toBeInTheDocument();
    });
  });

  it("keeps the global snapshot library out of the model sidebar", async () => {
    setupConfigScenario({
      configSnapshotsResponse: {
        modelType: "linears",
        model: "linear",
        snapshots: [],
      },
      configSnapshotLibraryResponse: {
        snapshots: [
          {
            id: "bert-snapshot",
            modelType: "bert",
            model: "linear",
            preset: "bert-baseline",
            name: "Bert tuned",
            overrides: { hidden_dim: "128" },
            createdAt: "2026-06-01T00:00:00.000Z",
            updatedAt: "2026-06-01T00:00:00.000Z",
          },
        ],
      },
    });
    renderWorkbench();

    await waitForOpenFullConfigButton();
    expect(screen.queryByRole("heading", { name: "Snapshots" }))
      .not.toBeInTheDocument();
    expect(screen.queryByText("Bert tuned")).not.toBeInTheDocument();
  });

  it("opens snapshot draft config from the preset sidebar action", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await waitForTargetValue("preset", "baseline");
    const createButton = await screen.findByRole("button", {
      name: "Create Snapshot",
    });
    await waitFor(() => expect(createButton).toBeEnabled());
    await user.click(createButton);

    const dialog = await screen.findByRole("dialog", {
      name: /full configuration/i,
    });
    expect(
      within(dialog).getByRole("button", { name: "Save as Snapshot" }),
    ).toBeInTheDocument();
  });

  it("creates a Config Snapshot directly from Model Full Config", async () => {
    const { configSnapshotCreateRequests } = setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", {
      name: /full configuration/i,
    });
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    await user.click(
      within(dialog).getByRole("button", { name: "Add Config Snapshot" }),
    );

    const saveDialog = await screen.findByRole("dialog", {
      name: "Add Config Snapshot",
    });
    await user.type(within(saveDialog).getByLabelText(/^name$/i), "Model wide");
    await user.click(
      within(saveDialog).getByRole("button", { name: "Add Snapshot" }),
    );

    await waitFor(() => expect(configSnapshotCreateRequests).toHaveLength(1));
    expect(configSnapshotCreateRequests[0]).toMatchObject({
      modelType: "linears",
      model: "linear",
      preset: "baseline",
      name: "Model wide",
      overrides: { hidden_dim: "128" },
    });
  });

  it("duplicates the selected snapshot as a new snapshot", async () => {
    const { configSnapshotCreateRequests, configSnapshotUpdateRequests } =
      setupConfigScenario({
        configSnapshotsResponse: {
          modelType: "linears",
          model: "linear",
          snapshots: [
            {
              id: "snapshot-wide",
              modelType: "linears",
              model: "linear",
              preset: "baseline",
              name: "Wide",
              overrides: { hidden_dim: "128" },
              createdAt: "2026-06-01T00:00:00.000Z",
              updatedAt: "2026-06-01T00:00:00.000Z",
            },
          ],
        },
      });
    renderWorkbench();
    const user = userEvent.setup();

    const snapshotsButton = await screen.findByRole("radio", {
      name: /snapshots/i,
    });
    await waitFor(() => expect(snapshotsButton).toBeEnabled());
    await user.click(snapshotsButton);
    await selectTargetOption(user, "snapshot", "Wide");
    expect(screen.getByRole("button", { name: /^snapshot$/i }))
      .toHaveTextContent("Wide");

    await user.click(screen.getByRole("button", { name: "Duplicate" }));
    const dialog = await screen.findByRole("dialog", {
      name: /full configuration/i,
    });
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "192");
    await user.click(
      within(dialog).getByRole("button", { name: "Save as Snapshot" }),
    );
    const saveDialog = await screen.findByRole("dialog", {
      name: "Save as Snapshot",
    });
    const saveButton = within(saveDialog).getByRole("button", {
      name: "Save Snapshot",
    });
    expect(saveButton).toBeDisabled();
    await user.type(
      within(saveDialog).getByLabelText(/^name$/i),
      "Wide copy",
    );
    await waitFor(() => expect(saveButton).toBeEnabled());
    await user.click(saveButton);

    await waitFor(() => expect(configSnapshotCreateRequests).toHaveLength(1));
    expect(configSnapshotCreateRequests[0]).toMatchObject({
      modelType: "linears",
      model: "linear",
      preset: "baseline",
      name: "Wide copy",
      overrides: { hidden_dim: "192" },
    });
    expect(configSnapshotUpdateRequests).toHaveLength(0);
  });

  it("edits the selected snapshot with an update request", async () => {
    const { configSnapshotCreateRequests, configSnapshotUpdateRequests } =
      setupConfigScenario({
        configSnapshotsResponse: {
          modelType: "linears",
          model: "linear",
          snapshots: [
            {
              id: "snapshot-wide",
              modelType: "linears",
              model: "linear",
              preset: "baseline",
              name: "Wide",
              overrides: { hidden_dim: "128" },
              createdAt: "2026-06-01T00:00:00.000Z",
              updatedAt: "2026-06-01T00:00:00.000Z",
            },
          ],
        },
      });
    renderWorkbench();
    const user = userEvent.setup();

    const snapshotsButton = await screen.findByRole("radio", {
      name: /snapshots/i,
    });
    await waitFor(() => expect(snapshotsButton).toBeEnabled());
    await user.click(snapshotsButton);
    await selectTargetOption(user, "snapshot", "Wide");
    await user.click(await screen.findByRole("button", { name: "Edit" }));

    const dialog = await screen.findByRole("dialog", {
      name: /full configuration/i,
    });
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "192");
    await user.click(
      within(dialog).getByRole("button", { name: "Save Snapshot Changes" }),
    );
    const saveDialog = await screen.findByRole("dialog", {
      name: "Save Snapshot Changes",
    });
    expect(within(saveDialog).getByLabelText(/^name$/i)).toHaveValue("Wide");
    await user.click(
      within(saveDialog).getByRole("button", {
        name: "Save Snapshot Changes",
      }),
    );

    await waitFor(() => expect(configSnapshotUpdateRequests).toHaveLength(1));
    expect(configSnapshotUpdateRequests[0]).toEqual({
      id: "snapshot-wide",
      body: {
        name: "Wide",
        overrides: { hidden_dim: "192" },
      },
    });
    expect(configSnapshotCreateRequests).toHaveLength(0);
  });

  it("opens the full config popup with section accordions expanded by default", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    const dialogHeader = dialog.querySelector("header");
    const dialogBody = dialogHeader?.nextElementSibling;
    const dialogFooter = dialog.querySelector("footer");
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 0 overrides/i,
    });
    const gateAccordion = within(dialog).getByRole("button", {
      name: /gate options section, 1 field, 0 overrides/i,
    });
    const layerSection = layerAccordion.closest("section");
    const gateSection = gateAccordion.closest("section");
    const sectionGrid = fullConfigSectionGridFor(layerAccordion);
    const closeButton = within(dialog).getByRole("button", {
      name: /close full config/i,
    });

    if (
      !(dialogHeader instanceof HTMLElement) ||
      !(dialogBody instanceof HTMLElement) ||
      !(dialogFooter instanceof HTMLElement) ||
      !(layerSection instanceof HTMLElement) ||
      !(gateSection instanceof HTMLElement)
    ) {
      throw new Error("Expected full config dialog chrome to render");
    }

    expect(dialog).toHaveClass(
      "rounded-dialog",
      "border",
      "border-line-hover",
      "bg-panel",
    );
    expect(dialog).not.toHaveClass("edge", "rounded-card", "bg-white/[0.018]");
    expect(dialogHeader).toHaveClass("border-line-soft");
    expect(dialogHeader).toContainElement(closeButton);
    expect(dialogHeader).not.toHaveClass("bg-panel/85");
    expect(dialogHeader).not.toHaveClass("border-line");
    expect(dialogBody).toHaveClass("overflow-y-auto");
    expect(dialogBody).toContainElement(layerAccordion);
    expect(dialogBody.nextElementSibling).toBe(dialogFooter);
    expect(dialogBody).not.toHaveClass("bg-bg-2/80");
    expect(dialogFooter).toHaveClass("border-line-soft");
    expect(dialogFooter).not.toHaveClass("bg-panel/85");
    expect(dialogFooter).not.toHaveClass("border-line");
    expect(closeButton).toHaveClass("border-line-soft", "bg-white/[0.025]");
    expect(closeButton).not.toHaveClass("bg-white/[0.035]");
    expect(sectionGrid).toBe(fullConfigSectionGridFor(gateAccordion));
    expectFullConfigSectionGrid(sectionGrid);
    expect(layerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(layerAccordion).toHaveAttribute("aria-controls");
    expect(gateAccordion).toHaveAttribute("aria-expanded", "false");
    expect(gateAccordion).toHaveAttribute("aria-controls");
    expect(gateAccordion).toBeDisabled();
    expect(layerAccordion.closest("h3")).toHaveClass("h-full");
    expect(layerAccordion).toHaveClass("h-full");
    expect(gateAccordion.closest("h3")).toHaveClass("h-full");
    expect(gateAccordion).toHaveClass("h-full");
    expect(layerAccordion).toHaveClass("overflow-hidden", "bg-white/[0.055]");
    expect(gateAccordion).toHaveClass("overflow-hidden", "bg-white/[0.025]");
    expect(layerSection).toHaveClass(
      "grid",
      "min-w-0",
      "content-start",
      "gap-2",
      "relative",
      "overflow-visible",
      "rounded-panel",
      "border",
      "border-line",
      "bg-panel-2/70",
      "shadow-card",
      "focus-within:z-30",
    );
    expect(layerSection).not.toHaveClass("overflow-hidden");
    expect(layerSection).not.toHaveClass("px-panel");
    expect(layerSection).not.toHaveClass("rounded-[12px]", "bg-panel/80");
    expect(gateSection).toHaveClass(
      "grid",
      "min-w-0",
      "content-start",
      "gap-2",
      "relative",
      "overflow-visible",
      "rounded-panel",
      "border",
      "border-line-soft",
      "bg-white/[0.012]",
      "shadow-card-subtle",
      "focus-within:z-30",
    );
    expect(gateSection).not.toHaveClass("overflow-hidden");
    expect(gateSection).not.toHaveClass("px-panel");
    expect(gateSection).not.toHaveClass("rounded-[12px]", "bg-panel/70");
    const sectionNav = within(dialog).getByRole("navigation", {
      name: /full config sections/i,
    });
    expect(
      within(sectionNav).getByRole("button", {
        name: /jump to layer hidden stack options/i,
      }),
    ).toBeInTheDocument();
    expect(layerAccordion).not.toHaveTextContent(/3 fields|0 overrides/i);
    expect(within(layerSection).getByLabelText("3 fields")).not.toHaveAttribute("tabindex");
    expect(within(layerSection).getByLabelText("0 overrides")).not.toHaveAttribute("tabindex");
    expect(within(gateSection).getByLabelText("1 field")).not.toHaveAttribute("tabindex");
    expect(within(gateSection).getByLabelText("0 overrides")).not.toHaveAttribute("tabindex");
    expect(within(dialog).getByLabelText("4 fields")).toHaveTextContent("4");
    expect(within(dialog).getByLabelText("4 fields")).not.toHaveTextContent("4 fields");
    const hiddenDimControl = within(dialog).getByLabelText(/hidden dim/i);
    const gateSwitch = within(gateSection).getByRole("switch", { name: /enabled/i });

    expect(hiddenDimControl).toBeInTheDocument();
    expectResponsiveConfigFieldGrid(configFieldGridFor(hiddenDimControl));
    expect(hiddenDimControl).toHaveClass("h-10", "px-3", "py-2");
    expect(within(dialog).getByLabelText(/activation/i)).toBeInTheDocument();
    expect(gateSwitch).toBeInTheDocument();
    expect(gateAccordion).not.toContainElement(gateSwitch);
    expect(gateSwitch.parentElement).toHaveClass("inline-flex", "items-center", "px-2.5");
    expect(gateSwitch.parentElement).not.toHaveTextContent(/gate flag\s*Off/i);
    expectHeaderControlBeforeMetric(gateSection, "Enabled", "1 field");
    expect(within(dialog).queryByText("--hidden-dim")).not.toBeInTheDocument();
    expect(within(dialog).queryByText("--stack-gate-flag")).not.toBeInTheDocument();
  });

  it("shows backend field descriptions from the full config label help button", async () => {
    setupConfigScenario({
      schemaResponse: schemaResponseWithDescriptions({
        hidden_dim:
          "Sets the hidden feature width used by the main layer stack.",
      }),
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const helpButton = within(dialog).getByRole("button", {
      name: /show description for hidden dim/i,
    });
    const tooltipId = helpButton.getAttribute("aria-describedby");
    const tooltip = tooltipId ? document.getElementById(tooltipId) : null;

    if (!(tooltip instanceof HTMLElement)) {
      throw new Error("Expected field description tooltip to render");
    }

    expect(tooltip).toHaveClass("sr-only");
    await user.hover(helpButton);
    expect(tooltip).toHaveTextContent("hidden feature width");
    expect(tooltip).not.toHaveClass("sr-only");
    expect(tooltip).toHaveStyle({
      width: "min(22rem, calc(100vw - 2rem))",
      maxWidth: "calc(100vw - 2rem)",
      overflowWrap: "normal",
      wordBreak: "normal",
    });
    expect(tooltip).not.toHaveClass("w-max");

    await user.unhover(helpButton);
    expect(tooltip).toHaveClass("sr-only");
    fireEvent.focus(helpButton);
    expect(tooltip).not.toHaveClass("sr-only");
  });

  it("keeps layer stack-prefixed fields in the parent accordion", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          configFixtureField({
            key: "stack_dropout_probability",
            configKey: "STACK_DROPOUT_PROBABILITY",
            flag: "--stack-dropout-probability",
            label: "stack dropout probability",
            section: "Layer Stack Options",
            type: "float",
            default: 0.2,
            nullable: false,
            choices: [],
          }),
        ],
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const layerAccordion = within(dialog).getByRole("button", {
      name: /^layer hidden stack options section, 4 fields, 0 overrides/i,
    });

    if (layerAccordion.getAttribute("aria-expanded") !== "true") {
      await user.click(layerAccordion);
    }

    const layerSection = fullConfigSectionFor(layerAccordion);
    expect(
      within(layerSection).queryByRole("button", {
        name: /^layer stack section,/i,
      }),
    ).not.toBeInTheDocument();

    const layerDirectGrid = directFieldGridFor(layerAccordion);
    expect(within(layerDirectGrid).getByLabelText(/hidden dim/i))
      .toBeInTheDocument();
    expect(within(layerDirectGrid).getByLabelText(/num layers/i))
      .toBeInTheDocument();
    expect(within(layerDirectGrid).getByLabelText(/activation/i))
      .toBeInTheDocument();
  });

  it("shows shared layer stack submodule defaults as a top-level accordion", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          configFixtureField({
            key: "submodule_stack_hidden_dim",
            configKey: "SUBMODULE_STACK_HIDDEN_DIM",
            flag: "--submodule-hidden-dim",
            label: "submodule hidden dim",
            section: "Layer Stack Submodule Options",
            type: "int",
            default: 256,
            nullable: false,
            choices: [],
          }),
          configFixtureField({
            key: "submodule_stack_activation",
            configKey: "SUBMODULE_STACK_ACTIVATION",
            flag: "--submodule-stack-activation",
            label: "submodule stack activation",
            section: "Layer Stack Submodule Options",
            type: "enum",
            default: "GELU",
            nullable: false,
            choices: ["GELU", "MISH"],
          }),
        ],
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const submoduleAccordion = within(dialog).getByRole("button", {
      name: /shared submodule stack defaults section, 2 fields, 0 overrides/i,
    });

    expect(submoduleAccordion).toHaveAttribute("aria-expanded", "false");
    await user.click(submoduleAccordion);
    expect(
      within(dialog).queryByRole("button", {
        name: /submodule stack options section/i,
      }),
    ).not.toBeInTheDocument();
    const submoduleDirectGrid = directFieldGridFor(submoduleAccordion);
    expect(within(submoduleDirectGrid).getByLabelText(/submodule hidden dim/i))
      .toBeInTheDocument();
    expect(within(submoduleDirectGrid).getByLabelText(/activation/i))
      .toBeInTheDocument();
  });

  it("locks controlled config accordions until their header flag is enabled", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          stackFixtureField({
            key: "gate_stack_hidden_dim",
            section: "Gate Stack Options",
            default: 256,
            nullable: false,
          }),
          configFixtureField({
            key: "stack_halting_flag",
            configKey: "STACK_HALTING_FLAG",
            flag: "--stack-halting-flag",
            label: "halting flag",
            section: "Halting Options",
            type: "bool",
            default: false,
            nullable: false,
            choices: [true, false],
          }),
          configFixtureField({
            key: "halting_threshold",
            configKey: "HALTING_THRESHOLD",
            flag: "--halting-threshold",
            label: "halting threshold",
            section: "Halting Options",
            type: "float",
            default: 0.99,
            nullable: false,
            choices: [],
          }),
          configFixtureField({
            key: "recurrent_flag",
            configKey: "RECURRENT_FLAG",
            flag: "--recurrent-flag",
            label: "recurrent flag",
            section: "Recurrent Layer Options",
            type: "bool",
            default: false,
            nullable: false,
            choices: [true, false],
          }),
          configFixtureField({
            key: "recurrent_max_steps",
            configKey: "RECURRENT_MAX_STEPS",
            flag: "--recurrent-max-steps",
            label: "recurrent max steps",
            section: "Recurrent Layer Options",
            type: "int",
            default: 4,
            nullable: false,
            choices: [],
          }),
        ],
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const gateAccordion = within(dialog).getByRole("button", {
      name: /gate options section, 1 field, 0 overrides/i,
    });
    const haltingAccordion = within(dialog).getByRole("button", {
      name: /halting options section, 2 fields, 0 overrides/i,
    });
    const recurrentAccordion = within(dialog).getByRole("button", {
      name: /recurrent layer options section, 2 fields, 0 overrides/i,
    });
    const gateSection = fullConfigSectionFor(gateAccordion);
    const haltingSection = fullConfigSectionFor(haltingAccordion);
    const recurrentSection = fullConfigSectionFor(recurrentAccordion);

    expect(gateAccordion).toHaveAttribute("aria-expanded", "false");
    expect(haltingAccordion).toHaveAttribute("aria-expanded", "false");
    expect(recurrentAccordion).toHaveAttribute("aria-expanded", "false");
    expect(gateAccordion).toBeDisabled();
    expect(haltingAccordion).toBeDisabled();
    expect(recurrentAccordion).toBeDisabled();
    expectHeaderControlBeforeMetric(gateSection, "Enabled", "1 field");
    expectHeaderControlBeforeMetric(haltingSection, "Enabled", "2 fields");
    expectHeaderControlBeforeMetric(recurrentSection, "Enabled", "2 fields");
    expect(within(gateSection).getByLabelText("0 overrides")).toBeInTheDocument();
    expect(within(haltingSection).getByLabelText("0 overrides")).toBeInTheDocument();
    expect(within(recurrentSection).getByLabelText("0 overrides")).toBeInTheDocument();
    expect(within(gateSection).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
    expect(within(haltingSection).queryByLabelText(/halting threshold/i)).not.toBeInTheDocument();
    expect(within(recurrentSection).queryByLabelText(/recurrent max steps/i)).not.toBeInTheDocument();

    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });
    await user.type(search, "gate stack hidden");
    const searchPopup = fullConfigSearchPopup(dialog);
    const gateHiddenSearchRow = fullConfigSearchResultRow(
      searchPopup,
      /hidden dim/i,
    );
    expect(
      within(gateHiddenSearchRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeDisabled();
    expect(gateHiddenSearchRow).toHaveTextContent(
      /enable gate flag before editing gate options/i,
    );

    await user.click(within(dialog).getByRole("button", { name: /clear config search/i }));
    await user.click(sectionHeaderSwitchFor(gateSection, /enabled/i));
    const currentHaltingSection = fullConfigSectionFor(
      within(dialog).getByRole("button", {
        name: /halting options section, 2 fields, 0 overrides/i,
      }),
    );
    await user.click(sectionHeaderSwitchFor(currentHaltingSection, /enabled/i));
    const currentRecurrentSection = fullConfigSectionFor(
      within(dialog).getByRole("button", {
        name: /recurrent layer options section, 2 fields, 0 overrides/i,
      }),
    );
    await user.click(sectionHeaderSwitchFor(currentRecurrentSection, /enabled/i));

    const enabledGateAccordion = within(dialog).getByRole("button", {
      name: /gate options section, 1 field, 1 override/i,
    });
    const enabledHaltingAccordion = within(dialog).getByRole("button", {
      name: /halting options section, 2 fields, 1 override/i,
    });
    const enabledRecurrentAccordion = within(dialog).getByRole("button", {
      name: /recurrent layer options section, 2 fields, 1 override/i,
    });
    const enabledGateSection = fullConfigSectionFor(enabledGateAccordion);
    const enabledHaltingSection = fullConfigSectionFor(enabledHaltingAccordion);
    const enabledRecurrentSection = fullConfigSectionFor(enabledRecurrentAccordion);

    expect(enabledGateAccordion).toHaveAttribute("aria-expanded", "true");
    expect(enabledHaltingAccordion).toHaveAttribute("aria-expanded", "true");
    expect(enabledRecurrentAccordion).toHaveAttribute("aria-expanded", "true");
    expectHeaderControlBeforeMetric(enabledGateSection, "Enabled", "1 field");
    expectHeaderControlBeforeMetric(enabledHaltingSection, "Enabled", "2 fields");
    expectHeaderControlBeforeMetric(enabledRecurrentSection, "Enabled", "2 fields");
    expect(within(enabledGateSection).getByLabelText("1 override")).toBeInTheDocument();
    expect(within(enabledHaltingSection).getByLabelText("1 override")).toBeInTheDocument();
    expect(within(enabledRecurrentSection).getByLabelText("1 override")).toBeInTheDocument();
    expectNoHeaderControlInAccordionBody(enabledGateAccordion, "Enabled");
    expectNoHeaderControlInAccordionBody(enabledHaltingAccordion, "Enabled");
    expectNoHeaderControlInAccordionBody(enabledRecurrentAccordion, "Enabled");
    expect(within(enabledGateSection).getAllByLabelText(/hidden dim/i).length)
      .toBeGreaterThan(0);
    expect(within(enabledHaltingSection).getByLabelText(/^threshold$/i))
      .toBeInTheDocument();
    expect(within(enabledRecurrentSection).getByLabelText(/^max steps$/i))
      .toBeInTheDocument();
  });

  it("uses adaptive option flags as section header controls", async () => {
    setupConfigScenario({ schemaResponse: adaptiveComponentSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const weightAccordion = within(dialog).getByRole("button", {
      name: /^weight generator options section, 2 fields, 0 overrides/i,
    });
    const biasAccordion = within(dialog).getByRole("button", {
      name: /^bias generator options section, 2 fields, 0 overrides/i,
    });
    const diagonalAccordion = within(dialog).getByRole("button", {
      name: /^diagonal generator options section, 2 fields, 0 overrides/i,
    });
    const maskAccordion = within(dialog).getByRole("button", {
      name: /^mask options section, 2 fields, 0 overrides/i,
    });
    const weightSection = fullConfigSectionFor(weightAccordion);
    const biasSection = fullConfigSectionFor(biasAccordion);
    const diagonalSection = fullConfigSectionFor(diagonalAccordion);
    const maskSection = fullConfigSectionFor(maskAccordion);

    expect(weightAccordion).toBeDisabled();
    expect(biasAccordion).toBeDisabled();
    expect(diagonalAccordion).toBeDisabled();
    expect(maskAccordion).toBeDisabled();
    expectHeaderControlBeforeMetric(
      weightSection,
      "Enabled",
      "2 fields",
    );
    expectHeaderControlBeforeMetric(biasSection, "Enabled", "2 fields");
    expectHeaderControlBeforeMetric(
      diagonalSection,
      "Enabled",
      "2 fields",
    );
    expectHeaderControlBeforeMetric(
      maskSection,
      "Enabled",
      "2 fields",
    );
    expect(within(dialog).queryByLabelText(/^weight option$/i))
      .not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/^row mask option$/i))
      .not.toBeInTheDocument();

    await user.click(
      within(weightSection).getByRole("switch", { name: /^enabled$/i }),
    );
    await user.click(
      within(maskSection).getByRole("switch", { name: /^enabled$/i }),
    );

    const enabledWeightAccordion = within(dialog).getByRole("button", {
      name: /^weight generator options section, 2 fields, 2 overrides/i,
    });
    const enabledMaskAccordion = within(dialog).getByRole("button", {
      name: /^mask options section, 2 fields, 2 overrides/i,
    });
    const weightDirectGrid = directFieldGridFor(enabledWeightAccordion);
    const maskDirectGrid = directFieldGridFor(enabledMaskAccordion);
    const weightGeneratorAccordion = within(
      fullConfigSectionFor(enabledWeightAccordion),
    ).getByRole("button", {
      name: /^weight generator stack options section, 2 fields, 0 overrides/i,
    });
    const maskGeneratorAccordion = within(
      fullConfigSectionFor(enabledMaskAccordion),
    ).getByRole("button", {
      name: /^mask stack options section, 2 fields, 0 overrides/i,
    });

    expect(within(weightDirectGrid).getByLabelText(/^weight option$/i))
      .toBeInTheDocument();
    expect(within(maskDirectGrid).getByLabelText(/^row mask option$/i))
      .toBeInTheDocument();
    expect(weightGeneratorAccordion).toBeDisabled();
    expect(maskGeneratorAccordion).toBeDisabled();
    expectHeaderControlBeforeMetric(
      fullConfigSectionFor(weightGeneratorAccordion),
      "Use custom stack",
      "2 fields",
    );
    expectHeaderControlBeforeMetric(
      fullConfigSectionFor(maskGeneratorAccordion),
      "Use custom stack",
      "2 fields",
    );

    const adaptiveStackOptionsAccordion = within(dialog).getByRole("button", {
      name: /^adaptive generator stack options section, 2 fields, 0 overrides/i,
    });
    await user.click(adaptiveStackOptionsAccordion);
    const adaptiveStackDirectGrid = directFieldGridFor(adaptiveStackOptionsAccordion);

    expect(
      within(adaptiveStackDirectGrid).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();

    await user.click(
      within(fullConfigSectionFor(enabledMaskAccordion)).getByRole("switch", {
        name: /^use custom stack$/i,
      }),
    );
    expect(
      within(accordionPanelFor(maskGeneratorAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();

    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });
    await user.type(search, "weight generator stack hidden");
    const hiddenDimRow = fullConfigSearchResultRow(
      fullConfigSearchPopup(dialog),
      /hidden dim/i,
    );
    expect(
      within(hiddenDimRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeDisabled();
    expect(hiddenDimRow).toHaveTextContent(
      /enable weight generator stack independent flag before editing weight generator stack options/i,
    );
    await user.click(within(dialog).getByRole("button", { name: /clear config search/i }));

    await user.click(
      within(fullConfigSectionFor(enabledWeightAccordion)).getByRole("switch", {
        name: /^use custom stack$/i,
      }),
    );
    const enabledWeightGeneratorAccordion = within(dialog).getByRole("button", {
      name: /^weight generator stack options section, 2 fields, 1 override/i,
    });

    expect(
      within(accordionPanelFor(enabledWeightGeneratorAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
  });

  it("uses nested option accordions for boundary model sections", async () => {
    setupConfigScenario({ schemaResponse: boundaryModelSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const inputAccordion = within(dialog).getByRole("button", {
      name: /^input boundary model options section, 6 fields, 0 overrides/i,
    });
    const outputAccordion = within(dialog).getByRole("button", {
      name: /^output boundary model options section, 4 fields, 0 overrides/i,
    });

    expect(inputAccordion).toBeEnabled();
    expect(outputAccordion).toBeEnabled();

    await user.click(inputAccordion);
    await user.click(outputAccordion);

    const inputPanel = accordionPanelFor(inputAccordion);
    const outputPanel = accordionPanelFor(outputAccordion);

    const disabledWeightGroup = within(inputPanel).getByRole("button", {
      name: /^weight boundary model group, 3 fields, 0 overrides/i,
    });
    const inputWeightGroup = configFieldGroupFor(inputAccordion, "Weight");
    const inputWeightSwitch = within(inputWeightGroup).getByRole("switch", {
      name: /^input layer weight option$/i,
    });
    const outputWeightSwitch = within(
      configFieldGroupFor(outputAccordion, "Weight"),
    ).getByRole("switch", {
      name: /^output layer weight option$/i,
    });

    expect(disabledWeightGroup).toBeDisabled();
    expect(inputWeightGroup).toHaveClass("overflow-visible");
    expect(inputWeightSwitch).toHaveAttribute("aria-checked", "false");
    expect(outputWeightSwitch).toHaveAttribute("aria-checked", "false");
    expect(
      within(inputPanel).queryByRole("button", {
        name: /^input layer weight option$/i,
      }),
    ).not.toBeInTheDocument();
    expect(
      within(inputPanel).queryByRole("textbox", {
        name: /^input layer weight decay warmup batches$/i,
      }),
    ).not.toBeInTheDocument();
    expect(
      within(inputPanel).queryByRole("textbox", {
        name: /^input layer weight decay rate$/i,
      }),
    ).not.toBeInTheDocument();

    await user.click(inputWeightSwitch);

    const enabledWeightGroup = within(inputPanel).getByRole("button", {
      name: /^weight boundary model group, 3 fields, 1 override/i,
    });
    const enabledWeightPanel = accordionPanelFor(enabledWeightGroup);
    const inputWeightOption = within(enabledWeightPanel).getByRole("button", {
      name: /^input layer weight option$/i,
    });
    const warmupBatchesInput = within(enabledWeightPanel).getByRole("textbox", {
      name: /^input layer weight decay warmup batches$/i,
    });
    const decayRateInput = within(enabledWeightPanel).getByRole("textbox", {
      name: /^input layer weight decay rate$/i,
    });

    expect(enabledWeightGroup).toBeEnabled();
    expect(enabledWeightGroup).toHaveAttribute("aria-expanded", "true");
    expect(inputWeightSwitch).toHaveAttribute("aria-checked", "true");
    expect(inputWeightOption).toHaveTextContent("OuterProductDynamicWeightConfig");
    expect(warmupBatchesInput).toHaveAttribute("placeholder", "e.g. 128…");
    expect(decayRateInput).toHaveAttribute("placeholder", "e.g. 0.1…");

    await user.click(inputWeightOption);

    expect(
      screen.getByRole("option", { name: /^OuterProductDynamicWeightConfig$/i }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /^None$/i })).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("option", { name: /^OuterProductDynamicWeightConfig$/i }),
    );
    await user.click(inputWeightSwitch);

    expect(
      within(inputPanel).getByRole("button", {
        name: /^weight boundary model group, 3 fields, 0 overrides/i,
      }),
    ).toBeDisabled();
    expect(
      within(inputPanel).queryByRole("button", {
        name: /^input layer weight option$/i,
      }),
    ).not.toBeInTheDocument();
    expect(
      within(outputPanel).getByRole("button", {
        name: /^weight boundary model group, 1 field, 0 overrides/i,
      }),
    ).toBeDisabled();
  });

  it("renders gate option enum selects in controlled gate sections", async () => {
    setupConfigScenario({ schemaResponse: gateOptionSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const gateAccordion = within(dialog).getByRole("button", {
      name: /^gate options section, 3 fields, 0 overrides/i,
    });
    const gateSection = fullConfigSectionFor(gateAccordion);
    const recurrentLayerAccordion = within(dialog).getByRole("button", {
      name: /^recurrent layer options section, 0 fields, 0 overrides/i,
    });
    const recurrentLayerSection = fullConfigSectionFor(recurrentLayerAccordion);

    expect(gateAccordion).toBeDisabled();
    expect(recurrentLayerAccordion).toBeEnabled();
    await user.click(recurrentLayerAccordion);
    const recurrentGateAccordion = within(recurrentLayerSection).getByRole("button", {
      name: /^recurrent gate options section, 3 fields, 0 overrides/i,
    });
    expect(recurrentGateAccordion).toBeDisabled();
    expect(within(dialog).queryByLabelText(/^gate option$/i))
      .not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/^gate activation$/i))
      .not.toBeInTheDocument();
    expect(
      within(fullConfigSectionFor(gateAccordion)).queryByRole("button", {
        name: /gate stack options section/i,
      }),
    )
      .not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/^recurrent gate option$/i))
      .not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/^recurrent gate activation$/i))
      .not.toBeInTheDocument();

    await user.click(sectionHeaderSwitchFor(gateSection, /^enabled$/i));

    const enabledGateAccordion = within(dialog).getByRole("button", {
      name: /^gate options section, 3 fields, 1 override/i,
    });
    if (enabledGateAccordion.getAttribute("aria-expanded") !== "true") {
      await user.click(enabledGateAccordion);
    }
    const gateDirectGrid = directFieldGridFor(enabledGateAccordion);
    const gateModelStackAccordion = within(
      fullConfigSectionFor(enabledGateAccordion),
    ).getByRole("button", {
      name: /gate stack options section, 4 fields, 0 overrides/i,
    });
    const gateOption = within(gateDirectGrid).getByLabelText(/^option$/i);
    expect(gateOption).toHaveTextContent("MULTIPLIER");
    const gateActivation = within(gateDirectGrid).getByLabelText(/^activation$/i);
    expect(gateActivation).toHaveTextContent("SIGMOID");
    expect(within(gateDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(
      within(accordionPanelFor(gateModelStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(gateModelStackAccordion)).getByLabelText(
        /layer norm position/i,
      ),
    ).toBeInTheDocument();
    expectBooleanSegmentedControl(
      accordionPanelFor(gateModelStackAccordion),
      /bias flag/i,
    );
    expect(
      within(accordionPanelFor(gateModelStackAccordion)).getByLabelText(
        /num layers/i,
      ),
    ).toBeInTheDocument();

    const enabledGateSection = fullConfigSectionFor(enabledGateAccordion);
    expect(enabledGateSection).toHaveClass(
      "relative",
      "overflow-visible",
      "focus-within:z-30",
    );
    expect(enabledGateSection).not.toHaveClass("overflow-hidden");

    const gateOptionRoot = gateOption.parentElement;
    if (!(gateOptionRoot instanceof HTMLElement)) {
      throw new Error("Expected gate option dropdown root to render");
    }
    await user.click(gateOption);
    expect(gateOption).toHaveAttribute("aria-expanded", "true");
    const gateOptions = await within(gateOptionRoot).findByRole("listbox", {
      name: /option options/i,
    });
    expect(within(gateOptions).getByRole("option", { name: "ADDITION" }))
      .toBeInTheDocument();
    await user.click(within(gateOptions).getByRole("option", { name: "ADDITION" }));
    await waitFor(() => {
      expect(within(gateOptionRoot).queryByRole("listbox")).not.toBeInTheDocument();
    });
    expect(gateOption).toHaveTextContent("ADDITION");

    await user.click(
      within(recurrentLayerSection).getByRole("switch", {
        name: /^enabled$/i,
      }),
    );

    const enabledRecurrentGateAccordion = within(recurrentLayerSection).getByRole(
      "button",
      {
        name: /^recurrent gate options section, 3 fields, 1 override/i,
      },
    );
    if (enabledRecurrentGateAccordion.getAttribute("aria-expanded") !== "true") {
      await user.click(enabledRecurrentGateAccordion);
    }
    const recurrentGateDirectGrid = directFieldGridFor(
      enabledRecurrentGateAccordion,
    );
    const recurrentGateModelStackAccordion = within(
      fullConfigSectionFor(enabledRecurrentGateAccordion),
    ).getByRole("button", {
      name: /recurrent gate stack options section, 4 fields, 0 overrides/i,
    });
    const recurrentGateOption = within(recurrentGateDirectGrid).getByLabelText(
      /^option$/i,
    );
    const recurrentGateActivation = within(
      recurrentGateDirectGrid,
    ).getByLabelText(/^activation$/i);
    expect(recurrentGateOption).toHaveTextContent("MULTIPLIER");
    expect(recurrentGateActivation).toHaveTextContent("SIGMOID");
    expect(
      within(recurrentGateDirectGrid).queryByLabelText(
        /hidden dim/i,
      ),
    ).not.toBeInTheDocument();
    expect(
      within(accordionPanelFor(recurrentGateModelStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(recurrentGateModelStackAccordion)).getByLabelText(
        /layer norm position/i,
      ),
    ).toBeInTheDocument();
    expectBooleanSegmentedControl(
      accordionPanelFor(recurrentGateModelStackAccordion),
      /bias flag/i,
    );
    expect(
      within(accordionPanelFor(recurrentGateModelStackAccordion)).getByLabelText(
        /num layers/i,
      ),
    ).toBeInTheDocument();
  });

  it("groups halting, memory, and recurrent stack prefixes into nested config accordions", async () => {
    setupConfigScenario({ schemaResponse: nestedControlledSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const haltingAccordion = within(dialog).getByRole("button", {
      name: /halting options section, 2 fields, 0 overrides/i,
    });
    const memoryAccordion = within(dialog).getByRole("button", {
      name: /memory options section, 4 fields, 0 overrides/i,
    });
    const recurrentAccordion = within(dialog).getByRole("button", {
      name: /recurrent layer options section, 2 fields, 0 overrides/i,
    });
    const haltingSection = fullConfigSectionFor(haltingAccordion);
    const memorySection = fullConfigSectionFor(memoryAccordion);
    const recurrentSection = fullConfigSectionFor(recurrentAccordion);

    await user.click(sectionHeaderSwitchFor(haltingSection, /enabled/i));
    await user.click(sectionHeaderSwitchFor(memorySection, /enabled/i));
    await user.click(sectionHeaderSwitchFor(recurrentSection, /enabled/i));

    const enabledHaltingAccordion = within(dialog).getByRole("button", {
      name: /halting options section, 2 fields, 1 override/i,
    });
    const enabledMemoryAccordion = within(dialog).getByRole("button", {
      name: /memory options section, 4 fields, 1 override/i,
    });
    const enabledRecurrentAccordion = within(dialog).getByRole("button", {
      name: /recurrent layer options section, 2 fields, 1 override/i,
    });
    const haltingDirectGrid = directFieldGridFor(enabledHaltingAccordion);
    const memoryDirectGrid = directFieldGridFor(enabledMemoryAccordion);
    const recurrentDirectGrid = directFieldGridFor(enabledRecurrentAccordion);
    const haltingStackAccordion = within(haltingSection).getByRole("button", {
      name: /halting stack options section, 3 fields, 0 overrides/i,
    });
    const memoryStackAccordion = within(memorySection).getByRole("button", {
      name: /memory stack options section, 5 fields, 0 overrides/i,
    });
    const recurrentGateAccordion = within(recurrentSection).getByRole("button", {
      name: /recurrent gate options section, 1 field, 0 overrides/i,
    });
    const recurrentHaltingAccordion = within(recurrentSection).getByRole("button", {
      name: /recurrent halting options section, 2 fields, 0 overrides/i,
    });

    expect(haltingAccordion).toHaveAttribute("aria-expanded", "true");
    expect(memoryAccordion).toHaveAttribute("aria-expanded", "true");
    expect(recurrentAccordion).toHaveAttribute("aria-expanded", "true");
    expectHeaderControlBeforeMetric(haltingSection, "Enabled", "2 fields");
    expectHeaderControlBeforeMetric(memorySection, "Enabled", "4 fields");
    expectHeaderControlBeforeMetric(recurrentSection, "Enabled", "2 fields");
    expect(within(haltingDirectGrid).getByLabelText(/^threshold$/i))
      .toBeInTheDocument();
    expect(within(haltingDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(haltingDirectGrid).queryByLabelText(/layer norm position/i))
      .not.toBeInTheDocument();
    expect(within(memoryDirectGrid).getByLabelText(/^option$/i))
      .toBeInTheDocument();
    expect(within(memoryDirectGrid).getByLabelText(/^position option$/i))
      .toBeInTheDocument();
    expect(
      within(memoryDirectGrid).getByLabelText(
        /test time training learning rate/i,
      ),
    ).toBeInTheDocument();
    expect(within(memoryDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(memoryDirectGrid).queryByLabelText(/num layers/i))
      .not.toBeInTheDocument();
    expect(within(memoryDirectGrid).queryByLabelText(/activation/i))
      .not.toBeInTheDocument();
    expect(within(recurrentDirectGrid).getByLabelText(/^max steps$/i))
      .toBeInTheDocument();
    expect(within(recurrentDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(recurrentDirectGrid).queryByLabelText(/^threshold$/i))
      .not.toBeInTheDocument();
    expect(fullConfigSectionGridFor(haltingStackAccordion)).not.toBe(
      fullConfigSectionGridFor(enabledHaltingAccordion),
    );
    expect(fullConfigSectionGridFor(memoryStackAccordion)).not.toBe(
      fullConfigSectionGridFor(enabledMemoryAccordion),
    );
    expect(fullConfigSectionGridFor(recurrentGateAccordion)).not.toBe(
      fullConfigSectionGridFor(enabledRecurrentAccordion),
    );

    expect(
      within(accordionPanelFor(haltingStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(haltingStackAccordion)).getByLabelText(
        /layer norm position/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(memoryStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(memoryStackAccordion)).getByLabelText(
        /layer norm position/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(memoryStackAccordion)).getByLabelText(
        /num layers/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(memoryStackAccordion)).getByLabelText(
        /activation/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(memoryStackAccordion)).getByLabelText(
        /dropout probability/i,
      ),
    ).toBeInTheDocument();
    expect(recurrentGateAccordion).toBeDisabled();
    expect(recurrentHaltingAccordion).toBeDisabled();
    const recurrentGateSection = fullConfigSectionFor(recurrentGateAccordion);
    expect(sectionHeaderSwitchFor(recurrentGateSection, /enabled/i))
      .toBeInTheDocument();
    const recurrentHaltingSection = fullConfigSectionFor(recurrentHaltingAccordion);
    expect(sectionHeaderSwitchFor(recurrentHaltingSection, /enabled/i))
      .toBeInTheDocument();

    await user.click(
      sectionHeaderSwitchFor(recurrentGateSection, /enabled/i),
    );
    await user.click(
      sectionHeaderSwitchFor(recurrentHaltingSection, /enabled/i),
    );

    const enabledRecurrentGateAccordion = within(recurrentSection).getByRole("button", {
      name: /recurrent gate options section, 1 field, 1 override/i,
    });
    const enabledRecurrentHaltingAccordion = within(recurrentSection).getByRole(
      "button",
      {
        name: /recurrent halting options section, 2 fields, 1 override/i,
      },
    );
    const recurrentHaltingStackAccordion = within(recurrentSection).getByRole(
      "button",
      {
        name: /recurrent halting stack options section, 3 fields, 0 overrides/i,
      },
    );
    const recurrentGateModelStackAccordion = within(recurrentSection).getByRole(
      "button",
      {
        name: /recurrent gate stack options section, 1 field, 0 overrides/i,
      },
    );
    const recurrentHaltingDirectGrid = directFieldGridFor(
      enabledRecurrentHaltingAccordion,
    );

    expect(enabledRecurrentGateAccordion).toHaveAttribute("aria-expanded", "true");
    expect(enabledRecurrentHaltingAccordion).toHaveAttribute("aria-expanded", "true");
    expect(recurrentGateModelStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(
      within(accordionPanelFor(recurrentGateModelStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(recurrentHaltingDirectGrid).getByLabelText(
        /^threshold$/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(recurrentHaltingDirectGrid).queryByLabelText(
        /num layers/i,
      ),
    ).not.toBeInTheDocument();
    expect(
      within(recurrentHaltingDirectGrid).queryByLabelText(
        /hidden dim/i,
      ),
    ).not.toBeInTheDocument();
    expect(
      within(recurrentHaltingDirectGrid).queryByLabelText(
        /layer norm position/i,
      ),
    ).not.toBeInTheDocument();
    expect(
      within(accordionPanelFor(recurrentHaltingStackAccordion)).getByLabelText(
        /num layers/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(recurrentHaltingStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
    expect(
      within(accordionPanelFor(recurrentHaltingStackAccordion)).getByLabelText(
        /layer norm position/i,
      ),
    ).toBeInTheDocument();
    expectNoHeaderControlInAccordionBody(
      enabledRecurrentGateAccordion,
      "Enabled",
    );
    expectNoHeaderControlInAccordionBody(
      enabledRecurrentHaltingAccordion,
      "Enabled",
    );
  });

  it("renders experts sampler router options as nested config accordions", async () => {
    setupConfigScenario({ schemaResponse: expertsSamplerSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);

    const samplerAccordion = within(dialog).getByRole("button", {
      name: /sampler model options section, 2 fields, 0 overrides/i,
    });
    await user.click(samplerAccordion);

    const samplerSection = fullConfigSectionFor(samplerAccordion);
    const routerAccordion = within(samplerSection).getByRole("button", {
      name: /router options section, 1 field, 0 overrides/i,
    });
    const routerStackAccordion = within(samplerSection).getByRole("button", {
      name: /router stack options section, 3 fields, 0 overrides/i,
    });
    const routerStackSection = fullConfigSectionFor(routerStackAccordion);
    const samplerDirectGrid = directFieldGridFor(samplerAccordion);
    const routerDirectGrid = directFieldGridFor(routerAccordion);
    const routerStackPanel = accordionPanelFor(routerStackAccordion);

    expect(routerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(routerStackAccordion).toBeEnabled();
    expect(routerStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(
      routerStackSection.querySelector("[data-config-section-stack-hint]"),
    ).not.toBeInTheDocument();
    expect(within(samplerDirectGrid).getByLabelText(/sampler threshold/i))
      .toBeInTheDocument();
    expect(
      within(samplerDirectGrid).getByLabelText(/sampler switch loss weight/i),
    ).toBeInTheDocument();
    expect(within(samplerDirectGrid).queryByLabelText(/noisy topk flag/i))
      .not.toBeInTheDocument();
    expect(within(samplerDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(samplerDirectGrid).queryByLabelText(/router bias flag/i))
      .not.toBeInTheDocument();

    expect(within(routerDirectGrid).getByLabelText(/noisy topk flag/i))
      .toBeInTheDocument();
    expect(within(routerDirectGrid).queryByLabelText(/sampler threshold/i))
      .not.toBeInTheDocument();
    expect(within(routerDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(routerDirectGrid).queryByLabelText(/router bias flag/i))
      .not.toBeInTheDocument();

    expect(within(routerStackPanel).getByLabelText(/hidden dim/i))
      .toBeInTheDocument();
    expect(within(routerStackPanel).getByLabelText(/num layers/i))
      .toBeInTheDocument();
    expectBooleanSegmentedControl(routerStackPanel, /router bias flag/i);
  });

  it("renders router controller accordions beside router stack options", async () => {
    setupConfigScenario({ schemaResponse: expertsSamplerRouterControllerSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const samplerAccordion = within(dialog).getByRole("button", {
      name: /sampler model options section/i,
    });
    await user.click(samplerAccordion);

    const samplerSection = fullConfigSectionFor(samplerAccordion);
    const routerAccordion = within(samplerSection).getByRole("button", {
      name: /router options section/i,
    });
    const routerSection = fullConfigSectionFor(routerAccordion);
    const routerStackAccordion = within(routerSection).getByRole("button", {
      name: /router stack options section/i,
    });
    const routerGateAccordion = within(routerSection).getByRole("button", {
      name: /router gate options section/i,
    });
    const routerStackSection = fullConfigSectionFor(routerStackAccordion);
    const routerGateSection = fullConfigSectionFor(routerGateAccordion);

    expect(routerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(routerGateAccordion).toBeInTheDocument();
    expect(
      within(routerGateSection).getByRole("switch", {
        name: /enabled/i,
      }),
    ).toBeInTheDocument();
    expect(
      within(routerStackSection).queryByRole("button", {
        name: /router gate options section/i,
      }),
    ).not.toBeInTheDocument();
    expect(
      within(routerStackSection).queryByRole("switch", {
        name: /enabled/i,
      }),
    ).not.toBeInTheDocument();
  });

  it("auto-opens the experts sampler router path for router stack search matches", async () => {
    setupConfigScenario({ schemaResponse: expertsSamplerSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "router stack hidden dim");

    const searchPopup = fullConfigSearchPopup(dialog);
    const hiddenDimRow = fullConfigSearchResultRow(
      searchPopup,
      /hidden dim/i,
    );
    expect(
      within(hiddenDimRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeEnabled();
    expect(hiddenDimRow).not.toHaveTextContent(/enable .* before editing/i);

    const samplerAccordion = within(dialog).getByRole("button", {
      name: /sampler model options section/i,
    });
    const samplerSection = fullConfigSectionFor(samplerAccordion);
    const routerAccordion = within(samplerSection).getByRole("button", {
      name: /router options section/i,
    });
    const routerStackAccordion = within(samplerSection).getByRole("button", {
      name: /router stack options section, 1 field, 0 overrides/i,
    });

    expect(samplerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(routerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(routerStackAccordion).toBeEnabled();
    expect(routerStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(
      within(accordionPanelFor(routerStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
  });

  it("renders mixture of experts stack options as nested config accordions", async () => {
    setupConfigScenario({ schemaResponse: expertsMixtureSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);

    const mixtureAccordion = within(dialog).getByRole("button", {
      name: /mixture of experts model options section, 3 fields, 0 overrides/i,
    });
    await user.click(mixtureAccordion);

    const mixtureSection = fullConfigSectionFor(mixtureAccordion);
    const expertStackAccordion = within(mixtureSection).getByRole("button", {
      name: /expert stack options section, 3 fields, 0 overrides/i,
    });
    const mixtureDirectGrid = directFieldGridFor(mixtureAccordion);

    expect(expertStackAccordion).not.toBeDisabled();
    expect(expertStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(within(mixtureDirectGrid).getByLabelText(/expert top k/i))
      .toBeInTheDocument();
    expect(within(mixtureDirectGrid).getByLabelText(/expert num experts/i))
      .toBeInTheDocument();
    expectBooleanSegmentedControl(
      mixtureDirectGrid,
      /expert compute expert mixture flag/i,
    );
    expect(within(mixtureDirectGrid).queryByLabelText(/hidden dim/i))
      .not.toBeInTheDocument();
    expect(within(mixtureDirectGrid).queryByLabelText(/num layers/i))
      .not.toBeInTheDocument();
    expect(within(mixtureDirectGrid).queryByLabelText(/expert bias flag/i))
      .not.toBeInTheDocument();

    const expertStackPanel = accordionPanelFor(expertStackAccordion);
    expect(
      within(expertStackPanel).getByLabelText(/hidden dim/i),
    ).toBeEnabled();
    expect(
      within(expertStackPanel).getByLabelText(/num layers/i),
    ).toBeEnabled();
    expectBooleanSegmentedControl(expertStackPanel, /expert bias flag/i);
    expect(
      within(fullConfigSectionFor(expertStackAccordion)).queryByRole("switch"),
    ).not.toBeInTheDocument();
  });

  it("renders expert attention mode as a nested accordion switch", async () => {
    setupConfigScenario({ schemaResponse: expertsMixtureSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const mixtureAccordion = within(dialog).getByRole("button", {
      name: /mixture of experts model options section, 3 fields, 0 overrides/i,
    });
    await user.click(mixtureAccordion);

    const mixtureSection = fullConfigSectionFor(mixtureAccordion);
    const attentionAccordion = within(mixtureSection).getByRole("button", {
      name: /attention mode section, 2 fields, 0 overrides/i,
    });
    const attentionSection = fullConfigSectionFor(attentionAccordion);
    const attentionModeSwitch = within(attentionSection).getByRole("switch", {
      name: /use mixtureofattentionheads/i,
    });

    expect(attentionAccordion).not.toBeDisabled();
    expect(attentionSection).toHaveTextContent("MixtureOfAttentionHeads");
    expect(attentionModeSwitch).toBeChecked();
    expect(
      within(directFieldGridFor(attentionAccordion)).getByRole("radiogroup", {
        name: /expert k\/v projections/i,
      }),
    ).toBeInTheDocument();

    await user.click(attentionModeSwitch);

    const disabledAttentionAccordion = within(mixtureSection).getByRole("button", {
      name: /attention mode section, 2 fields, 1 override/i,
    });
    const disabledAttentionSection = fullConfigSectionFor(disabledAttentionAccordion);

    expect(disabledAttentionAccordion).toBeDisabled();
    expect(disabledAttentionSection).toHaveTextContent("SelfAttention");
    expect(attentionModeSwitch).not.toBeChecked();
  });

  it("renders expert K/V projections without a mode switch when the schema omits it", async () => {
    setupConfigScenario({
      schemaResponse: expertsMixtureWithoutAttentionModeFlagSchemaResponse(),
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const mixtureAccordion = within(dialog).getByRole("button", {
      name: /mixture of experts model options section, 3 fields, 0 overrides/i,
    });
    await user.click(mixtureAccordion);

    const mixtureSection = fullConfigSectionFor(mixtureAccordion);
    const attentionAccordion = within(mixtureSection).getByRole("button", {
      name: /attention mode section, 1 field, 0 overrides/i,
    });
    const attentionSection = fullConfigSectionFor(attentionAccordion);

    expect(within(attentionSection).queryByRole("switch")).not.toBeInTheDocument();
    expect(
      within(directFieldGridFor(attentionAccordion)).getByRole("radiogroup", {
        name: /expert k\/v projections/i,
      }),
    ).toBeInTheDocument();
    expect(attentionSection).not.toHaveTextContent(/SelfAttention/i);
  });

  it("renders expert controller accordions beside expert stack options", async () => {
    setupConfigScenario({ schemaResponse: expertsMixtureControllerSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const mixtureAccordion = within(dialog).getByRole("button", {
      name: /mixture of experts model options section/i,
    });
    await user.click(mixtureAccordion);

    const mixtureSection = fullConfigSectionFor(mixtureAccordion);
    const expertStackAccordion = within(mixtureSection).getByRole("button", {
      name: /expert stack options section/i,
    });
    const expertGateAccordion = within(mixtureSection).getByRole("button", {
      name: /expert gate options section/i,
    });
    const expertStackSection = fullConfigSectionFor(expertStackAccordion);
    const expertGateSection = fullConfigSectionFor(expertGateAccordion);

    expect(expertStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(
      within(directFieldGridFor(expertStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeEnabled();
    expect(expertGateAccordion).toBeInTheDocument();
    expect(
      within(expertGateSection).getByRole("switch", {
        name: /enabled/i,
      }),
    ).toBeInTheDocument();
    expect(
      within(expertStackSection).queryByRole("button", {
        name: /expert gate options section/i,
      }),
    ).not.toBeInTheDocument();
    expect(
      within(expertStackSection).queryByRole("switch", {
        name: /enabled/i,
      }),
    ).not.toBeInTheDocument();
  });

  it("auto-opens the mixture expert stack path for expert stack search matches", async () => {
    setupConfigScenario({ schemaResponse: expertsMixtureSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "expert stack hidden dim");

    const searchPopup = fullConfigSearchPopup(dialog);
    const hiddenDimRow = fullConfigSearchResultRow(
      searchPopup,
      /hidden dim/i,
    );
    expect(
      within(hiddenDimRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeEnabled();
    expect(hiddenDimRow).not.toHaveTextContent(/enable .* before editing/i);

    const mixtureAccordion = within(dialog).getByRole("button", {
      name: /mixture of experts model options section, 0 fields, 0 overrides/i,
    });
    const mixtureSection = fullConfigSectionFor(mixtureAccordion);
    const expertStackAccordion = within(mixtureSection).getByRole("button", {
      name: /expert stack options section, 1 field, 0 overrides/i,
    });

    expect(mixtureAccordion).toHaveAttribute("aria-expanded", "true");
    expect(expertStackAccordion).not.toBeDisabled();
    expect(expertStackAccordion).toHaveAttribute("aria-expanded", "true");
    expect(
      within(accordionPanelFor(expertStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeEnabled();
  });

  it("keeps required booleans binary and lets optional booleans be unset", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          canonicalStackFixtureFields.find((field) => field.key === "stack_bias_flag")!,
          canonicalStackFixtureFields.find(
            (field) => field.key === "stack_apply_output_postprocessing_flag",
          )!,
          stackFixtureField({
            key: "gate_stack_bias_flag",
            section: "Gate Stack Options",
            default: true,
            nullable: true,
          }),
          stackFixtureField({
            key: "gate_stack_apply_output_postprocessing_flag",
            section: "Gate Stack Options",
            default: null,
            nullable: true,
          }),
        ],
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const layerAccordion = within(dialog).getByRole("button", {
      name: /^layer hidden stack options section,/i,
    });
    if (layerAccordion.getAttribute("aria-expanded") !== "true") {
      await user.click(layerAccordion);
    }
    const layerPanel = accordionPanelFor(layerAccordion);
    expectBooleanSegmentedControl(layerPanel, /apply output postprocessing flag/i);
    expectBooleanSegmentedControl(layerPanel, /bias flag/i);

    const gateSection = fullConfigSectionFor(
      within(dialog).getByRole("button", {
        name: /^gate options section, 1 field, 0 overrides/i,
      }),
    );
    await user.click(sectionHeaderSwitchFor(gateSection, /enabled/i));

    const gateAccordion = within(dialog).getByRole("button", {
      name: /^gate options section, 1 field, 1 override/i,
    });
    const gateModelStackAccordion = within(fullConfigSectionFor(gateAccordion))
      .getByRole("button", {
        name: /^gate stack options section, 2 fields, 0 overrides/i,
      });
    if (gateModelStackAccordion.getAttribute("aria-expanded") !== "true") {
      await user.click(gateModelStackAccordion);
    }
    const gateModelStackPanel = accordionPanelFor(gateModelStackAccordion);
    const gateBias = within(within(gateModelStackPanel).getByRole("radiogroup", {
      name: /bias flag/i,
    }));
    const gatePipeline = within(within(gateModelStackPanel).getByRole("radiogroup", {
      name: /apply output postprocessing flag/i,
    }));
    const pipelineOn = gatePipeline.getByRole("radio", { name: "On" });
    const pipelineOff = gatePipeline.getByRole("radio", { name: "Off" });
    const pipelineNone = gatePipeline.getByRole("radio", { name: "None" });

    expect(gateBias.getByRole("radio", { name: "On" })).toBeChecked();
    expect(pipelineNone).toBeChecked();
    expect(pipelineOff).not.toBeChecked();

    await user.click(pipelineNone);
    await user.tab({ shift: true });
    expect(gatePipeline.getAllByRole("radio")).not.toContain(document.activeElement);
    await user.tab();
    expect(pipelineNone).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(pipelineOn).toHaveFocus();
    expect(pipelineOn).toBeChecked();
    let commandDialog = await openTrainingCommand(user, dialog);
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --stack-gate-flag true --gate-stack-apply-output-postprocessing-flag true",
    );
    await user.click(
      within(commandDialog).getByRole("button", {
        name: /close training command/i,
      }),
    );

    await user.click(pipelineOff);
    expect(pipelineOff).toBeChecked();
    commandDialog = await openTrainingCommand(user, dialog);
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --stack-gate-flag true --gate-stack-apply-output-postprocessing-flag false",
    );
    await user.click(
      within(commandDialog).getByRole("button", { name: /close training command/i }),
    );

    await user.click(pipelineNone);
    const biasNone = gateBias.getByRole("radio", { name: "None" });
    await user.click(biasNone);
    expect(pipelineNone).toBeChecked();
    expect(biasNone).toBeChecked();
    commandDialog = await openTrainingCommand(user, dialog);
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --stack-gate-flag true --gate-stack-bias-flag None",
    );
  });

  it("uses nested flag reasons for search results and auto-opens nested matches", async () => {
    setupConfigScenario({ schemaResponse: nestedControlledSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "recurrent gate stack hidden");
    let searchPopup = fullConfigSearchPopup(dialog);
    let recurrentGateRow = fullConfigSearchResultRow(
      searchPopup,
      /hidden dim/i,
    );

    expect(
      within(recurrentGateRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeDisabled();
    expect(recurrentGateRow).toHaveTextContent(
      /enable recurrent flag before editing recurrent layer options/i,
    );

    const recurrentSection = fullConfigSectionFor(
      within(dialog).getByRole("button", {
        name: /recurrent layer options section, 1 field, 0 overrides/i,
      }),
    );
    await user.click(sectionHeaderSwitchFor(recurrentSection, /enabled/i));
    await user.click(search);

    searchPopup = fullConfigSearchPopup(dialog);
    recurrentGateRow = fullConfigSearchResultRow(
      searchPopup,
      /hidden dim/i,
    );
    expect(
      within(recurrentGateRow).getByRole("textbox", {
        name: /current value/i,
      }),
    ).toBeDisabled();
    expect(recurrentGateRow).toHaveTextContent(
      /enable recurrent gate flag before editing recurrent gate options/i,
    );

    const enabledRecurrentSection = fullConfigSectionFor(
      within(dialog).getByRole("button", {
        name: /recurrent layer options section, 1 field, 1 override/i,
      }),
    );
    const recurrentGateAccordion = within(enabledRecurrentSection).getByRole("button", {
      name: /recurrent gate options section, 1 field, 0 overrides/i,
    });
    const recurrentGateSection = fullConfigSectionFor(recurrentGateAccordion);

    expect(recurrentGateAccordion).toHaveAttribute("aria-expanded", "false");
    expect(recurrentGateAccordion).toBeDisabled();
    expect(sectionHeaderSwitchFor(recurrentGateSection, /enabled/i)).toBeInTheDocument();

    await user.click(
      sectionHeaderSwitchFor(recurrentGateSection, /enabled/i),
    );
    await user.click(
      within(dialog).getByRole("button", {
        name: /recurrent layer options section, 1 field, 1 override/i,
      }),
    );
    await user.click(search);
    recurrentGateRow = fullConfigSearchResultRow(
      fullConfigSearchPopup(dialog),
      /hidden dim/i,
    );
    configHarness.scrollIntoViewMock.mockClear();
    await user.click(
      within(recurrentGateRow).getByRole("button", {
        name: /hidden dim/i,
      }),
    );

    expect(search).toHaveValue("recurrent gate stack hidden dim");
    expect(configHarness.scrollIntoViewMock).toHaveBeenCalledWith({
      block: "start",
      behavior: "smooth",
    });
    expect(
      within(dialog).getByRole("button", {
        name: /recurrent layer options section, 1 field, 1 override/i,
      }),
    ).toHaveAttribute("aria-expanded", "true");
    expect(
      within(enabledRecurrentSection).getByRole("button", {
        name: /recurrent gate options section, 1 field, 1 override/i,
      }),
    ).toHaveAttribute("aria-expanded", "true");
    const recurrentGateModelStackAccordion = within(enabledRecurrentSection).getByRole(
      "button",
      {
        name: /recurrent gate stack options section, 1 field, 0 overrides/i,
      },
    );
    expect(recurrentGateModelStackAccordion).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    expect(
      within(accordionPanelFor(recurrentGateModelStackAccordion)).getByLabelText(
        /hidden dim/i,
      ),
    ).toBeInTheDocument();
  });

  it("shows an accessible full config field search", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    expect(search).toHaveAttribute("aria-expanded", "false");
    expect(search).not.toHaveAttribute("aria-controls");
    expect(search).toHaveAttribute("aria-haspopup", "dialog");
    expect(search).not.toHaveAttribute("aria-activedescendant");

    await user.type(search, "hidden");

    expect(search).toHaveAttribute("aria-expanded", "true");
    expect(search).toHaveAttribute("aria-controls");
    expect(document.getElementById(search.getAttribute("aria-controls") ?? ""))
      .toBeInTheDocument();
    expect(search).toHaveAttribute("aria-activedescendant");
    expect(
      document.getElementById(
        search.getAttribute("aria-activedescendant") ?? "",
      ),
    ).toBeInTheDocument();
    const searchPopup = fullConfigSearchPopup(dialog);
    const hiddenDimRow = fullConfigSearchResultRow(searchPopup, /hidden dim/i);

    expect(hiddenDimRow).not.toHaveTextContent(/default\s*256/i);
    expect(hiddenDimRow).not.toHaveTextContent(/current\s*256/i);
    expect(within(hiddenDimRow).getByRole("button", { name: /hidden dim/i }))
      .toBeInTheDocument();
    expect(
      within(hiddenDimRow).getByRole("textbox", { name: /current value/i }),
    ).toHaveValue("256");

    await user.click(
      within(dialog).getByRole("button", { name: "Clear config search" }),
    );
    expect(search).toHaveAttribute("aria-expanded", "false");
    expect(search).not.toHaveAttribute("aria-controls");
    expect(search).not.toHaveAttribute("aria-activedescendant");
  });

  it("renders a bounded virtual window for full config field search results", async () => {
    setupConfigScenario({ schemaResponse: gateOptionSchemaResponse() });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "gate");

    const searchPopup = fullConfigSearchPopup(dialog);
    const initialResults = within(searchPopup).getAllByRole("group", {
      name: /config search result/i,
    });
    expect(initialResults.length).toBeGreaterThan(0);
    expect(initialResults.length).toBeLessThan(20);
    expect(
      within(searchPopup).queryByRole("button", {
        name: /recurrent gate stack hidden dim/i,
      }),
    ).not.toBeInTheDocument();
    expect(within(searchPopup).queryByText(/more matches/i)).not.toBeInTheDocument();

    makeScrollable(searchPopup);
    fireEvent.scroll(searchPopup);

    await waitFor(() => {
      expect(
        fullConfigSearchResultRow(searchPopup, /recurrent gate stack hidden dim/i),
      ).toBeInTheDocument();
    });
    expect(
      within(searchPopup).queryByRole("status", {
        name: /loading more config matches/i,
      }),
    ).not.toBeInTheDocument();
    expect(within(searchPopup).queryByText(/more matches/i)).not.toBeInTheDocument();
  });

  it("filters full config cards and sidebar sections while typing", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "hidden");

    expect(within(dialog).getAllByLabelText(/hidden dim/i).length)
      .toBeGreaterThanOrEqual(2);
    expect(within(dialog).queryByLabelText(/activation/i)).not.toBeInTheDocument();
    expect(within(dialog).queryByRole("switch", { name: /enabled/i })).not.toBeInTheDocument();
    expect(
      within(dialog).getByRole("button", {
        name: /layer hidden stack options section, 1 field, 0 overrides/i,
      }),
    ).toBeInTheDocument();
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 1 field, 0 overrides/i,
    });
    const sectionGrid = fullConfigSectionGridFor(layerAccordion);
    expectFullConfigSectionGrid(sectionGrid);
    expect(sectionGrid.children).toHaveLength(1);
  });

  it("finds full config fields by flag and key", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "--stack-gate-flag");

    expect(within(dialog).getByRole("switch", { name: /enabled/i })).toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
    expect(within(dialog).queryByText("--stack-gate-flag")).not.toBeInTheDocument();

    await user.clear(search);
    await user.type(search, "stack_gate_flag");

    expect(within(dialog).getByRole("switch", { name: /enabled/i })).toBeInTheDocument();
    expect(
      within(dialog).getByRole("button", {
        name: /gate options section, 1 field, 0 overrides/i,
      }),
    ).toBeInTheDocument();
  });

  it("does not match full config fields by current or default value text", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "256");
    const searchPopup = fullConfigSearchPopup(dialog);

    expect(within(searchPopup).getByText("No matching fields")).toBeInTheDocument();
    expect(
      within(searchPopup).queryByRole("group", { name: /hidden dim/i }),
    ).not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
  });

  it("selects a dropdown field and filters to exactly that field", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "activation");
    const searchPopup = fullConfigSearchPopup(dialog);
    const stackActivationRow = fullConfigSearchResultRow(searchPopup, /activation/i);
    await user.click(
      within(stackActivationRow).getByRole("button", {
        name: /^stack activation$/i,
      }),
    );

    expect(search).toHaveValue("stack activation");
    expect(within(dialog).getByLabelText(/activation/i)).toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
    expect(within(dialog).queryByRole("switch", { name: /enabled/i })).not.toBeInTheDocument();
    expect(
      within(dialog).queryByRole("dialog", { name: /matching config fields/i }),
    ).not.toBeInTheDocument();
    expect(configHarness.scrollIntoViewMock).toHaveBeenCalledWith({
      block: "start",
      behavior: "smooth",
    });
  });

  it("edits a numeric field from full config search results", async () => {
    const { inspectBodies } = setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "hidden");
    const searchPopup = fullConfigSearchPopup(dialog);
    const hiddenDimRow = fullConfigSearchResultRow(searchPopup, /hidden dim/i);
    const hiddenDimSearchInput = within(hiddenDimRow).getByRole("textbox", {
      name: /current value/i,
    });

    expect(hiddenDimRow).not.toHaveTextContent(/default\s*256/i);
    expect(hiddenDimRow).not.toHaveTextContent(/current\s*256/i);

    await user.clear(hiddenDimSearchInput);
    await user.type(hiddenDimSearchInput, "128");

    expect(fullConfigSearchPopup(dialog)).toBeInTheDocument();
    expect(hiddenDimRow).toHaveTextContent(/current\s*128/i);
    expect(hiddenDimRow).not.toHaveTextContent(/default\s*256/i);
    expect(configFieldLabelFor(hiddenDimRow, /hidden dim/i)).toHaveClass(
      "text-violet",
    );
    expect(configFieldOverrideIconFor(hiddenDimRow)).toHaveClass("text-violet");
    expect(within(hiddenDimRow).queryByText("override")).not.toBeInTheDocument();
    expectModifiedFieldControl(hiddenDimSearchInput);
    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);

    await user.click(within(dialog).getByRole("button", { name: /update preview/i }));

    await waitFor(() => {
      expect(inspectBodies.at(-1)).toEqual({
        modelType: "linears",
        model: "linear",
        preset: "baseline",
        experimentTask: "image-classification",
        dataset: "Mnist",
        overrides: { hidden_dim: "128" },
      });
    });

    await user.click(search);
    const reopenedHiddenDimRow = fullConfigSearchResultRow(
      fullConfigSearchPopup(dialog),
      /hidden dim/i,
    );
    const reopenedHiddenDimSearchInput = within(reopenedHiddenDimRow).getByRole(
      "textbox",
      {
        name: /current value/i,
      },
    );

    await user.clear(reopenedHiddenDimSearchInput);
    await user.type(reopenedHiddenDimSearchInput, "256");

    expect(fullConfigSearchPopup(dialog)).toBeInTheDocument();
    await waitFor(() => {
      expect(queryConfigFieldOverrideIcon(reopenedHiddenDimRow))
        .not.toBeInTheDocument();
    });
    expect(configFieldLabelFor(reopenedHiddenDimRow, /hidden dim/i)).toHaveClass(
      "text-ink",
    );
    expect(configFieldLabelFor(reopenedHiddenDimRow, /hidden dim/i))
      .not.toHaveClass("text-violet");
    expect(within(reopenedHiddenDimRow).queryByText("override"))
      .not.toBeInTheDocument();
    expectUnmodifiedFieldControl(reopenedHiddenDimSearchInput);
    expect(reopenedHiddenDimRow).not.toHaveTextContent(/current\s*256/i);
    expect(within(dialog).getAllByLabelText("0 overrides").length).toBeGreaterThan(0);

    await user.click(within(dialog).getByRole("button", { name: /update preview/i }));

    await waitFor(() => {
      expect(inspectBodies.at(-1)).toEqual({
        modelType: "linears",
        model: "linear",
        preset: "baseline",
        experimentTask: "image-classification",
        dataset: "Mnist",
        overrides: {},
      });
    });
  });

  it("edits enum and bool fields from full config search results", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "activation");
    let searchPopup = fullConfigSearchPopup(dialog);
    const stackActivationRow = fullConfigSearchResultRow(searchPopup, /activation/i);
    const stackActivationSelect = within(stackActivationRow).getByRole("button", {
      name: /current value/i,
    });

    await selectSearchableDropdownOption(
      user,
      stackActivationSelect,
      "RELU",
      "RELU",
    );

    expect(stackActivationRow).toHaveTextContent(/current\s*RELU/i);
    expect(
      within(dialog)
        .getAllByRole("button", { name: /activation/i })
        .filter((control) => control.getAttribute("aria-haspopup") === "listbox")
        .every((control) => control.textContent?.includes("RELU")),
    ).toBe(true);

    await user.click(within(dialog).getByRole("button", { name: /clear config search/i }));
    await user.type(search, "gate");
    searchPopup = fullConfigSearchPopup(dialog);
    const gateFlagRow = fullConfigSearchResultRow(searchPopup, /gate flag/i);
    const gateFlagControl = expectBooleanSegmentedControl(
      gateFlagRow,
      /current value/i,
    );

    await user.click(gateFlagControl.on);

    expect(gateFlagRow).toHaveTextContent(/current\s*true/i);
    expect(configFieldLabelFor(gateFlagRow, /gate flag/i)).toHaveClass(
      "text-violet",
    );
    expect(configFieldOverrideIconFor(gateFlagRow)).toHaveClass("text-violet");
    expect(within(gateFlagRow).queryByText("override")).not.toBeInTheDocument();
    expectModifiedFieldControl(gateFlagControl.control);
    expect(within(dialog).getByRole("switch", { name: /enabled/i }))
      .toHaveAttribute("aria-checked", "true");
    expect(within(dialog).getAllByLabelText("2 overrides").length).toBeGreaterThan(0);

    await user.click(gateFlagControl.off);

    await waitFor(() => {
      expect(queryConfigFieldOverrideIcon(gateFlagRow)).not.toBeInTheDocument();
    });
    expect(configFieldLabelFor(gateFlagRow, /gate flag/i)).toHaveClass("text-ink");
    expect(configFieldLabelFor(gateFlagRow, /gate flag/i)).not.toHaveClass(
      "text-violet",
    );
    expect(within(gateFlagRow).queryByText("override")).not.toBeInTheDocument();
    expectUnmodifiedFieldControl(gateFlagControl.control);
    expect(gateFlagRow).not.toHaveTextContent(/current\s*false/i);
    expect(within(dialog).getByRole("switch", { name: /enabled/i }))
      .toHaveAttribute("aria-checked", "false");
    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);
  });

  it("resets a modified select field from full config search results", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "activation");
    const searchPopup = fullConfigSearchPopup(dialog);
    const stackActivationRow = fullConfigSearchResultRow(searchPopup, /activation/i);
    const stackActivationSelect = within(stackActivationRow).getByRole("button", {
      name: /current value/i,
    });
    const selectRoot = stackActivationSelect.parentElement;

    if (!(selectRoot instanceof HTMLElement)) {
      throw new Error("Expected stack activation select root");
    }

    await selectSearchableDropdownOption(
      user,
      stackActivationSelect,
      "RELU",
      "RELU",
    );

    const resetButton = within(stackActivationRow).getByRole("button", {
      name: /reset .* search result override/i,
    });

    expect(stackActivationRow).toHaveTextContent(/current\s*RELU/i);
    expect(configFieldLabelFor(stackActivationRow, /activation/i))
      .toHaveClass("text-violet");
    expect(configFieldOverrideIconFor(stackActivationRow)).toHaveClass("text-violet");
    expect(within(stackActivationRow).queryByText("override"))
      .not.toBeInTheDocument();
    expectModifiedFieldControl(stackActivationSelect);
    expect(stackActivationSelect).toHaveTextContent("RELU");
    expect(selectRoot).toHaveClass("z-20");
    expect(resetButton).toHaveClass("absolute", "right-1", "z-40");

    await user.click(resetButton);

    await waitFor(() => {
      expect(queryConfigFieldOverrideIcon(stackActivationRow))
        .not.toBeInTheDocument();
    });
    expect(configFieldLabelFor(stackActivationRow, /activation/i))
      .toHaveClass("text-ink");
    expect(configFieldLabelFor(stackActivationRow, /activation/i))
      .not.toHaveClass("text-violet");
    expect(within(stackActivationRow).queryByText("override"))
      .not.toBeInTheDocument();
    expectUnmodifiedFieldControl(stackActivationSelect);
    expect(stackActivationRow).not.toHaveTextContent(/current\s*GELU/i);
    expect(stackActivationSelect).toHaveTextContent("GELU");
    expect(
      within(dialog)
        .getAllByLabelText(/activation/i)
        .every((control) => control.textContent?.includes("GELU")),
    ).toBe(true);
    expect(
      within(stackActivationRow).queryByRole("button", {
        name: /reset search result override/i,
      }),
    ).not.toBeInTheDocument();
    expect(within(dialog).getAllByLabelText("0 overrides").length).toBeGreaterThan(0);
  });

  it("clears full config search and restores all sections and fields", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "hidden");
    expect(within(dialog).queryByRole("switch", { name: /enabled/i })).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: /clear config search/i }));

    expect(search).toHaveValue("");
    expect(within(dialog).getByLabelText(/hidden dim/i)).toBeInTheDocument();
    expect(within(dialog).getByLabelText(/activation/i)).toBeInTheDocument();
    expect(within(dialog).getByRole("switch", { name: /enabled/i })).toBeInTheDocument();
  });

  it("shows empty states when full config search has no matches", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "missing option");

    const noResults = within(dialog).getByText('No config fields match "missing option".');
    expect(noResults).toBeInTheDocument();
    expect(noResults).not.toHaveClass("md:col-span-2");
    expect(noResults).not.toHaveClass("2xl:col-span-3");
    const sectionGrid = noResults.parentElement;
    expect(sectionGrid).toBeInstanceOf(HTMLElement);
    expectFullConfigSectionGrid(sectionGrid as HTMLElement);
  });

  it("sidebar section clicks reopen collapsed sections and scroll to them", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const sectionNav = within(dialog).getByRole("navigation", {
      name: /full config sections/i,
    });
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 0 overrides/i,
    });
    const layerNavRow = fullConfigSectionNavRowFor(
      sectionNav,
      /jump to layer hidden stack options/i,
    );

    await user.click(
      within(layerNavRow).getByRole("button", {
        name: /close layer hidden stack options/i,
      }),
    );

    expect(layerAccordion).toHaveAttribute("aria-expanded", "false");
    expect(within(dialog).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
    expect(configHarness.scrollIntoViewMock).not.toHaveBeenCalled();

    await user.click(
      within(layerNavRow).getByRole("button", {
        name: /jump to layer hidden stack options/i,
      }),
    );

    expect(layerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(within(dialog).getByLabelText(/hidden dim/i)).toBeInTheDocument();
    expect(configHarness.scrollIntoViewMock).toHaveBeenCalledWith({
      block: "start",
      behavior: "smooth",
    });
  });

  it("keeps filtered accordion metric pills non-tabbable and number-only", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const search = within(dialog).getByRole("combobox", {
      name: /search config fields/i,
    });

    await user.type(search, "hidden");
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 1 field, 0 overrides/i,
    });
    const layerSection = fullConfigSectionFor(layerAccordion);

    expect(layerAccordion).not.toHaveTextContent(/1 field|0 overrides/i);
    expect(within(layerSection).getByLabelText("1 field")).toHaveTextContent("1");
    expect(within(layerSection).getByLabelText("1 field")).not.toHaveAttribute("tabindex");
    expect(within(layerSection).getByLabelText("0 overrides")).toHaveTextContent("0");
    expect(within(layerSection).getByLabelText("0 overrides")).not.toHaveAttribute("tabindex");
  });

  it("shows popup config metric tooltips on hover and focus", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    const fieldMetric = within(dialog).getByLabelText("4 fields");
    const overrideMetric = within(dialog).getAllByLabelText("0 overrides")[0];

    expect(fieldMetric).toHaveAttribute("tabindex", "0");
    expect(overrideMetric).toHaveAttribute("tabindex", "0");

    await user.click(fieldMetric);
    expect(within(dialog).getByRole("tooltip")).toHaveTextContent("Fields");

    await user.click(within(dialog).getByLabelText(/hidden dim/i));
    expect(within(dialog).queryByRole("tooltip")).not.toBeInTheDocument();

    await user.hover(overrideMetric);
    expect(within(dialog).getByRole("tooltip")).toHaveTextContent("Overrides");

    await user.unhover(overrideMetric);
    expect(within(dialog).queryByRole("tooltip")).not.toBeInTheDocument();
  });

  it("collapsing a popup config section hides its field controls", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 0 overrides/i,
    });

    await user.click(layerAccordion);

    const layerPanel = accordionPanelFor(layerAccordion);

    expect(layerAccordion).toHaveAttribute("aria-expanded", "false");
    expect(layerAccordion).toHaveClass("bg-white/[0.025]");
    expect(layerPanel).toHaveAttribute("hidden");
    expect(layerPanel).not.toHaveClass("grid", "px-3", "py-3");
    expect(layerAccordion.closest("section")).toHaveClass(
      "rounded-panel",
      "border-line-soft",
      "bg-white/[0.012]",
    );
    expect(within(dialog).queryByLabelText(/hidden dim/i)).not.toBeInTheDocument();
    expect(within(dialog).queryByLabelText(/activation/i)).not.toBeInTheDocument();
    expect(within(dialog).getByRole("switch", { name: /enabled/i })).toBeInTheDocument();
  });


  it("editing a popup field updates overrides", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    const hiddenDimInput = await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    const hiddenDimRow = configFieldRowFor(hiddenDimInput);
    const hiddenDimLabel = configFieldLabelFor(hiddenDimRow, /hidden dim/i);
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 1 override/i,
    });
    const layerSection = fullConfigSectionFor(layerAccordion);

    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);
    expect(within(dialog).queryByText("1 override")).not.toBeInTheDocument();
    expect(layerAccordion).toHaveClass("bg-violet/[0.08]", "hover:bg-violet/[0.12]");
    expect(within(layerSection).getByLabelText("1 override")).toHaveClass("text-violet");
    expect(within(layerSection).queryByText("1 preset")).not.toBeInTheDocument();
    expect(layerSection).toHaveClass("border-violet/35", "bg-violet/[0.06]");
    expect(layerSection).not.toHaveClass("border-amber/35", "bg-amber/[0.045]");
    expect(within(hiddenDimRow).queryByText("override")).not.toBeInTheDocument();
    expect(hiddenDimLabel).toHaveClass("text-violet");
    expect(configFieldOverrideIconFor(hiddenDimRow)).toHaveClass("text-violet");
    expectModifiedFieldControl(hiddenDimInput);
    expectNoModifiedFieldInset(hiddenDimRow);
    expect(hiddenDimRow).not.toHaveClass("border-amber/55", "bg-amber/[0.055]");
    expect(within(hiddenDimRow).queryByText("preset")).not.toBeInTheDocument();
    expect(within(dialog).queryByText(/\d+ preset/i)).not.toBeInTheDocument();
    expect(within(dialog).getAllByText("Hidden dim").length).toBeGreaterThan(0);
  });

  it("clears only the reverted popup field override when it returns to default", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    let hiddenDimInput = await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    const stackLayersInput = await typeConfigFieldValue(
      user,
      dialog,
      /num layers/i,
      "7",
    );

    expect(within(dialog).getAllByLabelText("2 overrides").length).toBeGreaterThan(0);

    hiddenDimInput = await typeConfigFieldValue(user, dialog, /hidden dim/i, "256");
    const hiddenDimRow = configFieldRowFor(hiddenDimInput);
    const stackLayersRow = configFieldRowFor(stackLayersInput);

    await waitFor(() => {
      expect(queryConfigFieldOverrideIcon(hiddenDimRow)).not.toBeInTheDocument();
    });
    expect(hiddenDimInput).toHaveValue("256");
    expect(configFieldLabelFor(hiddenDimRow, /hidden dim/i)).toHaveClass(
      "text-ink",
    );
    expect(configFieldLabelFor(hiddenDimRow, /hidden dim/i))
      .not.toHaveClass("text-violet");
    expect(within(hiddenDimRow).queryByText("override")).not.toBeInTheDocument();
    expectNoModifiedFieldInset(hiddenDimRow);
    expectUnmodifiedFieldControl(hiddenDimInput);
    expect(stackLayersInput).toHaveValue("7");
    expect(configFieldLabelFor(stackLayersRow, /num layers/i)).toHaveClass(
      "text-violet",
    );
    expect(configFieldOverrideIconFor(stackLayersRow)).toHaveClass("text-violet");
    expect(within(stackLayersRow).queryByText("override"))
      .not.toBeInTheDocument();
    expectModifiedFieldControl(stackLayersInput);
    expectNoModifiedFieldInset(stackLayersRow);
    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);
    expect(
      within(dialog).getByRole("button", {
        name: /layer hidden stack options section, 3 fields, 1 override/i,
      }),
    ).toBeInTheDocument();
  });

  it("clears section-header boolean override styling when toggled back to default", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const gateSwitch = within(dialog).getByRole("switch", { name: /^enabled$/i });

    await user.click(gateSwitch);

    const enabledGateAccordion = within(dialog).getByRole("button", {
      name: /gate options section, 1 field, 1 override/i,
    });
    const gateSection = fullConfigSectionFor(enabledGateAccordion);

    expect(gateSwitch).toHaveAttribute("aria-checked", "true");
    expect(within(gateSection).getByText("override")).toHaveClass("text-violet");
    expect(within(gateSection).getByLabelText("1 override")).toHaveClass("text-violet");

    await user.click(gateSwitch);

    await waitFor(() => {
      expect(
        within(dialog).getByRole("button", {
          name: /gate options section, 1 field, 0 overrides/i,
        }),
      ).toBeDisabled();
    });
    expect(gateSwitch).toHaveAttribute("aria-checked", "false");
    expect(within(gateSection).queryByText("override")).not.toBeInTheDocument();
    expect(within(gateSection).getByLabelText("0 overrides")).not.toHaveClass("text-violet");
    expect(within(dialog).queryAllByLabelText("1 override")).toHaveLength(0);
  });

  it("highlights a section gradient when it has an override and a preset-owned field", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: schemaResponse.fields.map((field) =>
          field.key === "stack_activation"
            ? {
                ...field,
                locked: true,
                lockedValue: "GELU",
                lockedReason:
                  "Locked by the ACTIVATION preset because this preset locks `stack_activation`.",
              }
            : field,
        ),
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");

    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 1 override, 1 preset/i,
    });
    const layerSection = fullConfigSectionFor(layerAccordion);

    expect(layerAccordion).toHaveClass(
      "bg-config-preset-header",
      "hover:bg-config-preset-header-hover",
    );
    expect(within(layerSection).getByLabelText("1 override")).toHaveClass("text-violet");
    expect(within(layerSection).getByText("1 preset")).toHaveClass("text-amber");
    expect(layerSection).toHaveClass(
      "border-amber/35",
      "bg-config-preset",
      "ring-violet/25",
    );
    expect(layerSection).not.toHaveClass("bg-amber/[0.045]", "bg-violet/[0.06]");
  });

  it("renders stack layer count as an editable text input with inline reset", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const layerAccordion = within(dialog).getByRole("button", {
      name: /layer hidden stack options section, 3 fields, 0 overrides/i,
    });
    const stackLayersInput = within(dialog).getByLabelText(/num layers/i);
    const stackLayersRow = configFieldRowFor(stackLayersInput);

    expect(layerAccordion).toHaveAttribute("aria-expanded", "true");
    expect(stackLayersInput).toHaveAttribute("type", "text");
    expect(stackLayersInput).toHaveAttribute("inputmode", "numeric");
    expect(stackLayersInput).toHaveValue("5");
    expect(
      within(stackLayersRow).queryByRole("button", {
        name: /reset field override/i,
      }),
    ).not.toBeInTheDocument();

    await user.clear(stackLayersInput);
    await user.type(stackLayersInput, "7");

    const resetButton = within(stackLayersRow).getByRole("button", {
      name: /reset field override/i,
    });

    expect(stackLayersInput).toHaveValue("7");
    expect(stackLayersInput).toHaveClass("pr-11");
    expect(resetButton).toBeEnabled();
    expect(resetButton).toHaveClass("absolute", "right-1", "top-1/2");
    resetButton.focus();
    expect(resetButton).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(stackLayersInput).toHaveValue("5");
    expect(
      within(stackLayersRow).queryByRole("button", {
        name: /reset field override/i,
      }),
    ).not.toBeInTheDocument();
    expect(within(dialog).getAllByLabelText("0 overrides").length).toBeGreaterThan(0);
  });

  it("inline field reset restores only one modified popup field", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const hiddenDimInput = await typeConfigFieldValue(
      user,
      dialog,
      /hidden dim/i,
      "128",
    );
    const stackLayersInput = await typeConfigFieldValue(
      user,
      dialog,
      /num layers/i,
      "7",
    );
    const hiddenDimRow = configFieldRowFor(hiddenDimInput);
    const stackLayersRow = configFieldRowFor(stackLayersInput);
    const hiddenResetButton = within(hiddenDimRow).getByRole("button", {
      name: /reset field override/i,
    });

    expect(within(dialog).getAllByLabelText("2 overrides").length).toBeGreaterThan(0);
    expect(
      within(stackLayersRow).getByRole("button", {
        name: /reset field override/i,
      }),
    ).toBeEnabled();

    await user.click(hiddenResetButton);

    expect(hiddenDimInput).toHaveValue("256");
    expect(stackLayersInput).toHaveValue("7");
    expect(
      within(hiddenDimRow).queryByRole("button", { name: /reset field override/i }),
    ).not.toBeInTheDocument();
    expect(
      within(stackLayersRow).getByRole("button", {
        name: /reset field override/i,
      }),
    ).toBeEnabled();
    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);
  });

  it("popup Update Preview posts selected model, preset, and overrides", async () => {
    const { inspectBodies } = setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    await user.click(within(dialog).getByRole("button", { name: /update preview/i }));

    await waitFor(() => {
      expect(inspectBodies.at(-1)).toEqual({
        modelType: "linears",
        model: "linear",
        preset: "baseline",
        experimentTask: "image-classification",
        dataset: "Mnist",
        overrides: { hidden_dim: "128" },
      });
    });
    expect(screen.getByRole("dialog", { name: /full configuration/i })).toBeInTheDocument();
  });

  it("opens a training command popup without closing full config", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const commandDialog = await openTrainingCommand(user, dialog);

    expect(commandDialog).toBeInTheDocument();
    expect(screen.getByRole("dialog", { name: /full configuration/i })).toBeInTheDocument();
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline",
    );
  });

  it("uses the current selected preset and omits --config when there are no overrides", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await waitForTargetValue("preset", "baseline");
    await selectTargetOption(user, "preset", "recurrent-gating-halting");
    const dialog = await openFullConfig(user);
    const commandDialog = await openTrainingCommand(user, dialog);

    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset recurrent-gating-halting",
    );
    expect((commandField(commandDialog) as HTMLTextAreaElement).value).not.toContain("--config");
  });

  it("includes live overrides in display order before Update Preview", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    await selectSearchableDropdownOption(
      user,
      within(dialog).getByLabelText(/activation/i),
      "RELU",
      "RELU",
    );
    await user.click(within(dialog).getByRole("switch", { name: /enabled/i }));

    const commandDialog = await openTrainingCommand(user, dialog);

    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --hidden-dim 128 --stack-activation RELU --stack-gate-flag true",
    );
  });

  it("keeps invalid numeric text as a draft override for preview and command generation", async () => {
    const { inspectBodies } = setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const hiddenDimInput = within(dialog).getByLabelText(/hidden dim/i);

    await user.clear(hiddenDimInput);
    await user.type(hiddenDimInput, "abc");

    expect(hiddenDimInput).toHaveValue("abc");
    expect(within(dialog).getAllByLabelText("1 override").length).toBeGreaterThan(0);

    await user.click(within(dialog).getByRole("button", { name: /update preview/i }));

    await waitFor(() => {
      expect(inspectBodies.at(-1)).toEqual({
        modelType: "linears",
        model: "linear",
        preset: "baseline",
        experimentTask: "image-classification",
        dataset: "Mnist",
        overrides: { hidden_dim: "abc" },
      });
    });

    const commandDialog = await openTrainingCommand(user, dialog);

    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --hidden-dim abc",
    );
  });

  it("updates the training command after resetting overrides", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    let commandDialog = await openTrainingCommand(user, dialog);
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --hidden-dim 128",
    );

    await user.click(within(commandDialog).getByRole("button", { name: /close training command/i }));
    await user.click(within(dialog).getByRole("button", { name: /reset overrides/i }));
    commandDialog = await openTrainingCommand(user, dialog);

    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline",
    );
  });

  it("shell-quotes override values and omits default-equivalent nullable empty overrides", async () => {
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          configFixtureField({
            key: "dropout_schedule",
            configKey: "DROPOUT_SCHEDULE",
            flag: "--dropout-schedule",
            label: "dropout schedule",
            section: "Layer Stack Options",
            type: "enum",
            default: null,
            nullable: true,
            choices: ["cosine decay"],
          }),
        ],
      },
    });
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const scheduleInput = within(dialog).getByLabelText(/dropout schedule/i);
    await selectSearchableDropdownOption(
      user,
      scheduleInput,
      "cosine decay",
      "cosine decay",
    );
    let commandDialog = await openTrainingCommand(user, dialog);
    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline --config --dropout-schedule 'cosine decay'",
    );

    await user.click(within(commandDialog).getByRole("button", { name: /close training command/i }));
    await selectSearchableDropdownOption(user, scheduleInput, "None", "None");
    commandDialog = await openTrainingCommand(user, dialog);

    expect(commandField(commandDialog)).toHaveValue(
      "mise run experiment -- --model-type linears --model linear --preset baseline",
    );
  });

  it("copies native sequence expansion options without an empty JSON field with flat controls", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
    const section = "Sequence Expansion";
    setupConfigScenario({
      schemaResponse: {
        ...schemaResponse,
        fields: [
          ...schemaResponse.fields,
          configFixtureField({
            key: "sequence_expansion_model_option",
            section,
            type: "enum",
            default: null,
            choices: ["LINEAR"],
          }),
          configFixtureField({
            key: "sequence_expansion_model_bias_flag",
            section,
            type: "bool",
            default: true,
            choices: [true, false],
          }),
          configFixtureField({
            key: "sequence_expansion_model_config",
            section,
            type: "json",
            hasFlatControls: true,
            default: null,
          }),
        ],
      },
    });
    renderWorkbench();

    const dialog = await openFullConfig(user);
    await user.type(
      within(dialog).getByRole("combobox", { name: /search config fields/i }),
      "sequence expansion model",
    );
    const results = fullConfigSearchPopup(dialog);
    expect(within(results).queryByRole("button", { name: /model config/i }))
      .not.toBeInTheDocument();

    const selector = fullConfigSearchResultRow(results, /model option/i);
    await selectSearchableDropdownOption(
      user,
      within(selector).getByRole("button", { name: /current value/i }),
      "LINEAR",
      "LINEAR",
    );
    const bias = fullConfigSearchResultRow(results, /model bias flag/i);
    await user.click(within(bias).getByRole("radio", { name: "Off" }));

    const commandDialog = await openTrainingCommand(user, dialog);
    const command = "mise run experiment -- --model-type linears --model linear --preset baseline --config --sequence-expansion-model-option LINEAR --sequence-expansion-model-bias-flag false";
    expect(commandField(commandDialog)).toHaveValue(command);
    await user.click(within(commandDialog).getByRole("button", { name: /copy command/i }));
    expect(writeText).toHaveBeenCalledWith(command);
  });

  it("copies the exact training command to the clipboard", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
    setupConfigScenario();
    renderWorkbench();

    const dialog = await openFullConfig(user);
    await typeConfigFieldValue(user, dialog, /hidden dim/i, "128");
    const commandDialog = await openTrainingCommand(user, dialog);
    const expectedCommand = "mise run experiment -- --model-type linears --model linear --preset baseline --config --hidden-dim 128";

    await user.click(within(commandDialog).getByRole("button", { name: /copy command/i }));

    expect(writeText).toHaveBeenCalledWith(expectedCommand);
    expect(within(commandDialog).getByRole("status")).toHaveTextContent("Command copied");
  });

  it("closing the training command popup leaves the full config dialog open", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    const dialog = await openFullConfig(user);
    const commandDialog = await openTrainingCommand(user, dialog);

    await user.click(within(commandDialog).getByRole("button", { name: /close training command/i }));

    expect(screen.queryByRole("dialog", { name: /training command/i })).not.toBeInTheDocument();
    expect(screen.getByRole("dialog", { name: /full configuration/i })).toBeInTheDocument();
  });

  it("popup Reset Overrides clears override state", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });
    const hiddenInput = within(dialog).getByLabelText(/hidden dim/i);

    await user.clear(hiddenInput);
    await user.type(hiddenInput, "128");
    expect(hiddenInput).toHaveValue("128");

    await user.click(within(dialog).getByRole("button", { name: /reset overrides/i }));

    expect(hiddenInput).toHaveValue("256");
    expect(within(dialog).getAllByLabelText("0 overrides").length).toBeGreaterThan(0);
    expect(screen.queryByText("No overrides set")).not.toBeInTheDocument();
  });

  it("close button removes the full config dialog", async () => {
    setupConfigScenario();
    renderWorkbench();
    const user = userEvent.setup();

    await user.click(await waitForOpenFullConfigButton());
    const dialog = await screen.findByRole("dialog", { name: /full configuration/i });

    await user.click(within(dialog).getByRole("button", { name: /close full config/i }));

    expect(screen.queryByRole("dialog", { name: /full configuration/i })).not.toBeInTheDocument();
  });

});
