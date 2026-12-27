import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { ConfigField } from "@/lib/api/models";
import { configSnapshotOverrideEntries } from "@/lib/config-snapshots";
import { configFieldSelectOptions, type OverrideValues } from "@/lib/config";
import { withGatePresentation } from "@/features/workbench/state/runtime-defaults/gate-presentation";
import { runtimeDefaultsEditor } from "@/features/workbench/state/runtime-defaults/runtime-defaults";
import { ConfigFieldValueEditor } from "./config-field-control";

const selector: ConfigField = {
  key: "FF_GATE_COMPOSITION_OPTION",
  configKey: "FF_GATE_COMPOSITION_OPTION",
  flag: "--ff-gate-composition-option",
  label: "FF composition",
  section: "Gate",
  sectionPath: ["Gate"],
  sectionIdPath: ["gate"],
  sectionControlFieldKey: null,
  type: "class",
  hasFlatControls: false,
  default: null,
  nullable: true,
  choices: ["GateConfig", "SwiGLUGateConfig"],
  applicableWhen: [],
  preserveExplicit: true,
  gateCompositions: [{
    name: "SwiGLUGateConfig", parallel: true, valueActivation: "DISABLED",
    gateActivation: "SILU", operation: "MULTIPLIER",
  }],
};
const activation: ConfigField = {
  ...selector,
  key: "FF_GATE_ACTIVATION",
  configKey: "FF_GATE_ACTIVATION",
  flag: "--ff-gate-activation",
  label: "Gate activation",
  type: "enum",
  default: "SIGMOID",
  choices: ["SIGMOID", "SILU", "DISABLED"],
  gateCompositions: undefined,
};
const fields = [selector, activation];

describe("gate composition controls", () => {
  it.each(["", "DISABLED", "SIGMOID", "SILU"])("retains explicit activation %j after selecting a fixed gate", (value) => {
    const changed = runtimeDefaultsEditor.edit(fields, {}, activation.key, value);
    const draft = runtimeDefaultsEditor.edit(fields, changed, selector.key, "SwiGLUGateConfig");
    expect(draft[activation.key]).toBe(value);
    expect(configSnapshotOverrideEntries(fields, draft).entries.map((entry) => entry.value)).toEqual([
      "SwiGLUGateConfig", value,
    ]);
    const [gate, fixed] = withGatePresentation(fields, draft);
    expect(gate.gateState?.summary).toContain("value activation DISABLED");
    expect(gate.gateState?.summary).toContain("gate activation SILU");
    expect(gate.gateState?.summary).toContain("operation MULTIPLIER");
    expect(fixed.gateState?.fixed).toContain("SILU");
    expect(gate.gateState?.conflicts?.[0]).toMatchObject({key: activation.key, value});
    const cleared = runtimeDefaultsEditor.clear(fields, draft, activation.key);
    expect(withGatePresentation(fields, cleared)[0].gateState?.conflicts).toBeUndefined();
  });

  it("distinguishes inheritance, explicit None and an explicit default", () => {
    const options = configFieldSelectOptions(activation, {});
    expect(options.map((choice) => choice.value)).toEqual(["use-default", "", "SIGMOID", "SILU", "DISABLED"]);
    expect(options[0].label).toContain("Inherited");
  });

  it("reports inherited conflicts from a broadcast activation", () => {
    const child = { ...selector, key: "ENCODER_FF_GATE_COMPOSITION_OPTION", gateParent: selector.key };
    const [,, result] = withGatePresentation([...fields, child], {
      [activation.key]: "", [child.key]: "SwiGLUGateConfig",
    });
    expect(result.gateState?.conflicts).toEqual([{key: activation.key, value: "", locked: false}]);
  });

  it("rejects a scoped explicit None overriding a broadcast composition", () => {
    const child = { ...selector, key: "ENCODER_FF_GATE_COMPOSITION_OPTION", gateParent: selector.key };
    const [parent] = withGatePresentation([...fields, child], {
      [selector.key]: "SwiGLUGateConfig", [child.key]: "",
    });
    expect(parent.gateState?.conflicts).toEqual([{key: child.key, value: "", locked: false}]);
  });

  it("shows a feed-forward activation fixed by the main adaptive expert gate", () => {
    const main = { ...selector, key: "GATE_COMPOSITION_OPTION", gateActivationSource: "FF_STACK_ACTIVATION" };
    const ff = { ...activation, key: "FF_STACK_ACTIVATION", default: "GELU" };
    const [gate, value] = withGatePresentation([main, ff], {
      [main.key]: "SwiGLUGateConfig", [ff.key]: "GELU",
    });
    expect(gate.gateState?.conflicts).toEqual([{key: ff.key, value: "GELU", locked: false}]);
    expect(value.gateState?.fixed).toContain("DISABLED");
  });

  it("allows controller output postprocessing independently of the gate activation", () => {
    const terminal: ConfigField = {
      ...activation,
      key: "FF_GATE_STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG",
      configKey: "FF_GATE_STACK_APPLY_OUTPUT_POSTPROCESSING_FLAG",
      type: "bool", choices: [true, false], default: true,
    };
    const controllerFields = [...fields, terminal];
    const draft = { [selector.key]: "SwiGLUGateConfig" };
    const inherited = withGatePresentation(controllerFields, draft);
    expect(inherited[2].default).toBe(false);
    const edited = runtimeDefaultsEditor.edit(controllerFields, draft, terminal.key, "true");
    const result = withGatePresentation(controllerFields, edited);
    expect(edited[terminal.key]).toBe("true");
    expect(result[0].gateState?.conflicts).toBeUndefined();
    expect(result[1].gateState?.fixed).toContain("SILU");
    expect(result[2].gateState?.fixed).toBeUndefined();
    expect(result[0].gateState?.summary).toContain("independent controller");
  });

  it("renders a fixed read-only value and a deliberate clear action", async () => {
    const user = userEvent.setup();
    const onReset = vi.fn();
    const draft: OverrideValues = {
      [selector.key]: "SwiGLUGateConfig",
      [activation.key]: "",
    };
    const fixed = withGatePresentation(fields, draft)[1];
    render(
      <ConfigFieldValueEditor
        presentation={{
          schema: fixed, key: fixed.key, value: "", isModified: true, label: fixed.label,
          isPresetOwned: false, isEnabledValue: false, selectOptions: [],
        }}
        controlId="gate-activation"
        onChange={vi.fn()}
        onReset={onReset}
      />,
    );
    expect(screen.getByText(/SILU · fixed by SwiGLUGateConfig/)).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("FF_GATE_ACTIVATION = None");
    await user.click(screen.getByRole("button", {name: "Clear FF_GATE_ACTIVATION"}));
    expect(onReset).toHaveBeenCalledWith(activation.key);
  });
});
