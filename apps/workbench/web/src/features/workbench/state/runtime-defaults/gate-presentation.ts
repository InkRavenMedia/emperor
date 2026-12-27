import type { ConfigField } from "@/lib/api/models";
import {
  configKeyToken,
  fieldValue,
  hasOverride,
  isEnabledConfigValue,
  type OverrideValues,
} from "@/lib/config";

const selectorSuffix = "gate_composition_option";

function prefix(selector: ConfigField) {
  return configKeyToken(selector.key).slice(0, -selectorSuffix.length);
}

export function withGatePresentation(fields: ConfigField[], overrides: OverrideValues) {
  const byKey = new Map(fields.map((field) => [configKeyToken(field.key), field]));
  const states = new Map<string, NonNullable<ConfigField["gateState"]>>();
  const controllerDefaults = new Map<string, boolean>();
  const supplied = (field: ConfigField) => field.locked || hasOverride(overrides, field.key);
  const state = (field: ConfigField) => {
    const current = states.get(field.key) ?? {};
    states.set(field.key, current);
    return current;
  };

  function conflict(target: ConfigField, setting: ConfigField) {
    const conflicts = (state(target).conflicts ??= []);
    if (!conflicts.some((entry) => entry.key === setting.key)) {
      conflicts.push({
        key: setting.key,
        value: fieldValue(setting, overrides),
        locked: setting.locked === true,
      });
    }
  }

  for (const selector of fields) {
    if (!selector.gateCompositions?.length) continue;
    const parent = selector.gateParent ? byKey.get(configKeyToken(selector.gateParent)) : undefined;
    const parentName = parent && fieldValue(parent, overrides);
    const localName = fieldValue(selector, overrides);
    const flag = byKey.get(prefix(selector) + "stack_gate_flag");
    if (!localName && flag && supplied(flag) && !isEnabledConfigValue(fieldValue(flag, overrides))) continue;
    const name = localName || parentName;
    const choice = selector.gateCompositions.find((entry) => entry.name === name);
    if (!choice) continue;
    if (parent && parentName && supplied(selector) && parentName !== localName) {
      conflict(selector, parent);
      conflict(parent, selector);
    }
    if (choice.valueActivation && selector.gateActivationSource) {
      const inherited = byKey.get(configKeyToken(selector.gateActivationSource));
      if (inherited && supplied(inherited)) {
        conflict(selector, inherited);
        conflict(inherited, inherited);
      }
      if (inherited && prefix(selector) === "") {
        state(inherited).fixed = `${choice.valueActivation} · fixed by ${choice.name}`;
      }
    }
    const terminal = byKey.get(prefix(selector) + "gate_stack_apply_output_postprocessing_flag");
    if (terminal && choice.parallel && !supplied(terminal)) {
      const inherited = parent && byKey.get(prefix(parent) + "gate_stack_apply_output_postprocessing_flag");
      controllerDefaults.set(terminal.key, Boolean(
        inherited && supplied(inherited) && isEnabledConfigValue(fieldValue(inherited, overrides)),
      ));
    }
    const fixed = [
      ["stack_activation", "value activation", choice.valueActivation],
      ["gate_activation", "gate activation", choice.gateActivation],
      ["gate_option", "operation", choice.operation],
    ] as const;
    const details: string[] = [];
    for (const [suffix, label, value] of fixed) {
      if (!value) continue;
      details.push(`${label} ${value}`);
      for (const source of parent ? [selector, parent] : [selector]) {
        const setting = byKey.get(prefix(source) + suffix);
        if (!setting) continue;
        if (source === selector) state(setting).fixed = `${value} · fixed by ${choice.name}`;
        if (!supplied(setting)) continue;
        conflict(setting, setting);
        conflict(selector, setting);
        if (parentName && parent) conflict(parent, setting);
      }
    }
    const configurable = fixed.filter(([, , value]) => !value)
      .filter(([suffix]) => byKey.has(prefix(selector) + suffix))
      .map(([, label]) => label);
    const summary = [
      `${choice.name} uses ${choice.parallel ? "parallel projections" : "a sequential gate"}.`,
      details.length ? `Fixed settings include ${details.join(", ")}.` : "",
      configurable.length ? `You can set the ${configurable.join(", ")}.` : "",
      terminal && choice.parallel
        ? "An independent controller stack can apply its own output activation before the gate activation." : "",
    ];
    state(selector).summary = summary.filter(Boolean).join(" ");
  }
  return fields.map((field) => {
    const gateState = states.get(field.key);
    const displayed = controllerDefaults.has(field.key)
      ? { ...field, default: controllerDefaults.get(field.key)! }
      : field;
    return gateState ? { ...displayed, gateState } : displayed;
  });
}
