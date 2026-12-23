import { type ConfigField } from "@/lib/api/models";
import { type ConfigValue } from "@/lib/api/schemas";
import {
  ADAPTIVE_OPTION_PAIRS,
  concreteConfigOptionChoice,
  configFieldByKey,
  configKeyToken,
  fieldValue,
  hasOverride,
  isEnabledConfigValue,
  isPresentConfigOptionValue,
  isRedundantConfigOverride,
  normalizeConfigFieldValue,
  overrideValue,
  type OverrideValues,
} from "@/lib/config";

export type RuntimeDefaultsMetricState =
  | "default"
  | "override"
  | "preset"
  | "override-and-preset";

export type RuntimeDefaultsMetrics = {
  fieldCount: number;
  overrideCount: number;
  presetCount: number;
  state: RuntimeDefaultsMetricState;
};

function createApplicabilityEvaluator(
  fields: ConfigField[],
  overrides: OverrideValues,
  searchValues: Record<string, ConfigValue[]> = {},
) {
  const candidates = new Map(
    Object.entries(searchValues)
      .filter(([, values]) => values.length > 0)
      .map(([key, values]) => [configKeyToken(key), values]),
  );
  const fieldsByKey = new Map<string, ConfigField>();
  for (const field of fields) {
    fieldsByKey.set(configKeyToken(field.key), field);
    fieldsByKey.set(configKeyToken(field.configKey), field);
  }
  const results = new Map<string, boolean>();
  const visiting = new Set<string>();

  function isApplicable(field: ConfigField): boolean {
    if (field.inactiveForTask) return false;
    const token = configKeyToken(field.key);
    const existing = results.get(token);
    if (existing !== undefined) {
      return existing;
    }
    visiting.add(token);
    const applicable = field.applicableWhen.every((condition) => {
      const controller = fieldsByKey.get(configKeyToken(condition.key));
      if (!controller || visiting.has(configKeyToken(controller.key))) {
        return false;
      }
      if (!isApplicable(controller)) {
        return controller.nullable && condition.values.includes(null);
      }
      const values = controller.locked
        ? [controller.lockedValue ?? null]
        : candidates.get(configKeyToken(controller.key)) ??
          [overrideValue(overrides, controller.key) ?? controller.default];
      const allowed = condition.values.map((value) =>
        normalizeConfigFieldValue(controller, value),
      );
      return values.every((value) =>
        allowed.includes(normalizeConfigFieldValue(controller, value)),
      );
    });
    visiting.delete(token);
    results.set(token, applicable);
    return applicable;
  }

  return isApplicable;
}

export function applicableConfigFields(
  fields: ConfigField[],
  overrides: OverrideValues,
) {
  const isApplicable = createApplicabilityEvaluator(fields, overrides);
  return fields.filter(isApplicable);
}

export function inapplicableConfigTokens(
  fields: ConfigField[],
  overrides: OverrideValues,
  searchValues?: Record<string, ConfigValue[]>,
) {
  const isApplicable = createApplicabilityEvaluator(fields, overrides, searchValues);
  return new Set(
    fields.filter((field) => !isApplicable(field)).map((field) => configKeyToken(field.key)),
  );
}

function canonicalizeOverrideKeys(
  fields: ConfigField[],
  overrides: OverrideValues,
): OverrideValues {
  const fieldsByKey = new Map<string, ConfigField>();
  for (const field of fields) {
    fieldsByKey.set(configKeyToken(field.key), field);
    fieldsByKey.set(configKeyToken(field.configKey), field);
  }
  return Object.fromEntries(
    Object.entries(overrides).map(([key, value]) => [
      fieldsByKey.get(configKeyToken(key))?.key ?? key,
      value,
    ]),
  );
}

function deleteOverrideByKey(overrides: OverrideValues, key: string) {
  const token = configKeyToken(key);
  for (const overrideKey of Object.keys(overrides)) {
    if (configKeyToken(overrideKey) === token) {
      delete overrides[overrideKey];
    }
  }
}

function normalizeAdaptiveOptionOverrides(
  fields: ConfigField[],
  overrides: OverrideValues,
): OverrideValues {
  const next = { ...overrides };

  for (const { flagKey, optionKey } of ADAPTIVE_OPTION_PAIRS) {
    const flagField = configFieldByKey(fields, flagKey);
    const optionField = configFieldByKey(fields, optionKey);
    if (!flagField || !optionField) {
      continue;
    }

    const flagValue = fieldValue(flagField, next);
    if (isEnabledConfigValue(flagValue)) {
      if (!isPresentConfigOptionValue(overrideValue(next, optionField.key))) {
        const optionChoice = concreteConfigOptionChoice(optionField);
        if (optionChoice !== undefined) {
          deleteOverrideByKey(next, optionField.key);
          next[optionField.key] = optionChoice;
        }
      }
      continue;
    }

    deleteOverrideByKey(next, optionField.key);
  }

  return next;
}

function overridesEqual(left: OverrideValues, right: OverrideValues) {
  const leftEntries = Object.entries(left);
  const rightEntries = Object.entries(right);
  return (
    leftEntries.length === rightEntries.length &&
    leftEntries.every(([key, value]) => right[key] === value)
  );
}

function withoutOverride(overrides: OverrideValues, key: string) {
  const token = configKeyToken(key);
  return Object.fromEntries(
    Object.entries(overrides).filter(
      ([overrideKey]) => configKeyToken(overrideKey) !== token,
    ),
  );
}

function normalizedOverrides(
  fields: ConfigField[],
  overrides: OverrideValues,
) {
  const normalized = normalizeAdaptiveOptionOverrides(
    fields,
    canonicalizeOverrideKeys(fields, overrides),
  );
  const key = "CLUSTER_STOPPING_OPTION";
  const selected = normalized[key];
  if (selected && !configFieldByKey(fields, key)?.choices.includes(selected)) {
    delete normalized[key];
  }
  const inactiveKeys = inapplicableConfigTokens(fields, normalized);
  for (const key of Object.keys(normalized)) {
    if (inactiveKeys.has(configKeyToken(key))) {
      delete normalized[key];
    }
  }
  return normalized;
}

function preserveIdentity(current: OverrideValues, next: OverrideValues) {
  return overridesEqual(current, next) ? current : next;
}

/**
 * Canonical Runtime Defaults editing for lifecycle owners. Drafts retain
 * preset-owned values so they can become active again under another preset;
 * effectivePresetOverrides is the read-side active projection.
 */
export const runtimeDefaultsEditor = {
  normalize(fields: ConfigField[], current: OverrideValues) {
    return preserveIdentity(current, normalizedOverrides(fields, current));
  },

  replace(fields: ConfigField[], overrides: OverrideValues | undefined) {
    return normalizedOverrides(fields, overrides ?? {});
  },

  edit(
    fields: ConfigField[],
    current: OverrideValues,
    key: string,
    value: string,
  ) {
    const field = configFieldByKey(fields, key);
    const token = configKeyToken(key);
    const existingKey = Object.keys(current).find(
      (overrideKey) => configKeyToken(overrideKey) === token,
    );
    const withoutExisting = withoutOverride(current, key);
    const edited = field && isRedundantConfigOverride(field, value)
      ? withoutExisting
      : {
          ...withoutExisting,
          [field?.key ?? existingKey ?? key]: value,
        };
    return preserveIdentity(current, normalizedOverrides(fields, edited));
  },

  clear(fields: ConfigField[], current: OverrideValues, key: string) {
    return preserveIdentity(
      current,
      normalizedOverrides(fields, withoutOverride(current, key)),
    );
  },
};

export function inactivePresetOwnedOverrideKeys(
  fields: ConfigField[],
  overrides: OverrideValues,
) {
  const presetOwnedKeys = new Set(
    fields
      .filter((field) => field.locked)
      .map((field) => configKeyToken(field.key)),
  );
  return Object.keys(overrides)
    .filter((key) => presetOwnedKeys.has(configKeyToken(key)))
    .sort((left, right) => left.localeCompare(right));
}

export function effectivePresetOverrides(
  fields: ConfigField[],
  overrides: OverrideValues,
): OverrideValues {
  const normalized = normalizedOverrides(fields, overrides);
  const inactiveKeys = new Set(
    inactivePresetOwnedOverrideKeys(fields, normalized),
  );
  if (inactiveKeys.size === 0) {
    return { ...normalized };
  }
  return Object.fromEntries(
    Object.entries(normalized).filter(([key]) => !inactiveKeys.has(key)),
  );
}

export function modifiedRuntimeDefaultCount(
  fields: ConfigField[],
  overrides: OverrideValues,
) {
  return fields.filter((field) => hasOverride(overrides, field.key)).length;
}

export function presetOwnedRuntimeDefaultCount(fields: ConfigField[]) {
  return fields.filter((field) => Boolean(field.locked)).length;
}

export function runtimeDefaultsMetrics(
  fields: ConfigField[],
  overrides: OverrideValues,
): RuntimeDefaultsMetrics {
  const overrideCount = modifiedRuntimeDefaultCount(fields, overrides);
  const presetCount = presetOwnedRuntimeDefaultCount(fields);
  const state =
    overrideCount > 0 && presetCount > 0
      ? "override-and-preset"
      : overrideCount > 0
        ? "override"
        : presetCount > 0
          ? "preset"
          : "default";
  return {
    fieldCount: fields.length,
    overrideCount,
    presetCount,
    state,
  };
}
