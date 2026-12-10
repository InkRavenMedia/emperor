import { type Dispatch, type SetStateAction } from "react";
import type { LogExperiment, LogRun, LogScalarSeries } from "@/lib/api/logs";
import { formatNumber } from "@/lib/format";
import { mixedImageCurve } from "./mixed-image-plots";
import {
  modelIdentityKey,
  modelNameForId,
  modelTypeForId,
  uniqueValidValues,
} from "@/lib/selection";
import {
  isConfusionMatrixHeatmapTag,
  isConfusionMatrixScalarTag,
} from "@/features/workbench/state/logs/log-diagnostics";

const IMAGE_OBJECTIVE_SCALAR_TAGS = [
  "validation/class_accuracy",
  "validation/reconstruction_loss",
  "train/class_accuracy",
  "train/reconstruction_loss",
];

export const COMMON_SCALAR_TAGS = [
  "train/loss",
  "train/accuracy",
  "train/loss_epoch",
  "train/accuracy_epoch",
  "validation/loss",
  "validation/accuracy",
  "validation/loss_epoch",
  "validation/accuracy_epoch",
  ...IMAGE_OBJECTIVE_SCALAR_TAGS,
  "gap/accuracy",
  "gap/loss",
  "best_validation/accuracy",
  "best_validation/loss",
  "best_validation/epoch",
  "gradients/global_norm",
  "parameters/global_norm",
  "updates/update_to_weight_ratio",
  "gradients/nan_count",
  "gradients/inf_count",
  "train/confidence/mean",
  "train/calibration/ece",
  "validation/confidence/mean",
  "validation/calibration/ece",
  "test/loss",
  "test/accuracy",
];

export const DEFAULT_SCALAR_TAGS = [
  "validation/accuracy_epoch",
  "validation/loss_epoch",
  "train/loss_epoch",
  "train/accuracy_epoch",
  ...IMAGE_OBJECTIVE_SCALAR_TAGS,
];

export const LOG_PLOT_SELECTOR_SCALAR_TAGS = [
  "train/loss",
  "train/accuracy",
  "train/loss_epoch",
  "train/accuracy_epoch",
  "train/confidence/mean",
  "train/calibration/ece",
  "train/f1_score",
  "validation/loss",
  "validation/accuracy",
  "validation/loss_epoch",
  "validation/accuracy_epoch",
  "validation/confidence/mean",
  "validation/calibration/ece",
  "validation/f1_score",
  ...IMAGE_OBJECTIVE_SCALAR_TAGS,
  "train/class_loss",
  "validation/class_loss",
  "train/auxiliary_loss",
  "validation/auxiliary_loss",
];

export function isDefaultScalarTag(tag: string) {
  const curve = mixedImageCurve(tag);
  return DEFAULT_SCALAR_TAGS.includes(tag) || !!(curve && (curve.classOnly || tag.startsWith("train/")));
}

export function isLogPlotSelectorScalarTag(tag: string) {
  return LOG_PLOT_SELECTOR_SCALAR_TAGS.includes(tag) || !!mixedImageCurve(tag);
}

export const LOG_METRIC_GROUPS = [
  { key: "train", label: "Train" },
  { key: "validation", label: "Validation" },
  { key: "test", label: "Test" },
  { key: "other", label: "Other" },
] as const;

export type LogMetricGroupKey = (typeof LOG_METRIC_GROUPS)[number]["key"];

export type ChecklistOption = {
  value: string;
  label: string;
  detail?: string;
  count?: number;
};

export type RenderableLogMetric = {
  tag: string;
  series: LogScalarSeries[];
};

export type TrainValidationScalarPair = {
  suffix: string;
  trainTag: string;
  validationTag: string;
};

export type LogMetricsByGroup = Record<LogMetricGroupKey, RenderableLogMetric[]>;
export type LogMetricTagsByGroup = Record<LogMetricGroupKey, string[]>;

type LogScalarTagRun = {
  scalarTags: string[];
};

export function buildCountOptions(
  runs: LogRun[],
  key: keyof Pick<LogRun, "experiment" | "dataset" | "model" | "preset">,
) {
  const counts = new Map<string, number>();
  for (const run of runs) {
    const value = run[key];
    counts.set(value, (counts.get(value) ?? 0) + 1);
  }
  return Array.from(counts, ([value, count]) => ({
    value,
    label: value,
    count,
  })).sort((a, b) => a.label.localeCompare(b.label));
}

export function logRunModelKey(run: Pick<LogRun, "modelType" | "model">) {
  return modelIdentityKey({ modelType: run.modelType, model: run.model });
}

export function buildModelCountOptions(runs: LogRun[]) {
  const counts = new Map<string, { count: number; modelType: string; model: string }>();
  for (const run of runs) {
    const value = logRunModelKey(run);
    const current = counts.get(value);
    counts.set(value, {
      count: (current?.count ?? 0) + 1,
      modelType: run.modelType,
      model: run.model,
    });
  }
  return Array.from(counts, ([value, item]) => ({
    value,
    label: `${modelNameForId(item)} · ${modelTypeForId(item)}`,
    count: item.count,
  })).sort((a, b) => a.label.localeCompare(b.label));
}

export function buildExperimentOptions(experiments: LogExperiment[]) {
  return experiments
    .map((experiment) => ({
      value: experiment.experiment,
      label: experiment.experiment,
      count: experiment.runCount,
    }))
    .sort((a, b) => a.label.localeCompare(b.label));
}

function sortScalarTagOptions(options: ChecklistOption[]) {
  return options.sort((a, b) => {
    const commonA = COMMON_SCALAR_TAGS.indexOf(a.value);
    const commonB = COMMON_SCALAR_TAGS.indexOf(b.value);
    if (commonA >= 0 || commonB >= 0) {
      return (commonA >= 0 ? commonA : 999) - (commonB >= 0 ? commonB : 999);
    }
    return a.value.localeCompare(b.value);
  });
}

export function buildLogScalarTagOptions(tagRuns: LogScalarTagRun[] | undefined) {
  const scalarCounts = new Map<string, number>();
  const confusionMatrixRateCounts = new Map<string, number>();

  for (const runTags of tagRuns ?? []) {
    for (const tag of runTags.scalarTags) {
      if (isConfusionMatrixScalarTag(tag)) {
        if (isConfusionMatrixHeatmapTag(tag)) {
          confusionMatrixRateCounts.set(
            tag,
            (confusionMatrixRateCounts.get(tag) ?? 0) + 1,
          );
        }
        continue;
      }
      scalarCounts.set(tag, (scalarCounts.get(tag) ?? 0) + 1);
    }
  }

  const tagOptions = sortScalarTagOptions(
    Array.from(scalarCounts, ([value, count]) => ({
      value,
      label: value,
      count,
    })),
  );
  const confusionMatrixRateTags = Array.from(confusionMatrixRateCounts.keys()).sort(
    (a, b) => a.localeCompare(b),
  );

  return {
    tagOptions,
    confusionMatrixRateTags,
  };
}

function trainValidationSuffix(tag: string, prefix: "train/" | "validation/") {
  return tag.startsWith(prefix) ? tag.slice(prefix.length) : null;
}

export function buildTrainValidationScalarPairs(
  tagOptions: readonly Pick<ChecklistOption, "value">[],
): TrainValidationScalarPair[] {
  const trainSuffixes = new Set<string>();
  const validationSuffixes = new Set<string>();
  const orderedSuffixes: string[] = [];
  const addSuffix = (suffix: string) => {
    if (!orderedSuffixes.includes(suffix)) {
      orderedSuffixes.push(suffix);
    }
  };

  for (const option of tagOptions) {
    const trainSuffix = trainValidationSuffix(option.value, "train/");
    if (trainSuffix !== null) {
      trainSuffixes.add(trainSuffix);
      addSuffix(trainSuffix);
      continue;
    }
    const validationSuffix = trainValidationSuffix(option.value, "validation/");
    if (validationSuffix !== null) {
      validationSuffixes.add(validationSuffix);
      addSuffix(validationSuffix);
    }
  }

  return orderedSuffixes
    .filter((suffix) => trainSuffixes.has(suffix) && validationSuffixes.has(suffix))
    .map((suffix) => ({
      suffix,
      trainTag: `train/${suffix}`,
      validationTag: `validation/${suffix}`,
    }));
}

export function defaultTrainValidationScalarPairSuffixes(
  pairs: readonly TrainValidationScalarPair[],
) {
  return pairs
    .filter(
      (pair) =>
        !mixedImageCurve(pair.trainTag) &&
        isDefaultScalarTag(pair.trainTag) && isDefaultScalarTag(pair.validationTag),
    )
    .map((pair) => pair.suffix);
}

export function formatRunLabel(run: LogRun) {
  return [
    run.experiment,
    run.dataset,
    `${run.model} · ${run.modelType}`,
    run.preset,
    run.timestamp ?? run.runName,
  ].join(" · ");
}

export function formatMetricValue(value: unknown) {
  if (typeof value === "number") {
    return formatNumber(value);
  }
  if (typeof value === "string" || typeof value === "boolean") {
    return String(value);
  }
  if (value === null || value === undefined) {
    return "None";
  }
  return JSON.stringify(value);
}

export function isTestMetricTag(tag: string) {
  return tag.startsWith("test/");
}

export function metricGroupForTag(tag: string): LogMetricGroupKey {
  if (tag.startsWith("train/") || tag.startsWith("train_step/")) {
    return "train";
  }
  if (tag.startsWith("validation/")) {
    return "validation";
  }
  if (isTestMetricTag(tag)) {
    return "test";
  }
  return "other";
}

export function groupLogMetricTags(tags: string[]): LogMetricTagsByGroup {
  const groups: LogMetricTagsByGroup = {
    train: [],
    validation: [],
    test: [],
    other: [],
  };
  for (const tag of tags) {
    if (isConfusionMatrixScalarTag(tag)) {
      continue;
    }
    groups[metricGroupForTag(tag)].push(tag);
  }
  return groups;
}

export function groupLogPlotSelectorTags(tags: string[]): LogMetricTagsByGroup {
  return groupLogMetricTags(tags.filter((tag) => isLogPlotSelectorScalarTag(tag)));
}

export function setAllValues(
  setValues: Dispatch<SetStateAction<Set<string> | null>>,
  values: string[],
) {
  setValues(new Set(values));
}

export function setNoValues(setValues: Dispatch<SetStateAction<Set<string> | null>>) {
  setValues(new Set());
}

export function selectedOptionsSet(selected: Set<string>, options: ChecklistOption[]) {
  return new Set(
    uniqueValidValues(
      Array.from(selected),
      options.map((option) => option.value),
    ),
  );
}
