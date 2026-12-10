import type { LogScalarSeries } from "@/lib/api/logs";

const sources = [
  ["mnist", "MNIST"],
  ["fashion-mnist", "Fashion-MNIST"],
  ["cifar10", "CIFAR-10"],
  ["cifar100", "CIFAR-100"],
  ["svhn", "SVHN"],
] as const;

const measures = {
  dataset_accuracy: "Dataset accuracy",
  class_accuracy: "Local-class accuracy",
  pair_accuracy: "Exact-pair accuracy",
  loss: "Supervised loss",
};

type SourceCurve = { title: string; label: string; index: number; classOnly?: true };
const curves = new Map<string, SourceCurve>();
for (const stage of ["train", "validation"]) {
  for (const [measure, title] of Object.entries(measures)) {
    // Historical joint runs also log per-source validation loss.
    if (measure === "loss" && stage === "validation") continue;
    sources.forEach(([source, label], index) => {
      curves.set(`${stage}/${source}/${measure}`, { title, label, index });
    });
    if (measure !== "loss") {
      curves.set(`${stage}/macro_${measure}`, { title, label: "Mean", index: sources.length });
    }
  }
}

const classificationSources = [...sources, ["image-net32", "ImageNet-32"]] as const;
const classificationMeasures = {
  classification_accuracy: "Classification accuracy",
  classification_cross_entropy: "Classification cross-entropy",
};
for (const stage of ["train", "train_step", "validation", "test"]) {
  for (const [measure, title] of Object.entries(classificationMeasures)) {
    classificationSources.forEach(([source, label], index) => {
      curves.set(`${stage}/${source}/${measure}`, {
        title: stage === "train_step" ? `${title} by optimizer step` : title,
        label,
        index,
        classOnly: true,
      });
    });
  }
}

export function mixedImageCurve(tag: string) {
  return curves.get(tag);
}

export function sourceClassificationMetricLabel(tag: string) {
  const curve = mixedImageCurve(tag);
  return curve?.classOnly ? `${curve.label} · ${curve.title}` : tag;
}

type ScalarMetric = { tag: string; series: LogScalarSeries[] };
type ScalarPlot = { title: string; tags: string[]; series: LogScalarSeries[] };

// Called for one stage at a time. Ordinary scalar tags keep their own charts.
export function groupSourceCurves(metrics: ScalarMetric[]): ScalarPlot[] {
  const plots = new Map<string, ScalarPlot>();
  for (const { tag, series } of metrics) {
    const title = mixedImageCurve(tag)?.title ?? tag;
    const plot = plots.get(title);
    if (plot) {
      plot.tags.push(tag);
      plot.series.push(...series);
    } else {
      plots.set(title, { title, tags: [tag], series: [...series] });
    }
  }
  return [...plots.values()];
}
