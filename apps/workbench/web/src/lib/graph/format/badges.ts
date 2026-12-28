import type { GraphNode } from "@/lib/api/inspection";
import { isRecord } from "@/lib/graph/helpers";
import { nodeDimsText, type NodeDetailEntry } from "@/lib/graph/format/text";

const PREVIEW_ONLY_DETAIL_KEYS = new Set([
  "weightShape",
  "biasShape",
  "dims",
  "inputDim",
  "inputShape",
  "hiddenDim",
  "outputDim",
  "outputShape",
  "shapeTransition",
  "cluster",
  "terminalReach",
]);

const CONFIG_SUPPLEMENT_DETAIL_KEYS = new Set([
  "gateOption",
  "gateProjection",
  "gatePlacement",
  "gateShared",
  "gateBranches",
  "gateCandidates",
  "recurrent",
  "childrenSummarized",
  "preservedPositions",
  "generatedPositions",
  "generatorGate",
  "patchGrid",
  "protectedPositions",
]);

export function nodeBadges(details: GraphNode["details"]) {
  const badges: Array<[string, unknown]> = [];
  if (typeof details.dims === "string") {
    badges.push(["dims", details.dims]);
  }
  if (typeof details.compressionMethod === "string") {
    badges.push(["compress", details.compressionMethod]);
  }
  if (typeof details.restorationOption === "string") {
    badges.push(["restore", details.restorationOption]);
  }
  if (typeof details.decoderOption === "string") {
    badges.push(["decoder", details.decoderOption]);
  }
  if (typeof details.activation === "string" && details.activation !== "DISABLED") {
    badges.push(["act", details.activation]);
  }
  if (typeof details.layerNorm === "string" && details.layerNorm !== "DISABLED") {
    badges.push(["norm", details.layerNorm]);
  }
  if (typeof details.dropout === "number" && details.dropout > 0) {
    badges.push(["drop", details.dropout]);
  }
  if (details.gate === true) {
    badges.push(["gate", details.gateComposition ?? "on"]);
    if (typeof details.gateSource === "string") {
      badges.push(["source", details.gateSource]);
    }
    if (typeof details.gateActivation === "string") {
      badges.push(["gate act", details.gateActivation]);
    }
  }
  if (details.halting === true) {
    badges.push(["halt", "on"]);
  }
  if (typeof details.stopping === "string") {
    badges.push(["stop", details.stopping]);
  }
  if (typeof details.updateOption === "string") {
    badges.push(["update", details.updateOption]);
  }
  if (typeof details.terminalBalance === "string") {
    badges.push(["balance", details.terminalBalance]);
  }
  if (typeof details.terminalSelection === "string") {
    badges.push(["selection", details.terminalSelection]);
  }
  if (typeof details.terminalRouter === "string") {
    badges.push(["router", details.terminalRouter]);
  }
  if (typeof details.entryTopK === "number") {
    badges.push(["entry k", details.entryTopK]);
  }
  if (typeof details.terminalTopK === "number") {
    badges.push(["terminal k", details.terminalTopK]);
  }
  if (isRecord(details.recurrent)) {
    badges.push(["steps", details.recurrent.maxSteps]);
    const { roles, lowCycles, highCycles, iterationSchedule } = details.recurrent;
    if (isRecord(roles)) {
      for (const key of ["high", "low"]) {
        const role = roles[key];
        if (isRecord(role) && typeof role.module === "string") {
          badges.push([key === "high" ? "H" : "L", `${role.module} · ${role.parameterCount}`]);
        }
      }
      if (isRecord(iterationSchedule)) {
        badges.push(["cycles", `${iterationSchedule.activeIterations}/${highCycles} H × ${lowCycles} L`]);
      }
    }
    if (
      typeof details.recurrent.layerNorm === "string" &&
      details.recurrent.layerNorm !== "DISABLED"
    ) {
      badges.push(["r-norm", details.recurrent.layerNorm]);
    }
  }
  return badges;
}

function shapeText(value: unknown) {
  if (typeof value === "string" && value.trim().length > 0) {
    return value;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return "scalar";
    }
    if (value.every((item) => typeof item === "number" || typeof item === "string")) {
      return value.join(" x ");
    }
  }
  return null;
}

export function parameterShapeEntries(details: GraphNode["details"]) {
  return [
    ["weightShape", "W"],
    ["biasShape", "b"],
  ].flatMap(([key, label]) => {
    const shape = shapeText(details[key]);
    return shape ? [{ key, label, shape }] : [];
  });
}

export function parameterShapeDimsText(
  details: GraphNode["details"],
  config?: GraphNode["config"],
  visibleDimsTexts: Array<string | null | undefined> = [],
) {
  const dimsText = nodeDimsText(details, config);
  if (!dimsText) {
    return undefined;
  }

  return visibleDimsTexts.some((visibleDimsText) => visibleDimsText === dimsText)
    ? undefined
    : dimsText;
}

export function nodeDetailEntries(
  details: GraphNode["details"],
  config?: GraphNode["config"],
): NodeDetailEntry[] {
  if (config) {
    return [
      ...config.fields.map((field) => ({
        key: field.key,
        value: field.value,
        source: "config" as const,
      })),
      ...Object.entries(details)
        .filter(([key]) => CONFIG_SUPPLEMENT_DETAIL_KEYS.has(key))
        .map(([key, value]) => ({ key, value, source: "details" as const })),
    ];
  }

  return Object.entries(details)
    .filter(([key]) => !PREVIEW_ONLY_DETAIL_KEYS.has(key))
    .map(([key, value]) => ({ key, value, source: "details" as const }));
}
