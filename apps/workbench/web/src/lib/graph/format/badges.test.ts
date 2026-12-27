import { describe, expect, it } from "vitest";

import { nodeBadges, nodeDetailEntries } from "./badges";

describe("Gate inspection", () => {
  it("keeps the legacy on badge when there is no composition metadata", () => {
    expect(nodeBadges({ gate: true })).toEqual([["gate", "on"]]);
    expect(nodeBadges({ gate: false })).toEqual([]);
  });

  it("shows both the effective operation and underlying gate settings", () => {
    const details = {
      gate: true,
      activation: "DISABLED",
      gateComposition: "AdaptiveActivationGate",
      gateSource: "model input",
      gateActivation: "SIGMOID",
      gateOption: "ACTIVATION_BLEND",
      gatePlacement: "EXPANSION",
      gateShared: false,
      gateBranches: ["model input → value", "model input → gate"],
      gateCandidates: ["GELU", "SQUARED_RELU"],
      gateProjection: "32 → 1",
    };
    expect(nodeBadges(details)).toEqual([
      ["gate", "AdaptiveActivationGate"],
      ["source", "model input"],
      ["gate act", "SIGMOID"],
    ]);
    const entries = nodeDetailEntries(details, { typeName: "LayerConfig", fields: [] });
    expect(entries.map((entry) => entry.key)).toEqual([
      "gateOption", "gatePlacement", "gateShared", "gateBranches", "gateCandidates", "gateProjection",
    ]);
  });
});
