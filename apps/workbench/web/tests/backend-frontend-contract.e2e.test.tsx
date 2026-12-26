import { type ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { QueryClient } from "@tanstack/react-query";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { ConfigSectionAccordion } from "@/features/workbench/components/config/config-section-accordion";
import { SelectedNodeDetailsView } from "@/features/workbench/components/graph/selected-node-details-view";
import { runtimeDefaultsEditor } from "@/features/workbench/state/runtime-defaults/runtime-defaults";
import { presentRuntimeDefaultsSchema } from "@/features/workbench/state/runtime-defaults/runtime-defaults-presentation";
import {
  logout,
  resetApiBaseUrl,
  signIn,
  useApiBaseUrl as applyApiBaseUrl,
  type WorkbenchConnectionActionEnvironment,
} from "@/features/workbench/providers/_workbench-connection-actions";
import {
  createMutationRequestOptions,
  isUnauthorizedApiError,
} from "@/lib/api/client";
import {
  observeWorkbenchAuthMode,
  getWorkbenchConnectionRuntimeSnapshot,
} from "@/lib/api/_connection-runtime";
import {
  createConfigSnapshot,
  fetchConfigSnapshotLibrary,
  fetchConfigSnapshots,
} from "@/lib/api/config-snapshots";
import { fetchCapabilities, fetchHealth } from "@/lib/api/health";
import { fetchModels } from "@/lib/api/model-catalog";
import { fetchConfigSchema, fetchSearchSpace } from "@/lib/api/models";
import { inspectModel } from "@/lib/api/inspection";
import {
  createTrainingJob,
  fetchTrainingJob,
  fetchTrainingRunPlan,
} from "@/lib/api/training-jobs";
import { groupConfigFieldsBySectionPath, type OverrideValues } from "@/lib/config";
import { nodeBadges } from "@/lib/graph/format/badges";
import { buildTrainingCommand } from "@/lib/training-command";
import {
  matplotlibConfigDirectory,
  resolveRepositoryPython,
} from "../scripts/runtime-paths.mjs";

const RUN_CONTRACT_E2E = process.env.WORKBENCH_RUN_CONTRACT_E2E === "1";
const TOKEN = "contract-e2e-token";
const REPOSITORY_ROOT = resolve(process.cwd(), "../../..");
const API_ROOT = join(
  REPOSITORY_ROOT,
  "apps/workbench/api",
);

type RunningBackend = {
  baseUrl: string;
  child: ChildProcessWithoutNullStreams;
  output: () => string;
  root: string;
};

const backends: RunningBackend[] = [];
const nativeFetch = globalThis.fetch;
const connectionEnvironment: WorkbenchConnectionActionEnvironment = {
  queryClient: new QueryClient(),
  resetProtectedState: () => undefined,
};

function getWorkbenchApiBaseUrl() {
  return getWorkbenchConnectionRuntimeSnapshot().apiBaseUrl;
}

async function setWorkbenchApiBaseUrl(url: string) {
  const outcome = await applyApiBaseUrl(connectionEnvironment, url);
  if (!outcome.ok) {
    throw new Error(outcome.message);
  }
}

async function resetWorkbenchApiBaseUrl() {
  const outcome = await resetApiBaseUrl(connectionEnvironment);
  if (!outcome.ok) {
    throw new Error(outcome.message);
  }
}

async function setSessionAuthToken(token: string) {
  const outcome = await signIn(connectionEnvironment, token);
  if (!outcome.ok) {
    throw new Error(outcome.message);
  }
}

async function clearSessionAuthToken() {
  const outcome = await logout(connectionEnvironment);
  if (!outcome.ok) {
    throw new Error(outcome.message);
  }
}

async function unusedLoopbackPort() {
  const server = createServer();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  if (!address || typeof address === "string") {
    server.close();
    throw new Error("Could not reserve a loopback port for the contract E2E");
  }
  const { port } = address;
  await new Promise<void>((resolve, reject) => {
    server.close((error) => (error ? reject(error) : resolve()));
  });
  return port;
}

async function waitForHealth(backend: RunningBackend) {
  const deadline = Date.now() + 20_000;
  while (Date.now() < deadline) {
    if (backend.child.exitCode !== null) {
      throw new Error(
        `Contract backend exited during startup:\n${backend.output()}`,
      );
    }
    try {
      const response = await nativeFetch(`${backend.baseUrl}/health`);
      if (response.ok) {
        return;
      }
    } catch {
      // The socket is not listening yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  throw new Error(`Contract backend did not start:\n${backend.output()}`);
}

async function startBackend(name: string) {
  const port = await unusedLoopbackPort();
  const root = await mkdtemp(join(tmpdir(), `emperor-contract-${name}-`));
  const python = resolveRepositoryPython(REPOSITORY_ROOT);
  const backendEnvironment: NodeJS.ProcessEnv = {
    ...process.env,
    MPLCONFIGDIR: matplotlibConfigDirectory(),
  };
  delete backendEnvironment.PYTHONPATH;
  delete backendEnvironment.PYTHONSAFEPATH;
  const child = spawn(
    python,
    [
      "-m",
      "tests.e2e.contract_server",
      "--root",
      root,
      "--port",
      String(port),
      "--token",
      TOKEN,
      "--frontend-origin",
      window.location.origin,
    ],
    {
      cwd: API_ROOT,
      env: backendEnvironment,
      stdio: "pipe",
    },
  );
  let output = "";
  child.stdout.on("data", (chunk) => {
    output += String(chunk);
  });
  child.stderr.on("data", (chunk) => {
    output += String(chunk);
  });
  const backend = {
    baseUrl: `http://127.0.0.1:${port}`,
    child,
    output: () => output,
    root,
  };
  backends.push(backend);
  await waitForHealth(backend);
  return backend;
}

async function waitForExit(
  child: ChildProcessWithoutNullStreams,
  timeout: number,
) {
  if (child.exitCode !== null) {
    return true;
  }
  return new Promise<boolean>((resolve) => {
    const handleExit = () => {
      clearTimeout(timer);
      resolve(true);
    };
    const timer = setTimeout(() => {
      child.off("exit", handleExit);
      resolve(child.exitCode !== null);
    }, timeout);
    child.once("exit", handleExit);
  });
}

async function stopBackend(backend: RunningBackend) {
  if (backend.child.exitCode === null) {
    backend.child.kill("SIGTERM");
    if (!(await waitForExit(backend.child, 1_000))) {
      backend.child.kill("SIGKILL");
      await waitForExit(backend.child, 3_000);
    }
  }
  await rm(backend.root, { force: true, recursive: true });
}

async function captureError(action: () => Promise<unknown>) {
  try {
    await action();
  } catch (error) {
    return error;
  }
  throw new Error("Expected the frontend API client request to fail");
}

describe.skipIf(!RUN_CONTRACT_E2E)(
  "live backend/frontend contract",
  () => {
    let alpha: RunningBackend;
    let beta: RunningBackend;

    beforeAll(async () => {
      window.sessionStorage.clear();
      alpha = await startBackend("alpha");
      beta = await startBackend("beta");
      globalThis.fetch = (input, init) => {
        const headers = new Headers(init?.headers);
        headers.set("Origin", window.location.origin);
        return nativeFetch(input, { ...init, headers });
      };
    }, 30_000);

    afterAll(async () => {
      globalThis.fetch = nativeFetch;
      await clearSessionAuthToken();
      await resetWorkbenchApiBaseUrl();
      await Promise.all(backends.map(stopBackend));
    }, 15_000);

    it("crosses auth, mutation, origin, error, and logout boundaries", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      expect(getWorkbenchApiBaseUrl()).toBe(alpha.baseUrl);
      await expect(fetchHealth()).resolves.toEqual({ status: "ok" });
      await expect(fetchCapabilities()).resolves.toMatchObject({
        authMode: "bearer",
        configSnapshotsEnabled: true,
        trainingEnabled: true,
        uploadsEnabled: false,
      });
      observeWorkbenchAuthMode("bearer");

      const missingTokenError = await captureError(() =>
        fetchModels(),
      );
      expect(isUnauthorizedApiError(missingTokenError)).toBe(true);
      if (isUnauthorizedApiError(missingTokenError)) {
        expect(missingTokenError).toMatchObject({
          detail: "Missing or invalid bearer credentials",
          method: "GET",
          path: "/models",
          status: 401,
        });
      }

      await setSessionAuthToken("wrong-token");
      observeWorkbenchAuthMode("bearer");
      expect(
        isUnauthorizedApiError(
          await captureError(fetchModels),
        ),
      ).toBe(true);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      const models = await fetchModels();
      expect(models.models).toContainEqual({
        model: "linear",
        modelType: "linears",
      });

      const snapshot = await createConfigSnapshot(
        {
          model: "linear",
          modelType: "linears",
          name: "alpha snapshot",
          overrides: { batch_size: "2" },
          preset: "baseline",
        },
        createMutationRequestOptions(),
      );
      expect(snapshot.name).toBe("alpha snapshot");

      const job = await createTrainingJob(
        {
          datasets: ["Mnist"],
          logFolder: "contract_e2e",
          model: "linear",
          modelType: "linears",
          monitors: [],
          overrides: {},
          preset: "baseline",
        },
        createMutationRequestOptions(),
      );
      expect(job).toMatchObject({
        logTail: ["fake training log"],
        model: "linear",
        modelType: "linears",
        status: "running",
      });
      await expect(fetchTrainingJob(job.id)).resolves.toMatchObject({
        id: job.id,
        status: "running",
      });

      await setWorkbenchApiBaseUrl(beta.baseUrl);
      expect(getWorkbenchApiBaseUrl()).toBe(beta.baseUrl);
      await expect(fetchCapabilities()).resolves.toMatchObject({
        authMode: "bearer",
        trainingEnabled: true,
      });
      observeWorkbenchAuthMode("bearer");
      await expect(
        fetchModels(),
      ).resolves.toMatchObject({ models: expect.any(Array) });
      await expect(fetchConfigSnapshotLibrary()).resolves.toEqual({
        snapshots: [],
      });
      const normalizedError = await captureError(() => fetchTrainingJob(job.id));
      expect(normalizedError).toMatchObject({
        detail: `Unknown training job '${job.id}'.`,
        method: "GET",
        path: `/training/jobs/${job.id}`,
        status: 400,
      });
      expect(String(normalizedError)).toContain(beta.baseUrl);

      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      observeWorkbenchAuthMode("bearer");
      await expect(
        fetchModels(),
      ).resolves.toMatchObject({ models: expect.any(Array) });
      await expect(fetchConfigSnapshotLibrary()).resolves.toMatchObject({
        snapshots: [expect.objectContaining({ id: snapshot.id })],
      });

      await clearSessionAuthToken();
      const logoutError = await captureError(() =>
        fetchModels(),
      );
      expect(isUnauthorizedApiError(logoutError)).toBe(true);
    }, 30_000);

    it("round-trips independent HRM roles through the live schema and snapshot", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();
      const identity = { modelType: "linears", model: "linear", preset: "baseline" };
      const { fields } = await fetchConfigSchema(identity, identity.preset);
      const composition = "HierarchicalReasoningModelRecurrentConfig";
      for (const role of ["HIGH", "LOW"]) {
        const key = `RECURRENT_${role}_BLOCK_CONFIG`;
        expect(fields.find((field) => field.key === key)).toMatchObject({
          nullable: true, type: "json", default: null,
          applicableWhen: expect.arrayContaining([
            { key: "RECURRENT_FLAG", values: [true] },
            { key: "RECURRENT_COMPOSITION_OPTION", values: [composition] },
          ]),
        });
      }
      const layer = {
        type: "LayerConfig", activation: "ActivationOptions.TANH",
        dropout_probability: 0, layer_norm_position: "LayerNormPositionOptions.DISABLED",
        normalization: "NormalizationOptions.RMS_NORM",
        layer_model_config: { type: "LinearLayerConfig", bias_flag: true },
      };
      const overrides = runtimeDefaultsEditor.replace(fields, {
        RECURRENT_FLAG: "true",
        RECURRENT_COMPOSITION_OPTION: composition,
        RECURRENT_LOW_BLOCK_CONFIG: JSON.stringify(layer),
        RECURRENT_HIGH_BLOCK_CONFIG: JSON.stringify({
          type: "LayerStackConfig", num_layers: 2, hidden_dim: 7, layer_config: layer,
          apply_output_postprocessing_flag: false, last_layer_bias_option: "LastLayerBiasOptions.ENABLED",
        }),
        HIDDEN_DIM: "4",
      });
      const snapshot = await createConfigSnapshot(
        { ...identity, name: "independent HRM", overrides }, createMutationRequestOptions(),
      );
      const graph = await inspectModel({ ...identity, dataset: "Mnist", overrides: snapshot.overrides });
      const hrm = graph.nodes.find((node) => node.typeName === "HierarchicalReasoningModelRecurrent");
      expect(hrm?.details.recurrent).toMatchObject({
        roles: {
          low: { architecture: "LayerConfig", parameterCount: 20 },
          high: { architecture: "LayerStackConfig", parameterCount: 67 },
        },
        sharedParameterCount: 0,
      });
      expect(nodeBadges(hrm!.details)).toContainEqual(["L", "Layer · 20"]);
      const changed = runtimeDefaultsEditor.edit(
        fields, overrides, "RECURRENT_COMPOSITION_OPTION", "TinyRecursiveModelRecurrentConfig",
      );
      expect(changed.RECURRENT_LOW_BLOCK_CONFIG).toBeUndefined();
      expect(changed.RECURRENT_HIGH_BLOCK_CONFIG).toBeUndefined();
    }, 60_000);

    it("round-trips Terminal routing and clears dependent fields", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();
      const identity = { modelType: "vit", model: "linear", preset: "baseline" };
      const { fields } = await fetchConfigSchema(identity, identity.preset);
      const sections = groupConfigFieldsBySectionPath(fields);
      const cluster = {
        CLUSTER_FLAG: "true",
        CLUSTER_ROUTING_MODE: "LEARNED",
        CLUSTER_X_AXIS_TOTAL_NEURONS: "3",
        CLUSTER_TERMINAL_TOP_K: "3",
      };
      let overrides: OverrideValues = { CLUSTER_FLAG: "true" };
      function routingSection(title = "Routing") {
        const presentation = presentRuntimeDefaultsSchema({
          sections,
          overrides,
          search: { query: "" },
        });
        const routing = presentation.sections
          .flatMap((section) => section.children)
          .find((section) => section.title === title);
        return routing ? (
          <ConfigSectionAccordion
            section={routing}
            isOpen
            refCallback={() => undefined}
            onToggle={() => undefined}
            onFieldChange={(key, value) => {
              overrides = runtimeDefaultsEditor.edit(fields, overrides, key, value);
            }}
            onFieldReset={(key) => {
              overrides = runtimeDefaultsEditor.clear(fields, overrides, key);
            }}
          />
        ) : null;
      }
      const form = render(routingSection());
      const selector = { name: "Terminal balancing" };
      const gain = { name: "Balancing gain" };
      function selectBalance(name: string) {
        fireEvent.click(screen.getByRole("button", selector));
        fireEvent.click(screen.getByRole("option", { name }));
        form.rerender(routingSection());
      }
      async function inspectRouting(badge: string) {
        const inspected = await inspectModel({ ...identity, overrides, dataset: "Mnist" });
        const node = inspected.nodes.find((item) => item.typeName === "NeuronCluster");
        if (!node) throw new Error("Missing NeuronCluster");
        const details = render(
          <SelectedNodeDetailsView
            node={node}
            canOpenMonitors={false}
            onOpenMonitors={() => undefined}
          />,
        );
        expect(details.getByText(badge)).toBeVisible();
        expect(details.getByText("entry k: 1")).toBeVisible();
        expect(details.getByText("terminal k: 3")).toBeVisible();
        details.unmount();
      }
      expect(screen.queryByRole("button", selector)).toBeNull();
      overrides = { ...cluster };
      form.rerender(routingSection());
      expect(screen.queryByRole("textbox", gain)).toBeNull();
      selectBalance("GATED");
      fireEvent.change(screen.getByRole("textbox", { name: "Derivative gain" }), {
        target: { value: "0" },
      });
      expect(overrides.CLUSTER_TERMINAL_DERIVATIVE_GAIN).toBe("0");
      selectBalance("DECAY");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_DERIVATIVE_GAIN");
      const decay = screen.getByRole("radiogroup", { name: "Square root decay" });
      fireEvent.click(within(decay).getByRole("radio", { name: "Off" }));
      form.rerender(routingSection());
      expect(overrides.CLUSTER_TERMINAL_SQUARE_ROOT).toBe("false");
      selectBalance("INTEGRAL");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_SQUARE_ROOT");
      fireEvent.change(screen.getByRole("textbox", gain), { target: { value: "0.001" } });
      selectBalance("HISTOGRAM");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_BALANCING_GAIN");
      expect(screen.queryByRole("textbox", gain)).toBeNull();
      fireEvent.change(screen.getByRole("textbox", { name: "Histogram bins" }), {
        target: { value: "512" },
      });
      expect(overrides.CLUSTER_TERMINAL_HISTOGRAM_BINS).toBe("512");
      selectBalance("EXACT");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_HISTOGRAM_BINS");
      expect(screen.queryByRole("textbox", gain)).toBeNull();
      selectBalance("SIGN");
      fireEvent.change(screen.getByRole("textbox", gain), { target: { value: "0" } });
      fireEvent.change(screen.getByRole("textbox", { name: "Entry top-k" }), {
        target: { value: "1" },
      });
      const command = buildTrainingCommand({ ...identity, sections, overrides });
      expect(command).toContain("--cluster-terminal-balancing-option SIGN");
      expect(command).toContain("--cluster-terminal-balancing-gain 0");
      expect(command).toContain("--cluster-entry-top-k 1");
      await inspectRouting("balance: SignBalance");
      const saved = await createConfigSnapshot(
        { ...identity, overrides, name: "Terminal top 3" },
        createMutationRequestOptions(),
      );
      const { snapshots } = await fetchConfigSnapshots(identity);
      const reopened = snapshots.find((item) => item.id === saved.id);
      expect(reopened?.overrides).toEqual(overrides);
      overrides = runtimeDefaultsEditor.replace(fields, reopened?.overrides);
      form.rerender(routingSection());
      expect(screen.getByRole("textbox", gain)).toHaveValue("0");
      fireEvent.click(screen.getByTitle("Reset Terminal balancing"));
      form.rerender(routingSection());
      expect(screen.queryByRole("textbox", gain)).toBeNull();
      expect(overrides).toEqual({ ...cluster, CLUSTER_ENTRY_TOP_K: "1" });
      selectBalance("SIGN");
      fireEvent.change(screen.getByRole("textbox", gain), { target: { value: "0" } });
      fireEvent.click(screen.getByRole("button", { name: "Terminal selection" }));
      expect(screen.queryByRole("option", { name: "SINKHORN" })).toBeNull();
      fireEvent.click(screen.getByRole("option", { name: "PRICE" }));
      form.rerender(routingSection());
      expect(screen.queryByRole("button", selector)).toBeNull();
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_BALANCING_OPTION");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_BALANCING_GAIN");
      fireEvent.change(screen.getByRole("textbox", { name: "Price iterations" }), {
        target: { value: "4" },
      });
      expect(overrides.CLUSTER_TERMINAL_PRICE_ITERATIONS).toBe("4");
      await inspectRouting("selection: PriceSelection");
      fireEvent.click(screen.getByRole("button", { name: "Terminal router" }));
      fireEvent.click(screen.getByRole("option", { name: "BRANCH" }));
      form.rerender(routingSection());
      expect(screen.queryByRole("button", selector)).toBeNull();
      expect(screen.queryByRole("button", { name: "Terminal selection" })).toBeNull();
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_SELECTION_OPTION");
      expect(overrides).not.toHaveProperty("CLUSTER_TERMINAL_PRICE_ITERATIONS");
      const projection = "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG";
      const linear = JSON.stringify({ type: "LinearLayerConfig", bias_flag: true });
      form.rerender(routingSection("Terminal Router"));
      fireEvent.change(screen.getByRole("textbox", { name: "Terminal projection (JSON)" }), {
        target: { value: linear },
      });
      expect(overrides[projection]).toBe(linear);
      form.rerender(routingSection());
      await inspectRouting("router: BranchRouter");
      fireEvent.click(screen.getByRole("button", { name: "Terminal router" }));
      fireEvent.click(screen.getByRole("option", { name: "CENTROID" }));
      form.rerender(routingSection());
      expect(overrides).not.toHaveProperty(projection);
      fireEvent.change(screen.getByRole("textbox", { name: "Centroid gain" }), {
        target: { value: "0" },
      });
      fireEvent.change(screen.getByRole("textbox", { name: "Centroid retention" }), {
        target: { value: "0.95" },
      });
      expect(overrides.CLUSTER_TERMINAL_CENTROID_GAIN).toBe("0");
      expect(overrides.CLUSTER_TERMINAL_CENTROID_RETENTION).toBe("0.95");
      await inspectRouting("router: CentroidRouter");
      fireEvent.click(screen.getByTitle("Reset Terminal router"));
      form.rerender(routingSection());
      expect(overrides).toEqual({ ...cluster, CLUSTER_ENTRY_TOP_K: "1" });
      const plan = await fetchTrainingRunPlan({
        ...identity,
        datasets: ["Mnist"],
        overrides,
        search: {
          mode: "grid",
          values: { CLUSTER_TERMINAL_BALANCING_OPTION: ["SIGN", "INTEGRAL"] },
        },
      });
      expect(plan.runs.map((run) => run.overrides.CLUSTER_TERMINAL_BALANCING_OPTION))
        .toEqual(["SIGN", "INTEGRAL"]);
      const entry = "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG";
      overrides = runtimeDefaultsEditor.edit(fields, overrides, projection, linear);
      form.rerender(routingSection("Entry Router"));
      fireEvent.change(screen.getByRole("textbox", { name: "Entry projection (JSON)" }), {
        target: { value: linear },
      });
      expect(overrides[projection]).toBe(linear);
      expect(overrides[entry]).toBe(linear);
      for (const [key, value] of [
        ["CLUSTER_FLAG", "false"],
        ["CLUSTER_ROUTING_MODE", "SEQUENTIAL"],
      ] as const) {
        const inactive = runtimeDefaultsEditor.edit(fields, overrides, key, value);
        expect(inactive).not.toHaveProperty(projection);
        expect(inactive).not.toHaveProperty(entry);
      }
    }, 90_000);

    it("switches cluster stopping rules and restores saved decisions", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();
      const identity = { modelType: "vit", model: "linear", preset: "baseline" };
      const { fields } = await fetchConfigSchema(identity, identity.preset);
      const sections = groupConfigFieldsBySectionPath(fields);
      const cluster = { CLUSTER_FLAG: "true", CLUSTER_ROUTING_MODE: "LEARNED" };
      let overrides: OverrideValues = { ...cluster };
      function edit(key: string, value: string) {
        overrides = runtimeDefaultsEditor.edit(fields, overrides, key, value);
      }
      function stoppingSection() {
        const presentation = presentRuntimeDefaultsSchema({
          sections, overrides, search: { query: "" },
        });
        const section = presentation.sections
          .flatMap((section) => section.children)
          .find((child) => child.title === "Stopping");
        return section ? (
          <ConfigSectionAccordion
            section={section}
            isOpen
            refCallback={() => undefined}
            onToggle={() => undefined}
            onFieldChange={edit}
            onFieldReset={(key) => {
              overrides = runtimeDefaultsEditor.clear(fields, overrides, key);
            }}
          />
        ) : null;
      }
      const form = render(stoppingSection());
      const selector = { name: "Cluster stopping" };
      function select(name: string) {
        fireEvent.click(screen.getByRole("button", selector));
        fireEvent.click(screen.getByRole("option", { name }));
        form.rerender(stoppingSection());
      }
      select("CONFIDENCE_STABILITY");
      expect(screen.getByText(/^entropy threshold$/i)).toBeInTheDocument();
      edit("CLUSTER_STOPPING_ENTROPY_THRESHOLD", "0");
      const command = buildTrainingCommand({ ...identity, sections, overrides });
      expect(command).toContain("--cluster-stopping-entropy-threshold 0");
      const inspected = await inspectModel({ ...identity, overrides, dataset: "Mnist" });
      const node = inspected.nodes.find((entry) => entry.typeName === "NeuronCluster");
      expect(nodeBadges(node?.details ?? {})).toContainEqual(["stop", "ConfidenceStability"]);
      const saved = await createConfigSnapshot(
        { ...identity, overrides, name: "Confidence stability" },
        createMutationRequestOptions(),
      );
      expect(saved.overrides).toEqual(overrides);
      select("RAVEN");
      expect(screen.queryByText(/^entropy threshold$/i)).toBeNull();
      expect(overrides).not.toHaveProperty("CLUSTER_STOPPING_ENTROPY_THRESHOLD");
      edit("CLUSTER_HALTING_FLAG", "true");
      form.rerender(stoppingSection());
      expect(screen.queryByRole("button", selector)).toBeNull();
      expect(overrides).not.toHaveProperty("CLUSTER_STOPPING_OPTION");
      const { snapshots } = await fetchConfigSnapshots(identity);
      overrides = runtimeDefaultsEditor.replace(fields, snapshots.find(({ id }) => id === saved.id)?.overrides);
      form.rerender(stoppingSection());
      expect(screen.getByRole("button", selector)).toHaveTextContent("CONFIDENCE_STABILITY");
      expect(overrides.CLUSTER_STOPPING_ENTROPY_THRESHOLD).toBe("0");
      const { axes } = await fetchSearchSpace(identity, identity.preset);
      expect(axes.find(({ key }) => key === "CLUSTER_STOPPING_OPTION")?.label).toBe("Cluster stopping");
      const options = ["CONFIDENCE_STABILITY", "RAVEN"];
      const plan = await fetchTrainingRunPlan({
        ...identity,
        datasets: ["Mnist"],
        overrides: cluster,
        search: { mode: "grid", values: { CLUSTER_STOPPING_OPTION: options } },
      });
      expect(plan.runs.map((run) => run.overrides.CLUSTER_STOPPING_OPTION)).toEqual(options);
      const decoder = await fetchConfigSchema({ modelType: "gpt", model: "linear" }, "baseline");
      expect(decoder.fields.some(({ key }) => key === "DECODER_TOKEN_KL_THRESHOLD")).toBe(true);
      expect(decoder.fields.some(({ key }) => key === "CLUSTER_STOPPING_OPTION")).toBe(false);
    }, 60_000);

    it("selects neuron feedback through the package form and plans a search", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();
      const identity = { modelType: "vit", model: "linear", preset: "baseline" };
      const { fields } = await fetchConfigSchema(identity, identity.preset);
      const sections = groupConfigFieldsBySectionPath(fields);
      const cluster = {
        CLUSTER_FLAG: "true",
        CLUSTER_ROUTING_MODE: "LEARNED",
        CLUSTER_X_AXIS_TOTAL_NEURONS: "2",
        CLUSTER_TERMINAL_TOP_K: "2",
        BATCH_SIZE: "8",
      };
      let overrides: OverrideValues = { CLUSTER_FLAG: "true" };
      function edit(key: string, value: string) {
        overrides = runtimeDefaultsEditor.edit(fields, overrides, key, value);
      }
      function localLearningSection(activeSections = sections) {
        const presentation = presentRuntimeDefaultsSchema({
          sections: activeSections,
          overrides,
          search: { query: "" },
        });
        const local = presentation.sections
          .flatMap((section) => section.children)
          .find((section) => section.title === "Local Learning");
        return local ? (
          <ConfigSectionAccordion
            section={local}
            isOpen
            refCallback={() => undefined}
            onToggle={() => undefined}
            onFieldChange={edit}
            onFieldReset={(key) => {
              overrides = runtimeDefaultsEditor.clear(fields, overrides, key);
            }}
          />
        ) : null;
      }
      const form = render(localLearningSection());
      const selector = { name: "Neuron feedback" };
      expect(screen.queryByRole("button", selector)).toBeNull();
      overrides = { ...cluster };
      form.rerender(localLearningSection());
      expect(screen.getByRole("button", selector)).toHaveTextContent("DISABLED");
      const updateSelector = { name: "Neuron update" };
      expect(screen.queryByRole("button", updateSelector)).toBeNull();
      function selectUpdate(name: string) {
        fireEvent.click(screen.getByRole("button", updateSelector));
        fireEvent.click(screen.getByRole("option", { name }));
        form.rerender(localLearningSection());
      }
      function selectFeedback(name: string) {
        fireEvent.click(screen.getByRole("button", selector));
        expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
          "DISABLED", "RECONSTRUCTION", "MEMORY", "SYNTHETIC", "ALL",
        ]);
        fireEvent.click(screen.getByRole("option", { name }));
        form.rerender(localLearningSection());
      }
      selectFeedback("ALL");
      expect(screen.getByRole("button", updateSelector)).toHaveTextContent("Default (BATCH)");
      expect(screen.queryByText(/^learning rate$/i)).toBeNull();
      selectUpdate("PER_VISIT");
      expect(screen.getByText(/^learning rate$/i)).toBeInTheDocument();
      edit("LOCAL_LEARNING_WEIGHT_DECAY", "0");
      selectUpdate("BATCH");
      expect(overrides).not.toHaveProperty("LOCAL_LEARNING_WEIGHT_DECAY");
      expect(screen.queryByText(/^learning rate$/i)).toBeNull();
      selectUpdate("PER_VISIT");
      edit("LOCAL_LEARNING_WEIGHT_DECAY", "0");
      edit("LOCAL_LEARNING_READINESS_FLAG", "true");
      edit("LOCAL_LEARNING_READINESS_THRESHOLD", "0.8");
      edit("LOCAL_LEARNING_SYNTHETIC_RETURN_WEIGHT", "0.2");
      edit("LOCAL_LEARNING_MEMORY_WEIGHT", "0.4");
      form.rerender(localLearningSection());
      expect(screen.getByText(/^readiness threshold$/i)).toBeInTheDocument();
      expect(screen.getByText(/^synthetic return weight$/i)).toBeInTheDocument();
      selectFeedback("MEMORY");
      expect(screen.queryByText(/^readiness threshold$/i)).toBeNull();
      expect(screen.queryByText(/^synthetic return weight$/i)).toBeNull();
      expect(screen.getByText(/^fixed rounds$/i)).toBeInTheDocument();
      expect(screen.getByText(/^trunk config$/i)).toBeInTheDocument();
      const shared = screen.getByRole("radiogroup", { name: /^shared/i });
      fireEvent.click(within(shared).getByRole("radio", { name: "Off" }));
      form.rerender(localLearningSection());
      expect(screen.queryByText(/^trunk config$/i)).toBeNull();
      expect(overrides).toEqual({
        ...cluster,
        FEEDBACK_OPTION: "MEMORY",
        UPDATE_OPTION: "PER_VISIT",
        LOCAL_LEARNING_WEIGHT_DECAY: "0",
        LOCAL_LEARNING_SHARED_FLAG: "false",
        LOCAL_LEARNING_MEMORY_WEIGHT: "0.4",
      });
      const command = buildTrainingCommand({ ...identity, sections, overrides });
      expect(command).toContain("--feedback-option MEMORY");
      expect(command).toContain("--update-option PER_VISIT");
      expect(command).toContain("--local-learning-weight-decay 0");
      expect(command).not.toMatch(/readiness|synthetic/);
      const inspected = await inspectModel({ ...identity, overrides, dataset: "Mnist" });
      expect(inspected.nodes.some((node) => node.typeName === "NeuronFeedback")).toBe(true);
      const neuronCluster = inspected.nodes.find((node) => node.typeName === "NeuronCluster");
      expect(nodeBadges(neuronCluster?.details ?? {})).toContainEqual(["update", "PER_VISIT"]);
      const saved = await createConfigSnapshot(
        { ...identity, overrides, name: "Memory only" },
        createMutationRequestOptions(),
      );
      expect(saved.overrides).toEqual(overrides);
      selectFeedback("DISABLED");
      expect(screen.queryByRole("button", updateSelector)).toBeNull();
      expect(overrides).toEqual(cluster);
      expect(buildTrainingCommand({ ...identity, sections, overrides }))
        .not.toMatch(/--feedback-option|--local-learning/);
      expect(screen.queryByText(/^memory weight$/i)).toBeNull();
      const { axes } = await fetchSearchSpace(identity, identity.preset);
      expect(axes.find(({ key }) => key === "FEEDBACK_OPTION")?.label).toBe("Neuron feedback");
      expect(axes.find(({ key }) => key === "UPDATE_OPTION")?.values).toEqual(["BATCH", "PER_VISIT"]);
      const updates = await fetchTrainingRunPlan({
        ...identity,
        datasets: ["Mnist"],
        overrides: { ...cluster, FEEDBACK_OPTION: "MEMORY" },
        search: { mode: "grid", values: { UPDATE_OPTION: ["BATCH", "PER_VISIT"] } },
      });
      expect(updates.runs.map((run) => run.overrides.UPDATE_OPTION)).toEqual(["BATCH", "PER_VISIT"]);
      const plan = await fetchTrainingRunPlan({
        ...identity,
        datasets: ["Mnist"],
        overrides,
        search: { mode: "grid", values: { FEEDBACK_OPTION: ["MEMORY", "SYNTHETIC"] } },
      });
      expect(plan.runs.map((run) => run.overrides.FEEDBACK_OPTION)).toEqual(["MEMORY", "SYNTHETIC"]);
      const decoder = await fetchConfigSchema({ modelType: "gpt", model: "linear" }, "baseline");
      form.rerender(localLearningSection(groupConfigFieldsBySectionPath(decoder.fields)));
      expect(screen.queryByRole("button", selector)).toBeNull();
      const { snapshots } = await fetchConfigSnapshots(identity);
      const reopened = snapshots.find(({ id }) => id === saved.id);
      overrides = runtimeDefaultsEditor.replace(fields, reopened?.overrides);
      form.rerender(localLearningSection());
      expect(screen.getByRole("button", selector)).toHaveTextContent("MEMORY");
      expect(screen.getByRole("button", updateSelector)).toHaveTextContent("PER_VISIT");
      expect(overrides.LOCAL_LEARNING_WEIGHT_DECAY).toBe("0");
      fireEvent.click(screen.getByTitle("Reset Neuron feedback"));
      expect(overrides).toEqual(cluster);
    }, 60_000);

    it("inspects nested weight normalization through the frontend client", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();

      const identity = { modelType: "linears", model: "linear_adaptive" };
      const schema = await fetchConfigSchema(identity, "baseline");
      const outerProductConfig = "OuterProductDynamicWeightConfig";
      const broadcastSumConfig = "BroadcastSumDynamicWeightConfig";
      const lowRankConfig = "LowRankDynamicWeightConfig";
      const modulatedLowRankConfig = "DiagonallyModulatedLowRankDynamicWeightConfig";
      const fields = Object.fromEntries(
        schema.fields.map((field) => [field.key, field]),
      );
      expect(fields.WEIGHT_OPTION.choices).toEqual(
        expect.arrayContaining([
          outerProductConfig,
          broadcastSumConfig,
          lowRankConfig,
          modulatedLowRankConfig,
        ]),
      );
      expect(fields.WEIGHT_SHARE_GENERATOR_FLAG).toMatchObject({
        type: "bool",
        default: false,
      });
      expect(fields.WEIGHT_FACTOR_SOURCE).toMatchObject({
        type: "enum",
        choices: ["GENERATED", "SHARED_PARAMETER"],
      });
      expect(fields.WEIGHT_NORMALIZATION_OPTION).toMatchObject({
        type: "enum",
        default: null,
        nullable: true,
        choices: [
          "CLAMP", "L2_SCALE", "SOFT_CLAMP", "RMS", "SIGMOID_SCALE", "SOFTSIGN",
        ],
      });
      expect(fields.WEIGHT_NORMALIZATION_POSITION_OPTION.choices).toEqual(
        expect.arrayContaining(["DISABLED", "AFTER_DEPTH_SUM"]),
      );
      expect(fields.WEIGHT_NORMALIZATION_LEARNABLE_SCALE_FLAG).toMatchObject({
        type: "bool",
        default: false,
      });

      const commonOverrides = {
        HIDDEN_DIM: "4",
        STACK_NUM_LAYERS: "1",
        WEIGHT_OPTION_FLAG: "true",
        GENERATOR_DEPTH: "3",
        ADAPTIVE_GENERATOR_STACK_HIDDEN_DIM: "4",
        ADAPTIVE_GENERATOR_STACK_NUM_LAYERS: "1",
      };
      const cases = [
        [outerProductConfig, null, "AFTER_OUTER_PRODUCT", false, false],
        [outerProductConfig, "SOFTSIGN", "BEFORE_OUTER_PRODUCT", true, false],
        [outerProductConfig, "SOFTSIGN", "AFTER_OUTER_PRODUCT", true, false],
        [outerProductConfig, "SOFTSIGN", "AFTER_DEPTH_SUM", false, false],
        [outerProductConfig, "SOFTSIGN", "AFTER_OUTER_PRODUCT", false, true],
        [broadcastSumConfig, "SOFTSIGN", "DISABLED", true, false],
        [broadcastSumConfig, "SOFTSIGN", "DISABLED", true, true],
        [lowRankConfig, "SOFTSIGN", "DISABLED", true, false],
        [lowRankConfig, "SOFTSIGN", "DISABLED", true, true],
        [modulatedLowRankConfig, "SOFTSIGN", "DISABLED", true, false],
        [modulatedLowRankConfig, "SOFTSIGN", "DISABLED", true, true],
        [modulatedLowRankConfig, "SOFTSIGN", "DISABLED", true, false, "SHARED_PARAMETER"],
      ] as const;
      for (const [weightOption, method, position, learnable, shareGenerator, factorSource] of cases) {
        const typeName = weightOption.replace(/Config$/, "");
        const overrides = {
          ...commonOverrides,
          WEIGHT_OPTION: weightOption,
          WEIGHT_SHARE_GENERATOR_FLAG: String(shareGenerator),
          ...(factorSource ? { WEIGHT_FACTOR_SOURCE: factorSource } : {}),
          WEIGHT_NORMALIZATION_OPTION: method ?? "",
          WEIGHT_NORMALIZATION_POSITION_OPTION: position,
          WEIGHT_NORMALIZATION_LEARNABLE_SCALE_FLAG: String(learnable),
        };
        const graph = await inspectModel({
          ...identity,
          preset: "baseline",
          dataset: "Mnist",
          overrides,
        });
        const weights = graph.nodes.filter((node) => node.typeName === typeName);
        const policies = graph.nodes.filter(
          (node) => node.typeName === "WeightNormalizationPolicy",
        );
        expect(weights.length).toBeGreaterThan(0);
        expect(policies.length).toBe(method === null ? 0 : weights.length);
        for (const weight of weights) {
          expect(weight.config?.typeName).toBe(weightOption);
          expect(weight.config?.fields).toContainEqual(
            expect.objectContaining({
              key: "share_generator_flag",
              value: shareGenerator,
            }),
          );
          expect(weight.config?.fields).toContainEqual(
            expect.objectContaining({
              key: "normalization_config",
              value: method === null ? null : "WeightNormalizationConfig",
            }),
          );
          if (weightOption === modulatedLowRankConfig) {
            const generation = Object.fromEntries(
              (weight.config?.fields ?? []).map((field) => [field.key, field.value]),
            );
            expect(generation).toMatchObject({
              factor_source: factorSource ?? "GENERATED",
              coefficient_model_config: "LayerStackConfig",
            });
            expect(graph.nodes).toContainEqual(
              expect.objectContaining({ path: `${weight.path}.coefficient_model` }),
            );
          }
        }
        for (const policy of policies) {
          const options = Object.fromEntries(
            policy.config!.fields.map((field) => [field.key, field.value]),
          );
          expect(options).toMatchObject({
            generator_depth: 3,
            normalization_option: method,
            normalization_position_option: position,
            normalization_learnable_scale_flag: learnable,
          });
        }
        if (weightOption === broadcastSumConfig) {
          const snapshot = await createConfigSnapshot(
            {
              ...identity,
              name: shareGenerator ? "shared broadcast sum" : "dual broadcast sum",
              preset: "baseline",
              overrides,
            },
            createMutationRequestOptions(),
          );
          expect(snapshot.overrides.WEIGHT_SHARE_GENERATOR_FLAG).toBe(
            shareGenerator ? "true" : undefined,
          );
          const restored = await inspectModel({
            ...identity,
            preset: "baseline",
            dataset: "Mnist",
            overrides: snapshot.overrides,
          });
          expect(restored).toEqual(graph);
        }
      }
    }, 120_000);

    it("reports unsupported normalization combinations as actionable errors", async () => {
      await setWorkbenchApiBaseUrl(alpha.baseUrl);
      await setSessionAuthToken(TOKEN);
      observeWorkbenchAuthMode("bearer");
      await fetchModels();
      const cases = [
        ["LayeredWeightedBankDynamicWeightConfig", "SOFTSIGN", "AFTER_OUTER_PRODUCT", false, "does not support"],
        ["SoftWeightedBankDynamicWeightConfig", "SOFTSIGN", "AFTER_OUTER_PRODUCT", false, "does not support"],
        ["MatrixWeightsMixtureConfig", "SOFTSIGN", "AFTER_OUTER_PRODUCT", false, "does not support"],
        ["BroadcastSumDynamicWeightConfig", null, "DISABLED", false, "requires normalization_config"],
        ["OuterProductDynamicWeightConfig", "DISABLED", "AFTER_OUTER_PRODUCT", false, "WEIGHT_NORMALIZATION_OPTION"],
        ["OuterProductDynamicWeightConfig", "SOFTSIGN", "AFTER_DEPTH_SUM", true, "must be False for AFTER_DEPTH_SUM"],
      ] as const;
      for (const [variant, method, position, learnable, detail] of cases) {
        const error = await captureError(() => inspectModel({
          modelType: "linears",
          model: "linear_adaptive",
          preset: "baseline",
          dataset: "Mnist",
          overrides: {
            HIDDEN_DIM: "4",
            STACK_NUM_LAYERS: "1",
            WEIGHT_OPTION_FLAG: "true",
            WEIGHT_OPTION: variant,
            WEIGHT_NORMALIZATION_OPTION: method ?? "",
            WEIGHT_NORMALIZATION_POSITION_OPTION: position,
            WEIGHT_NORMALIZATION_LEARNABLE_SCALE_FLAG: String(learnable),
          },
        }));
        expect(error).toMatchObject({
          status: 400,
          method: "POST",
          path: "/inspect",
          detail: expect.stringContaining(detail),
        });
      }
    }, 120_000);
  },
);
