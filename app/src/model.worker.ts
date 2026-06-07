/// <reference lib="webworker" />

import {
  InterruptableStoppingCriteria,
  TextStreamer,
  env,
  pipeline,
} from "@huggingface/transformers";

/** ONNX build of google/gemma-3-1b-it for Transformers.js in the browser. */
export const GEMMA_MODEL_ID = "onnx-community/gemma-3-1b-it-ONNX";

type TextGenerationPipeline = Awaited<ReturnType<typeof pipeline<"text-generation">>>;

type InferenceBackend = "auto" | "webgpu" | "wasm";

type LoadMessage = {
  type: "load";
  modelId: string;
  dtype: "q4" | "q8" | "fp16" | "fp32";
};

export type WorkerImagePayload = {
  bytes: ArrayBuffer;
  mime: string;
};

export type ChatTurn = {
  role: "user" | "assistant";
  content: string;
  images?: WorkerImagePayload[];
};

type GenerateMessage = {
  type: "generate";
  modelId: string;
  prompt: string;
  systemPrompt: string;
  history: ChatTurn[];
  images: WorkerImagePayload[];
  maxNewTokens: number;
  temperature: number;
  repetitionPenalty: number;
  topP: number;
  topK: number;
  thinkingMode: boolean;
  webContext: string;
};

type ClearRuntimeCacheMessage = {
  type: "clear_runtime_cache";
};

type AbortMessage = {
  type: "abort";
};

type ConfigureHubMessage = {
  type: "configure_hub";
  remoteHost: string;
};

type ConfigureInferenceMessage = {
  type: "configure_inference";
  backend: InferenceBackend;
};

type WorkerInput =
  | ConfigureHubMessage
  | ConfigureInferenceMessage
  | LoadMessage
  | GenerateMessage
  | ClearRuntimeCacheMessage
  | AbortMessage;

type ModelSlot = {
  generator: TextGenerationPipeline | null;
  modelId: string;
  device: string;
};

const chatSlot: ModelSlot = { generator: null, modelId: "", device: "unknown" };

const clearModelSlots = () => {
  chatSlot.generator = null;
  chatSlot.modelId = "";
  chatSlot.device = "unknown";
};

type CachedModel = {
  generator: TextGenerationPipeline;
  device: "webgpu" | "wasm";
};

const modelCache = new Map<string, CachedModel>();
let busy = false;
let abortRequested = false;
let activeInterrupt: InterruptableStoppingCriteria | null = null;
let inferenceBackend: InferenceBackend = "auto";

let webGpuAdapterProbe: boolean | null = null;
let modelLoadInFlight = false;

const MOBILE_UA_RE = /Android|iPhone|iPad|iPod|Mobile|webOS|BlackBerry|IEMobile|Opera Mini/i;

const isLikelyMobileDevice = (): boolean => {
  const ua = (self.navigator?.userAgent ?? "").toString();
  return MOBILE_UA_RE.test(ua);
};

/** WebGPU on many phones exposes an adapter but lacks GatherBlockQuantized for q4 Gemma. */
const isUnsupportedWebGpuKernelError = (err: unknown): boolean => {
  const raw = err instanceof Error ? err.message : String(err);
  const lower = raw.toLowerCase();
  return (
    lower.includes("gatherblockquantized") ||
    lower.includes("could not find an implementation") ||
    lower.includes("error_code: 9")
  );
};

const resetWebGpuProbe = () => {
  webGpuAdapterProbe = null;
};

const hasRunnableWebGpuAdapter = async (): Promise<boolean> => {
  if (webGpuAdapterProbe !== null) return webGpuAdapterProbe;
  try {
    const g = (
      self as unknown as {
        navigator?: { gpu?: { requestAdapter?: (opts?: object) => Promise<unknown | null> } };
      }
    ).navigator?.gpu;
    if (!g?.requestAdapter) {
      webGpuAdapterProbe = false;
      return false;
    }
    const adapter = await g.requestAdapter({ powerPreference: "low-power" });
    webGpuAdapterProbe = adapter != null;
    return webGpuAdapterProbe;
  } catch {
    webGpuAdapterProbe = false;
    return false;
  }
};

env.allowLocalModels = false;
env.useBrowserCache = true;

const DEFAULT_REMOTE_HOST = "https://huggingface.co/";
const PUBLIC_FALLBACK_MIRROR = "https://hf-mirror.com";

const normalizedRemoteHost = (): string => {
  const t = (env.remoteHost ?? "").trim();
  if (t === "") return DEFAULT_REMOTE_HOST;
  return t.endsWith("/") ? t : `${t}/`;
};

const isUsingOfficialHubOnly = () => normalizedRemoteHost() === DEFAULT_REMOTE_HOST;

const isLikelyHubNetworkFailure = (err: unknown): boolean => {
  const raw = err instanceof Error ? err.message : String(err);
  const lower = raw.toLowerCase();
  return (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("load failed") ||
    lower.includes("network request failed")
  );
};

const formatHubLoadError = (err: unknown): string => {
  const raw = err instanceof Error ? err.message : String(err);
  const lower = raw.toLowerCase();
  if (
    lower.includes("failed to fetch") ||
    lower.includes("networkerror") ||
    lower.includes("load failed") ||
    lower.includes("network request failed")
  ) {
    const mirrorHint = isUsingOfficialHubOnly()
      ? " Try Settings → HF mirror (e.g. https://hf-mirror.com), Clear cache, Start again."
      : " Official hub and/or your mirror may be blocked — try VPN, another network, or a different mirror.";
    return `${raw} — Cannot reach the model host (firewall, ISP, block, or offline).${mirrorHint}`;
  }
  return raw;
};

const applyHubRemoteHost = (remoteHost: string) => {
  const trimmed = remoteHost.trim();
  const next = trimmed === "" ? DEFAULT_REMOTE_HOST : trimmed.endsWith("/") ? trimmed : `${trimmed}/`;
  if (env.remoteHost === next) return;
  env.remoteHost = next;
  modelCache.clear();
  clearModelSlots();
};

const post = (msg: unknown) => {
  self.postMessage(msg);
};

let lastWorkerErrorPostedAt = 0;
const postLoadFailureOnce = (err: unknown) => {
  const now = Date.now();
  if (now - lastWorkerErrorPostedAt < 900) return;
  lastWorkerErrorPostedAt = now;
  post({ type: "error", error: formatHubLoadError(err) });
};

self.onunhandledrejection = (ev: PromiseRejectionEvent) => {
  if (modelLoadInFlight && isUnsupportedWebGpuKernelError(ev.reason)) {
    console.warn("[GROVEE LIGHT worker] WebGPU q4 op missing — WASM fallback expected:", ev.reason);
    try {
      ev.preventDefault();
    } catch {
      /* ignore */
    }
    return;
  }
  console.error("[GROVEE LIGHT worker] unhandledrejection:", ev.reason);
  try {
    ev.preventDefault();
  } catch {
    /* ignore */
  }
  busy = false;
  postLoadFailureOnce(ev.reason);
};

const clampProgress = (value: number) => {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
};

const shortFileName = (path: string) => {
  const t = path.trim();
  if (!t) return "";
  const parts = t.split(/[/\\]/);
  return parts[parts.length - 1] ?? t;
};

type HfProgress = {
  status?: string;
  progress?: number;
  loaded?: number;
  total?: number;
  file?: string;
  name?: string;
  files?: Record<string, { loaded: number; total: number }>;
};

/** Gemma 3 1B q4 text pack — ~0.9 GB. */
const GEMMA_Q4_TEXT_PACK_BYTES = 950_000_000;

const pickActiveDownloadFile = (
  files: Record<string, { loaded: number; total: number }> | undefined,
): string => {
  if (!files) return "";
  for (const [path, st] of Object.entries(files)) {
    if (st.total > 0 && st.loaded < st.total * 0.995) return path;
  }
  return "";
};

const createDownloadProgressBridge = (startedAt: number) => {
  let overallLoaded = 0;
  let overallTotal = 0;
  let overallPct = 0;
  let activeFile = "";
  let speedEma = 0;
  let speedLastLoaded = 0;
  let speedLastTs = startedAt;

  const emitOverall = () => {
    const label = shortFileName(activeFile);
    post({
      type: "progress",
      text: label ? `מוריד: ${label}` : "מוריד מודל…",
      progress: overallPct,
      phase: "download",
      loaded: overallLoaded,
      total: overallTotal,
      speedBps: Math.round(speedEma),
      detail: "",
      file: activeFile,
    });
  };

  const updateSpeed = (loaded: number) => {
    const now = Date.now();
    const dt = Math.max(0.25, (now - speedLastTs) / 1000);
    if (loaded > speedLastLoaded) {
      const instant = (loaded - speedLastLoaded) / dt;
      speedEma = speedEma > 0 ? speedEma * 0.75 + instant * 0.25 : instant;
      speedLastLoaded = loaded;
      speedLastTs = now;
    }
  };

  return (progressData: HfProgress) => {
    const status = progressData.status ?? "";

    if (status === "progress_total") {
      const loaded = typeof progressData.loaded === "number" ? progressData.loaded : 0;
      const total = typeof progressData.total === "number" ? progressData.total : 0;
      if (loaded <= 0 && total <= 0) return;

      overallLoaded = Math.max(overallLoaded, loaded);
      overallTotal = Math.max(overallTotal, total || GEMMA_Q4_TEXT_PACK_BYTES);
      const pct =
        typeof progressData.progress === "number" && progressData.progress > 0
          ? progressData.progress
          : overallTotal > 0
            ? (overallLoaded / overallTotal) * 100
            : 0;
      overallPct = Math.max(overallPct, clampProgress(pct));

      const fromMap = pickActiveDownloadFile(progressData.files);
      if (fromMap) activeFile = fromMap;

      updateSpeed(overallLoaded);
      emitOverall();
      return;
    }

    if (status === "progress" && progressData.file) {
      activeFile = progressData.file;
      const loaded = typeof progressData.loaded === "number" ? progressData.loaded : 0;
      const total = typeof progressData.total === "number" ? progressData.total : 0;
      if (overallTotal <= 0 && (loaded > 0 || total > 0)) {
        overallLoaded = Math.max(overallLoaded, loaded);
        overallTotal = Math.max(overallTotal, total);
        if (overallTotal > 0) {
          overallPct = Math.max(overallPct, clampProgress((overallLoaded / overallTotal) * 100));
        }
        updateSpeed(overallLoaded);
        emitOverall();
      }
    }
  };
};

const loadWithDevice = async (
  modelId: string,
  dtype: LoadMessage["dtype"],
  device: "webgpu" | "wasm",
) => {
  const runLoad = async () => {
    post({ type: "status", text: `Loading ${modelId} (text) on ${device}...` });
    const startedAt = Date.now();
    const onProgress = createDownloadProgressBridge(startedAt);

    const generator = await pipeline("text-generation", modelId, {
      device,
      dtype,
      progress_callback: onProgress,
    });

    post({
      type: "progress",
      text: "מאתחל מודל (ONNX / WebGPU)…",
      progress: 100,
      phase: "init",
      loaded: 0,
      total: 0,
      detail: "הקבצים הורדו — טוען לזיכרון",
      file: "",
    });

    return { generator };
  };

  try {
    return await runLoad();
  } catch (e) {
    if (isLikelyHubNetworkFailure(e) && isUsingOfficialHubOnly()) {
      post({
        type: "status",
        text: `Cannot reach huggingface.co — retrying once via ${PUBLIC_FALLBACK_MIRROR} …`,
      });
      applyHubRemoteHost(PUBLIC_FALLBACK_MIRROR);
      return await runLoad();
    }
    throw e;
  }
};

const loadTextModel = async (modelId: string, dtype: LoadMessage["dtype"]) => {
  if (modelId !== GEMMA_MODEL_ID) {
    throw new Error(`Only ${GEMMA_MODEL_ID} is supported.`);
  }

  const pref = inferenceBackend;

  const tryWasm = async () => {
    const loaded = await loadWithDevice(modelId, dtype, "wasm");
    const entry: CachedModel = { ...loaded, device: "wasm" };
    modelCache.set(modelId, entry);
    return entry;
  };

  const tryWebGpu = async () => {
    const loaded = await loadWithDevice(modelId, dtype, "webgpu");
    const entry: CachedModel = { ...loaded, device: "webgpu" };
    modelCache.set(modelId, entry);
    return entry;
  };

  const cached = modelCache.get(modelId);
  if (cached) {
    if (pref === "auto") {
      if (isLikelyMobileDevice() && cached.device === "webgpu") {
        modelCache.delete(modelId);
      } else {
        return cached;
      }
    } else if (pref === "webgpu" && cached.device === "webgpu") {
      return cached;
    } else if (pref === "wasm" && cached.device === "wasm") {
      return cached;
    } else {
      modelCache.delete(modelId);
    }
  }

  if (pref === "wasm") {
    post({ type: "status", text: `Loading ${modelId} on WASM (CPU)…` });
    return await tryWasm();
  }

  const fallbackToWasm = async (reason: "mobile" | "webgpu-missing-op" | "webgpu-error" | "no-adapter") => {
    const statusByReason: Record<typeof reason, string> = {
      mobile: `טלפון/טאבלט — טוען ${modelId} על WASM (מעבד)…`,
      "webgpu-missing-op": `WebGPU בטלפון לא תומך ב-q4 — עובר ל-WASM (מעבד)…`,
      "webgpu-error": `WebGPU error — using WASM (CPU) for ${modelId}.`,
      "no-adapter": `No WebGPU adapter — loading ${modelId} on WASM (CPU).`,
    };
    post({ type: "status", text: statusByReason[reason] });
    return await tryWasm();
  };

  if (pref === "webgpu") {
    if (await hasRunnableWebGpuAdapter()) {
      post({ type: "status", text: `Loading ${modelId} on WebGPU…` });
      try {
        return await tryWebGpu();
      } catch (e) {
        return await fallbackToWasm(isUnsupportedWebGpuKernelError(e) ? "webgpu-missing-op" : "webgpu-error");
      }
    }
    return await fallbackToWasm("no-adapter");
  }

  // Auto: phones must use WASM — mobile WebGPU often lacks GatherBlockQuantized for Gemma q4.
  if (isLikelyMobileDevice()) {
    return await fallbackToWasm("mobile");
  }

  if (await hasRunnableWebGpuAdapter()) {
    try {
      return await tryWebGpu();
    } catch (e) {
      return await fallbackToWasm(isUnsupportedWebGpuKernelError(e) ? "webgpu-missing-op" : "webgpu-error");
    }
  }

  return await fallbackToWasm("no-adapter");
};

type ChatMsg = { role: string; content: string };

const THINKING_SYSTEM_ADDON =
  "Think briefly in the user's language before answering, then give a clear final reply. Do not expose raw planning labels.";

const buildMessages = (message: GenerateMessage): ChatMsg[] => {
  const messages: ChatMsg[] = [];

  let system = message.systemPrompt.trim();
  if (message.thinkingMode) {
    system = system ? `${system}\n\n${THINKING_SYSTEM_ADDON}` : THINKING_SYSTEM_ADDON;
  }
  if (message.webContext?.trim()) {
    system = system
      ? `${system}\n\nWeb context:\n${message.webContext.trim()}`
      : `Web context:\n${message.webContext.trim()}`;
  }
  if (system) messages.push({ role: "system", content: system });

  for (const turn of message.history) {
    if (turn.role === "user") {
      messages.push({ role: "user", content: turn.content });
    } else if (turn.role === "assistant") {
      // Gemma 3 chat template expects "model", not "assistant".
      messages.push({ role: "model", content: turn.content });
    }
  }

  messages.push({ role: "user", content: message.prompt });
  return messages;
};

self.onmessage = async (event: MessageEvent<WorkerInput>) => {
  const message = event.data;

  try {
    if (message.type === "configure_hub") {
      applyHubRemoteHost(message.remoteHost);
      return;
    }

    if (message.type === "configure_inference") {
      const next = message.backend;
      if (next !== inferenceBackend) {
        inferenceBackend = next;
        resetWebGpuProbe();
        modelCache.clear();
        clearModelSlots();
      }
      return;
    }

    if (message.type === "load") {
      if (busy) {
        post({ type: "error", error: "Generation in progress. Please wait." });
        return;
      }

      if (chatSlot.generator && message.modelId === chatSlot.modelId) {
        post({ type: "loaded", modelId: chatSlot.modelId, device: chatSlot.device });
        return;
      }
      modelLoadInFlight = true;
      try {
        const loaded = await loadTextModel(message.modelId, message.dtype);
        chatSlot.generator = loaded.generator;
        chatSlot.device = loaded.device;
        chatSlot.modelId = message.modelId;
        post({ type: "loaded", modelId: chatSlot.modelId, device: chatSlot.device });
      } finally {
        modelLoadInFlight = false;
      }
      return;
    }

    if (message.type === "clear_runtime_cache") {
      clearModelSlots();
      modelCache.clear();
      busy = false;
      abortRequested = false;
      activeInterrupt = null;
      post({ type: "status", text: "Runtime model cache cleared." });
      return;
    }

    if (message.type === "abort") {
      abortRequested = true;
      activeInterrupt?.interrupt();
      return;
    }

    if (message.type === "generate") {
      if (busy) {
        post({ type: "error", error: "Generation already in progress." });
        return;
      }

      if (message.modelId !== GEMMA_MODEL_ID) {
        post({ type: "error", error: `Only ${GEMMA_MODEL_ID} is supported.` });
        return;
      }

      if (message.images.length > 0) {
        post({
          type: "error",
          error: "GROVEE LIGHT supports text only. Gemma 3 1B has no vision — remove attached images.",
        });
        return;
      }

      if (!chatSlot.generator || chatSlot.modelId !== message.modelId) {
        const switched = await loadTextModel(message.modelId, "q4");
        chatSlot.generator = switched.generator;
        chatSlot.modelId = message.modelId;
        chatSlot.device = switched.device;
      }

      const generator = chatSlot.generator;
      if (!generator) {
        post({ type: "error", error: "Model is not loaded yet." });
        return;
      }

      busy = true;
      abortRequested = false;
      const interrupt = new InterruptableStoppingCriteria();
      activeInterrupt = interrupt;

      post({ type: "status", text: "Generating…" });

      const messages = buildMessages(message);
      const tokenizer = generator.tokenizer as { decode?: (ids: number[], opts?: object) => string };
      const streamer = new TextStreamer(tokenizer as never, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (text: string) => {
          post({ type: "token", text });
        },
      });

      const temperature = message.temperature;
      const doSample = temperature > 0.01;
      await generator(messages, {
        max_new_tokens: message.maxNewTokens,
        temperature,
        do_sample: doSample,
        repetition_penalty: message.repetitionPenalty,
        top_p: message.topP,
        ...(doSample && message.topK > 0 ? { top_k: message.topK } : {}),
        streamer,
        stopping_criteria: interrupt,
      });

      post({ type: interrupt.interrupted || abortRequested ? "aborted" : "done" });
      busy = false;
      activeInterrupt = null;
      return;
    }
  } catch (error) {
    busy = false;
    activeInterrupt = null;
    postLoadFailureOnce(error);
  }
};
