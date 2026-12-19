import { Model, Plugin, Provider } from "@opencode/plugin";

const LMS_OPENAI_BASE_URL = "http://127.0.0.1:1234/v1";
const LMS_LMSAPI_BASE_URL = "http://127.0.0.1:1234/api/v1";
const TIMEOUT_MS = 6000;
const OPENAI_COMPAT_PACKAGE = "@opencode/ai/providers/openai-compatible";
const SERVICE = "lmstudio-sync";

// LM Studio /api/v1/models response shape (native)
interface NativeLMSModel {
  key?: string;
  type?: string;
  publisher?: string;
  display_name?: string;
  architecture?: string | null;
  quantization?: { name?: string; bits_per_weight?: number } | string | null;
  params_string?: string | null;
  size_bytes?: number;
  loaded_instances?: number[];
  max_context_length?: number;
  format?: string;
  capabilities?: {
    vision?: boolean;
    trained_for_tool_use?: boolean;
    reasoning?: { allowed_options: string[]; default: string } | boolean;
  };
  description?: string;
}

// LM Studio /v1/models response shape (OpenAI-compatible)
interface OpenAILMSModel {
  id: string;
  type: string;
  object: string;
  publisher?: string;
  capabilities?: {
    vision?: boolean;
    trained_for_tool_use?: boolean;
    reasoning?: { allowed_options: string[]; default: string } | boolean;
  };
  max_context_length?: number;
}

interface LMSModelsResponse {
  models?: NativeLMSModel[]; // native /api/v1/models
  data?: OpenAILMSModel[]; // OpenAI-compatible /v1/models
}

const ARCH_FAMILIES: Array<[RegExp, string]> = [
  [/^qwen/i, "Qwen"],
  [/^(codellama|llama)/i, "Llama"],
  [/^(mixtral|ministral|mistral|devstral)/i, "Mistral"],
  [/^deepseek/i, "DeepSeek"],
  [/^gemma/i, "Gemma"],
  [/^phi/i, "Phi"],
  [/^gpt[-_]?oss/i, "GPT-OSS"],
  [/^gpt/i, "GPT"],
  [/^(falcon)/i, "Falcon"],
  [/^stablelm/i, "StableLM"],
  [/^starcoder/i, "Starcoder"],
  [/^(command|cohere)/i, "Command R"],
  [/^mpt/i, "MPT"],
  [/^rwkv/i, "RWKV"],
  [/^jais/i, "Jais"],
  [/^granite/i, "Granite"],
  [/^olmo/i, "OLMo"],
  [/^baichuan/i, "Baichuan"],
  [/^xverse/i, "XVERSE"],
  [/^yi\b/i, "Yi"],
];

function architectureFamily(arch?: string | null): string | undefined {
  if (!arch) return undefined;
  for (const [re, label] of ARCH_FAMILIES) if (re.test(arch)) return label;
  const head = arch
    .toLowerCase()
    .split(/[^a-z0-9]+/)[0]
    .replace(/\d+$/g, "");
  return head ? head[0].toUpperCase() + head.slice(1) : undefined;
}

function normalizeQuant(raw: string): string {
  if (!raw) return "";
  return raw.toUpperCase().replace(/[^A-Z0-9]/g, "");
}

function quantFromName(text: string): string | undefined {
  const tokens = text.split(/[\s_\-./]+/).filter(Boolean);
  for (let i = 0; i < tokens.length; i++) {
    if (!/^q\d{1,2}$/i.test(tokens[i])) continue;
    let q = tokens[i].toUpperCase();
    for (let j = i + 1; j < tokens.length && j <= i + 4; j++) {
      const t = tokens[j];
      if (/^[a-z0-9]{1,2}$/i.test(t)) q += t.toUpperCase();
      else break;
    }
    return q;
  }
  const m = text.match(/(?:^|[/@.\-_])(q\d{1,2}(?:[_\-][a-z0-9]+){0,3})/i);
  if (m) return normalizeQuant(m[1]);
  return undefined;
}

function quantForModel(m: NativeLMSModel): string {
  const q = m.quantization;
  if (typeof q === "string" && q.trim()) return normalizeQuant(q.trim());
  if (q && typeof q === "object" && q.name) return normalizeQuant(q.name);
  // fallback: parse from display_name or key
  const nameSrc = m.display_name || m.key || "";
  return quantFromName(nameSrc) ?? "";
}

function paramsFromModel(m: NativeLMSModel): string {
  if (m.params_string) {
    // strip trailing .0 before B/M: "4.0B" → "4B", keep "1.5B"/"7.1B"
    return m.params_string.replace(/\.0(?=[BM])\b/gi, "");
  }
  const src = (m.display_name || m.key || "").toLowerCase();
  const match = src.match(/\d+(?:\.\d+)?[bm](?:-?\s*a\d+[bm])?/);
  return match ? match[0].toUpperCase().replace(/\.0(?=[BM])/, "") : "";
}

function sizeInGB(sizeBytes: number): string {
  if (!sizeBytes) return "";
  const g = (sizeBytes / 1073741824).toFixed(1);
  return `${g}GB`;
}

function isUncensored(text: string): boolean {
  return /uncens|ablit|no[- ]?censor/i.test(text);
}

// Build a friendly display name from model metadata.
// Format order (optional slots omitted when unknown):
//   [Uncensored] [ParamsNum] [Vision] [Quant] [SizeGB] [Architecture] [Maintainer] [ModelName]
function buildFriendlyName(m: NativeLMSModel): string {
  const raw = m.display_name || m.key || "";
  const tokens = raw.split(/[\s_\-]+/).filter(Boolean);

  // slots to fill (each is a tuple of [label, shouldInclude])
  const slots: Array<{ label: string; include: boolean }> = [];

  // 1. Uncensored
  if (isUncensored(m.key || "")) {
    slots.push({ label: "Uncensored", include: true });
  }

  // 2. Params
  const params = paramsFromModel(m);
  if (params) {
    slots.push({ label: params, include: true });
  }

  // 3. Vision
  if (m.capabilities?.vision === true) {
    slots.push({ label: "Vision", include: true });
  }

  // 4. Quantization
  const quant = quantForModel(m);
  if (quant) {
    slots.push({ label: quant, include: true });
  }

  // 5. Size
  const size = sizeInGB(m.size_bytes ?? 0);
  if (size) {
    slots.push({ label: size, include: true });
  }

  // 6. Architecture family
  const arch = architectureFamily(m.architecture);
  if (arch) {
    slots.push({ label: arch, include: true });
  }

  // 7. Maintainer / publisher
  const pub = m.publisher || "";
  if (pub) {
    slots.push({ label: pub, include: true });
  }

  // Build removal set from filled slots so we strip matching tokens from display_name
  const normToken = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
  const removeTokens = new Set<string>();
  for (const { label, include } of slots) {
    if (!include) continue;
    // For uncensored — strip known tokens from display name
    if (label === "Uncensored") {
      ["uncensored", "abliterated"].forEach((t) =>
        removeTokens.add(normToken(t)),
      );
    } else if (label === "Vision") {
      removeTokens.add(normToken("vision"));
    } else if (label === params) {
      // split params on non-alnum to get pieces: "35B-A3B" → ["35b","a3b"]
      params
        .replace(/\.0(?=[BM])\b/gi, "")
        .split(/[^a-z0-9]+/)
        .forEach((t) => {
          if (t) removeTokens.add(normToken(t));
        });
    } else if (label === quant) {
      // split raw quant on non-alnum: "Q6_K_P" → ["q6","k","p"]
      const rawQuant =
        m.quantization && typeof m.quantization === "object"
          ? (m.quantization as any).name || ""
          : String(m.quantization || "");
      if (!rawQuant) {
        // parsed from name — we already have the tokens in slots, extract original pieces
        const qMatch = raw
          .toLowerCase()
          .match(/q\d{1,2}[_\- ]?[a-z0-9 ]{0,6}/i);
        if (qMatch)
          qMatch[0]
            .replace(/[^a-z0-9]+/g, " ")
            .split(/\s+/)
            .forEach((t) => {
              if (/^[a-z0-9]{1,4}$/i.test(t)) removeTokens.add(normToken(t));
            });
      } else {
        rawQuant
          .replace(/[_\-]/g, " ")
          .split(/\s+/)
          .forEach((t: string) => {
            if (t) removeTokens.add(normToken(t));
          });
      }
    } else if (label === size) {
      // strip "29.3gb" etc from display name if present
      const numPart = label.replace(/GB$/i, "");
      removeTokens.add(normToken(numPart + "gb"));
    } else if (label === arch) {
      removeTokens.add(normToken(arch.toLowerCase()));
    } else {
      // maintainer — strip publisher token from display name
      removeTokens.add(normToken(label));
    }
  }

  // Strip matching tokens from raw to get the "Model Name" slot
  const kept = tokens.filter((t) => !removeTokens.has(normToken(t)));
  let modelName = kept.join(" ");

  // If model name is empty after stripping, fall back to a cleaned version of display_name or key
  if (!modelName) {
    const bare = raw.includes("/") ? raw.split("/").pop()! : raw;
    modelName =
      bare
        .replace(/[-_.]/g, " ")
        .replace(/\b(\d+)b\b/gi, "$1B")
        .trim() || raw;
  }

  // Assemble final name in order, only including slots that have content
  const parts: string[] = [];
  if (slots[0]?.include && slots[0].label === "Uncensored")
    parts.push("Uncensored");
  if (params) parts.push(params);
  if (m.capabilities?.vision === true) parts.push("Vision");
  if (quant) parts.push(quant);
  if (size) parts.push(size);
  if (arch) parts.push(arch);
  if (pub) parts.push(pub);
  parts.push(modelName);

  return parts.join(" ");
}

function log(level: "info" | "warn" | "error", message: string) {
  const line = `[${SERVICE}] ${message}`;
  if (level === "warn") console.warn(line);
  else if (level === "error") console.error(line);
  else console.log(line);
}

// A model discovered in LM Studio, normalized before it enters the registry.
interface SyncedModel {
  id: string;
  name: string;
  contextLength?: number;
  vision: boolean;
  reasoning: boolean;
}

// Result of probing one LM Studio endpoint.
interface SyncResult {
  providerID: string;
  origin: string;
  openaiBase: string;
  models: SyncedModel[];
}

// Loose read of the per-provider settings record. Provider settings accept
// arbitrary JSON keys in addition to the typed runtime controls.
type ProviderSettings = {
  isLMStudio?: boolean;
  baseURL?: string;
  apiKey?: string;
  [key: string]: unknown;
};

// Fetch LM Studio's model lists with a timeout; undefined means "unreachable".
async function fetchModels(
  url: string,
  headers: Record<string, string>,
): Promise<LMSModelsResponse | undefined> {
  try {
    const res = await fetch(url, {
      headers,
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (res.ok) return (await res.json()) as LMSModelsResponse;
  } catch {
    /* fall through: endpoint unavailable */
  }
  return undefined;
}

// Derive { origin, openaiBase } the same way V1 did:
// - an explicit baseURL wins, otherwise the default LM Studio port is used
// - native /api/v1 endpoints are normalized to their OpenAI-compatible /v1
// - missing /v1 suffixes are appended, trailing slashes removed
function deriveBases(rawBase: string | undefined): {
  origin: string;
  openaiBase: string;
} {
  let base: string;
  if (rawBase) {
    base = rawBase;
  } else {
    const apiMatch = LMS_LMSAPI_BASE_URL.match(
      /^(https?:\/\/[^/]+)(\/api\/v1)?$/,
    );
    base = apiMatch ? `${apiMatch[1]}/v1` : LMS_OPENAI_BASE_URL;
  }

  const origin = new URL(base).origin;

  const openaiBase = (() => {
    const u = new URL(base);
    const path = u.pathname.replace(/\/+$/, "");
    if (path === "" || path === "/api/v1") return `${u.origin}/v1`;
    if (!path.endsWith("/v1")) return base.replace(/\/+$/, "");
    return base.replace(/\/+$/, "");
  })();

  return { origin, openaiBase };
}

function toSyncedModel(
  id: string,
  openai: OpenAILMSModel | undefined,
  native: NativeLMSModel | undefined,
): SyncedModel {
  const m = native ?? (openai as unknown as NativeLMSModel) ?? { key: id };
  const vision =
    openai?.capabilities?.vision === true ||
    native?.capabilities?.vision === true;
  const r = openai?.capabilities?.reasoning ?? native?.capabilities?.reasoning;
  const reasoning = r === true || (typeof r === "object" && r !== null);
  const entry: SyncedModel = {
    id,
    name: buildFriendlyName(m),
    vision,
    reasoning,
  };
  const contextLength =
    openai?.max_context_length ?? native?.max_context_length;
  if (contextLength) entry.contextLength = contextLength;
  return entry;
}

// Probe one LM Studio endpoint and build the merged model list.
async function syncProvider(
  providerID: string,
  settings: ProviderSettings | undefined,
): Promise<SyncResult | { error: string }> {
  let bases: { origin: string; openaiBase: string };
  try {
    bases = deriveBases(settings?.baseURL);
  } catch {
    return {
      error: `Provider "${providerID}" baseURL "${settings?.baseURL}" is not a valid URL — skipping`,
    };
  }

  const bearerAuth = settings?.apiKey || process.env.LMSTUDIO_API_KEY;
  const authHeader: Record<string, string> = bearerAuth
    ? { Authorization: `Bearer ${bearerAuth}` }
    : {};

  // a. Fetch native metadata for rich info (display_name, quant, architecture, …)
  const nativeJson = await fetchModels(
    `${bases.origin}/api/v1/models`,
    authHeader,
  );
  const nativeModels = nativeJson?.models || [];

  // b. Fetch the OpenAI-compatible model list for canonical IDs + capabilities
  const openaiJson = await fetchModels(
    `${bases.openaiBase}/models`,
    authHeader,
  );
  const openaiModels = openaiJson?.data || [];

  // c. Merge native metadata onto OpenAI entries by matching ID ↔ key
  const nativeMap = new Map<string, NativeLMSModel>();
  for (const m of nativeModels) {
    if (m.key) nativeMap.set(m.key.toLowerCase(), m);
  }

  const models: SyncedModel[] = [];
  if (openaiModels.length > 0) {
    for (const m of openaiModels) {
      // Only include non-embedding models as chat-capable
      if (m.type === "embedding") continue;
      const native = nativeMap.get(m.id.toLowerCase());
      models.push(toSyncedModel(m.id, m, native));
    }
  } else {
    // Only the native API is available — use key as ID, names from native metadata
    for (const m of nativeModels) {
      const id = m.key || "";
      if (!id || m.type === "embedding") continue;
      models.push(toSyncedModel(id, undefined, m));
    }
  }

  return { providerID, ...bases, models };
}

// Convert a discovered model into a registry Model.Info.
function toModelInfo(providerID: string, m: SyncedModel): Model.Info {
  const base = Model.Info.default(
    Provider.ID.make(providerID),
    Model.ID.make(m.id),
  );
  const model: any = { ...base };
  model.name = m.name;
  if (m.contextLength) {
    model.limit = { ...base.limit, context: m.contextLength };
  }
  // models.dev-style media capabilities: vision → image input, reasoning → reasoning output
  model.capabilities = {
    ...base.capabilities,
    input: m.vision ? ["text", "image"] : ["text"],
    output: m.reasoning ? ["text", "reasoning"] : ["text"],
  };
  return model as Model.Info;
}

export default Plugin.define({
  id: SERVICE,
  async setup(ctx) {
    // ── 1. Find providers flagged with settings.isLMStudio ───────────────────
    // Registry reads reflect every registration so far, so config-defined
    // providers are visible here.
    const listed = await ctx.provider.list();
    const flagged = listed.data.filter(
      (p) => (p.settings as ProviderSettings | undefined)?.isLMStudio === true,
    );

    if (flagged.length === 0) {
      log(
        "info",
        "No providers with settings.isLMStudio=true found — nothing to sync",
      );
      return;
    }

    // ── 2. Probe every flagged LM Studio endpoint (async, before transforms).
    // Transform callbacks must stay synchronous and replayable, so all network
    // work happens here and only plain data is captured below.
    const synced = new Map<string, SyncResult>();
    for (const p of flagged) {
      const result = await syncProvider(
        p.id,
        p.settings as ProviderSettings | undefined,
      );
      if ("error" in result) {
        log("warn", result.error);
        continue;
      }
      synced.set(result.providerID, result);
      log(
        result.models.length > 0 ? "info" : "warn",
        `Provider "${result.providerID}" synced ${result.models.length} model(s) from LM Studio at ${result.origin}`,
      );
    }

    // ── 3. Register one synchronous provider transform that merges discovered
    // models into the flagged providers without overwriting existing entries.
    const added: Record<string, number> = {};
    await ctx.provider.transform((editor) => {
      for (const [providerID, result] of synced) {
        const record = editor.get(providerID);
        if (!record) continue;
        // Re-check the flag: config may have changed since setup fetched.
        const settings = record.provider.settings as
          | ProviderSettings
          | undefined;
        if (settings?.isLMStudio !== true) continue;

        // Never overwrite manually configured model entries.
        const existing = record.models;
        const fresh = result.models.filter((m) => !existing.has(m.id));

        // Point the provider at the OpenAI-compatible endpoint (V1 did this
        // unconditionally; the derived value is a no-op when already correct).
        editor.update(providerID, (provider) => {
          provider.settings ??= {};
          provider.settings.baseURL = result.openaiBase;
          if (!provider.package) {
            provider.package = OPENAI_COMPAT_PACKAGE;
          }
          if (!provider.name) {
            provider.name = `LM Studio (${providerID})`;
          }
        });

        if (fresh.length > 0) {
          const merged = [
            ...existing.values(),
            ...fresh.map((m) => toModelInfo(providerID, m)),
          ];
          editor.models.set(providerID, merged);
        }
        added[providerID] = fresh.length;
      }
    });

    // Force a registry read so the transform has replayed once, then report.
    await ctx.model.list();

    const totalAdded = Object.values(added).reduce((a, b) => a + b, 0);
    log(
      "info",
      `Total: synced ${totalAdded} model(s) across ${flagged.length} LM Studio provider(s)`,
    );
  },
});
