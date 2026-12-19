/**
 * LM Studio Sync — OpenCode V2 plugin
 *
 * Scans providers flagged with `settings.isLMStudio: true`, fetches LM Studio's
 * OpenAI-compatible /v1/models plus native /api/v1/models metadata, and publishes
 * the discovered models into the provider's inventory with friendly names,
 * context lengths, and vision capability. Manually configured models always win.
 *
 * V2 port of the V1 config-hook plugin:
 *   - entrypoint: default export of Plugin.define({ id, setup(ctx) })
 *   - no `config` hook; provider/model edits go through ctx.provider.transform
 *   - fetches happen outside the transform; ctx.provider.reload() replays it
 *   - optional periodic refresh so LM Studio load/unload is picked up live
 *
 * Place at: ~/.config/opencode/plugins/lmstudio-sync.ts (auto-discovered)
 * Requires: "@opencode/plugin": "^2.5.1"
 *
 * Optional plugin entry (only needed to pass options such as refreshMs):
 *   "plugins": [{ "package": "~/.config/opencode/plugins/lmstudio-sync" }]
 *   → in that case move the file to lmstudio-sync/index.ts (configured local
 *     paths must name directories; auto-discovery loads the single .ts file).
 */

import { Model, Plugin } from "@opencode/plugin"

const LMS_OPENAI_BASE_URL = "http://127.0.0.1:51234/v1"
const LMS_LMSAPI_BASE_URL = "http://127.0.0.1:51234/api/v1"
const TIMEOUT_MS = 6000
const DEFAULT_REFRESH_MS = 5 * 60_000

// LM Studio /api/v1/models response shape (native)
interface NativeLMSModel {
  key?:             string
  type?:            string
  publisher?:       string
  display_name?:    string
  architecture?:    string | null
  quantization?:    { name?: string; bits_per_weight?: number } | string | null
  params_string?:   string | null
  size_bytes?:      number
  loaded_instances?: number[]
  max_context_length?: number
  format?:          string
  capabilities?:    { vision?: boolean; trained_for_tool_use?: boolean; reasoning?: { allowed_options: string[]; default: string } | boolean }
  description?:     string
}

// LM Studio /v1/models response shape (OpenAI-compatible)
interface OpenAILMSModel {
  id:   string
  type: string
  object: string
  publisher?: string
  capabilities?: {
    vision?:              boolean
    trained_for_tool_use?: boolean
    reasoning?:           { allowed_options: string[]; default: string } | boolean
  }
  max_context_length?: number
}

interface LMSModelsResponse {
  models?: NativeLMSModel[]   // native /api/v1/models
  data?: OpenAILMSModel[]     // OpenAI-compatible /v1/models
}

// A model ready to publish into a provider's inventory
interface DiscoveredModel {
  id:             string
  name:           string
  contextLength?: number
  vision?:        boolean
  tools?:         boolean
  // V2 Model.Info has no reasoning flag yet (anomalyco/opencode#50279); captured
  // so it can be applied the moment the schema supports it.
  reasoning?:     boolean
}

// Plugin options, read from ctx.options when the plugin has an explicit entry
interface SyncOptions {
  /** Refresh interval in ms. 0 disables periodic refresh (sync once at startup). */
  refreshMs?: number
}

// ── Display-name helpers (unchanged from V1) ───────────────────────────────

// Slugify a raw model ID into a human-readable display name.
// "qwen/qwen3.6-35b-a3b-4bit" → "Qwen3.6 35B A3B 4bit"
export function toDisplayName(modelId: string): string {
  const bare = modelId.includes("/") ? modelId.split("/").pop()! : modelId
  return bare
    .replace(/[-_.]/g, " ")
    .replace(/\b(\d+)b\b/gi, "$1B")
    .replace(/\b(a\d+b)\b/gi, (m) => m.toUpperCase())
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .trim()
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
]

function architectureFamily(arch?: string | null): string | undefined {
  if (!arch) return undefined
  for (const [re, label] of ARCH_FAMILIES) if (re.test(arch)) return label
  const head = arch.toLowerCase().split(/[^a-z0-9]+/)[0].replace(/\d+$/g, "")
  return head ? head[0].toUpperCase() + head.slice(1) : undefined
}

function normalizeQuant(raw: string): string {
  if (!raw) return ""
  return raw.toUpperCase().replace(/[^A-Z0-9]/g, "")
}

function quantFromName(text: string): string | undefined {
  const tokens = text.split(/[\s_\-./]+/).filter(Boolean)
  for (let i = 0; i < tokens.length; i++) {
    if (!/^q\d{1,2}$/i.test(tokens[i])) continue
    let q = tokens[i].toUpperCase()
    for (let j = i + 1; j < tokens.length && j <= i + 4; j++) {
      const t = tokens[j]
      if (/^[a-z0-9]{1,2}$/i.test(t)) q += t.toUpperCase()
      else break
    }
    return q
  }
  const m = text.match(/(?:^|[/@.\-_])(q\d{1,2}(?:[_\-][a-z0-9]+){0,3})/i)
  if (m) return normalizeQuant(m[1])
  return undefined
}

function quantForModel(m: NativeLMSModel): string {
  const q = m.quantization
  if (typeof q === "string" && q.trim()) return normalizeQuant(q.trim())
  if (q && typeof q === "object" && q.name) return normalizeQuant(q.name)
  // fallback: parse from display_name or key
  const nameSrc = m.display_name || m.key || ""
  return quantFromName(nameSrc) ?? ""
}

function paramsFromModel(m: NativeLMSModel): string {
  if (m.params_string) {
    // strip trailing .0 before B/M: "4.0B" → "4B", keep "1.5B"/"7.1B"
    return m.params_string.replace(/\.0(?=[BM])\b/gi, "")
  }
  const src = (m.display_name || m.key || "").toLowerCase()
  const match = src.match(/\d+(?:\.\d+)?[bm](?:-?\s*a\d+[bm])?/)
  return match ? match[0].toUpperCase().replace(/\.0(?=[BM])/, "") : ""
}

function sizeInGB(sizeBytes: number): string {
  if (!sizeBytes) return ""
  const g = (sizeBytes / 1073741824).toFixed(1)
  return `${g}GB`
}

function isUncensored(text: string): boolean {
  return /uncens|ablit|no[- ]?censor/i.test(text)
}

// Build a friendly display name from model metadata.
// Format order (optional slots omitted when unknown):
//   [Uncensored] [ParamsNum] [Vision] [Quant] [SizeGB] [Architecture] [Maintainer] [ModelName]
function buildFriendlyName(m: NativeLMSModel): string {
  const raw = m.display_name || m.key || ""
  const tokens = raw.split(/[\s_\-]+/).filter(Boolean)

  const slots: Array<{ label: string; include: boolean }> = []

  // 1. Uncensored
  if (isUncensored(m.key || "")) {
    slots.push({ label: "Uncensored", include: true })
  }

  // 2. Params
  const params = paramsFromModel(m)
  if (params) {
    slots.push({ label: params, include: true })
  }

  // 3. Vision
  if (m.capabilities?.vision === true) {
    slots.push({ label: "Vision", include: true })
  }

  // 4. Quantization
  const quant = quantForModel(m)
  if (quant) {
    slots.push({ label: quant, include: true })
  }

  // 5. Size
  const size = sizeInGB(m.size_bytes ?? 0)
  if (size) {
    slots.push({ label: size, include: true })
  }

  // 6. Architecture family
  const arch = architectureFamily(m.architecture)
  if (arch) {
    slots.push({ label: arch, include: true })
  }

  // 7. Maintainer / publisher
  const pub = m.publisher || ""
  if (pub) {
    slots.push({ label: pub, include: true })
  }

  // Build removal set from filled slots so we strip matching tokens from display_name
  const normToken = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "")
  const removeTokens = new Set<string>()
  for (const { label, include } of slots) {
    if (!include) continue
    if (label === "Uncensored") {
      ["uncensored", "abliterated"].forEach(t => removeTokens.add(normToken(t)))
    } else if (label === "Vision") {
      removeTokens.add(normToken("vision"))
    } else if (label === params) {
      params.replace(/\.0(?=[BM])\b/gi, "").split(/[^a-z0-9]+/).forEach(t => { if (t) removeTokens.add(normToken(t)) })
    } else if (label === quant) {
      const rawQuant = m.quantization && typeof m.quantization === "object" ? (m.quantization as any).name || "" : String(m.quantization || "")
      if (!rawQuant) {
        const qMatch = raw.toLowerCase().match(/q\d{1,2}[_\- ]?[a-z0-9 ]{0,6}/i)
        if (qMatch) qMatch[0].replace(/[^a-z0-9]+/g, " ").split(/\s+/).forEach(t => { if (/^[a-z0-9]{1,4}$/i.test(t)) removeTokens.add(normToken(t)) })
      } else {
        rawQuant.replace(/[_\-]/g, " ").split(/\s+/).forEach(t => { if (t) removeTokens.add(normToken(t)) })
      }
    } else if (label === size) {
      const numPart = label.replace(/GB$/i, "")
      removeTokens.add(normToken(numPart + "gb"))
    } else if (label === arch) {
      removeTokens.add(normToken(arch.toLowerCase()))
    } else {
      removeTokens.add(normToken(label))
    }
  }

  // Strip matching tokens from raw to get the "Model Name" slot
  const kept = tokens.filter(t => !removeTokens.has(normToken(t)))
  let modelName = kept.join(" ")

  if (!modelName) {
    const bare = raw.includes("/") ? raw.split("/").pop()! : raw
    modelName = bare.replace(/[-_.]/g, " ").replace(/\b(\d+)b\b/gi, "$1B").trim() || raw
  }

  // Assemble final name in order, only including slots that have content
  const parts: string[] = []
  if (slots[0]?.include && slots[0].label === "Uncensored") parts.push("Uncensored")
  if (params) parts.push(params)
  if (m.capabilities?.vision === true) parts.push("Vision")
  if (quant) parts.push(quant)
  if (size) parts.push(size)
  if (arch) parts.push(arch)
  if (pub) parts.push(pub)
  parts.push(modelName)

  return parts.join(" ")
}

// ── URL helpers ─────────────────────────────────────────────────────────────

/** "http://host:1234" from any base URL, or undefined when not a valid URL. */
function resolveOrigin(rawBase: string): string | undefined {
  try { return new URL(rawBase).origin } catch { return undefined }
}

/**
 * Normalize any LM Studio base URL to the OpenAI-compatible chat endpoint.
 * "" or "/api/v1" paths → "{origin}/v1"; other paths are kept as-is.
 */
function resolveOpenAIBase(rawBase: string): string {
  try {
    const u = new URL(rawBase)
    const path = u.pathname.replace(/\/+$/, "")
    if (path === "" || path === "/api/v1") return `${u.origin}/v1`
    return rawBase.replace(/\/+$/, "")
  } catch { return rawBase }
}

// ── LM Studio discovery ─────────────────────────────────────────────────────

async function fetchJSON<T>(url: string, headers: Record<string, string>): Promise<T | undefined> {
  try {
    const res = await fetch(url, { headers, signal: AbortSignal.timeout(TIMEOUT_MS) })
    if (!res.ok) return undefined
    return (await res.json()) as T
  } catch { return undefined }
}

function toDiscovered(id: string, meta: NativeLMSModel, openai?: OpenAILMSModel): DiscoveredModel {
  const caps = meta.capabilities ?? openai?.capabilities
  const reasoning = caps?.reasoning
  return {
    id,
    name: buildFriendlyName(meta),
    contextLength: meta.max_context_length ?? openai?.max_context_length,
    vision: caps?.vision === true,
    tools: caps?.trained_for_tool_use === true,
    reasoning: reasoning === true || (typeof reasoning === "object" && reasoning !== null),
  }
}

/**
 * Fetch both LM Studio listings and merge them. The OpenAI-compatible list
 * provides the model IDs; native metadata (display_name, quant, architecture,
 * sizes) is matched onto each entry by key. Falls back to native-only IDs
 * when the OpenAI endpoint is unavailable.
 */
async function discoverModels(origin: string, openaiBase: string, apiKey?: string): Promise<DiscoveredModel[]> {
  const headers: Record<string, string> = apiKey ? { Authorization: `Bearer ${apiKey}` } : {}

  const [nativeJson, openaiJson] = await Promise.all([
    fetchJSON<LMSModelsResponse>(`${origin}/api/v1/models`, headers),
    fetchJSON<LMSModelsResponse>(`${openaiBase}/models`, headers),
  ])

  const nativeModels = nativeJson?.models ?? []
  const openaiModels = openaiJson?.data ?? []

  const nativeMap = new Map<string, NativeLMSModel>()
  for (const m of nativeModels) if (m.key) nativeMap.set(m.key.toLowerCase(), m)

  const discovered: DiscoveredModel[] = []
  if (openaiModels.length > 0) {
    for (const m of openaiModels) {
      if (!m.id || m.type === "embedding") continue
      const native = nativeMap.get(m.id.toLowerCase())
      discovered.push(toDiscovered(m.id, native ?? (m as unknown as NativeLMSModel), m))
    }
  } else {
    for (const m of nativeModels) {
      if (!m.key || m.type === "embedding") continue
      discovered.push(toDiscovered(m.key, m))
    }
  }
  return discovered
}

// ── V2 Model.Info construction ──────────────────────────────────────────────

function toModelInfo(providerID: string, m: DiscoveredModel) {
  const info = { ...Model.Info.default(providerID, Model.ID.make(m.id)) }
  info.name = m.name
  if (m.contextLength) info.limit.context = m.contextLength
  info.capabilities = {
    tools: m.tools === true,
    input: m.vision ? ["text", "image"] : ["text"],
    output: ["text"],
  }
  return info
}

// ── Plugin ──────────────────────────────────────────────────────────────────

export const LMStudioSyncPlugin = Plugin.define({
  id: "lmstudio-sync",
  async setup(ctx) {
    const options = (ctx.options ?? {}) as SyncOptions
    const refreshMs =
      typeof options.refreshMs === "number" && options.refreshMs >= 0
        ? options.refreshMs
        : DEFAULT_REFRESH_MS

    // Captured inputs for the synchronous transform. Fetches happen outside it;
    // after a fetch, ctx.provider.reload() replays the transform with new data.
    const inventory = new Map<string, DiscoveredModel[]>() // providerID → synced models
    const targets = new Map<string, { baseURL: string; apiKey?: string }>() // flagged providers

    const log = (level: "debug" | "info" | "warn" | "error", message: string) => {
      const app = (ctx as unknown as { app?: { log?: (input: unknown) => Promise<unknown> } }).app
      if (typeof app?.log === "function") {
        void app.log({ body: { service: "lmstudio-sync", level, message } }).catch(() => {})
      } else {
        console.log(`[lmstudio-sync] ${message}`)
      }
    }

    // 1. The single, replayable provider transform. It must stay synchronous
    //    and side-effect free: it reads captured state and edits providers.
    await ctx.provider.transform((editor) => {
      const seen = new Set<string>()

      for (const record of editor.list()) {
        const provider = record.provider
        const settings = (provider.settings ?? {}) as Record<string, unknown>
        if (settings.isLMStudio !== true) continue

        const providerID = provider.id
        seen.add(providerID)

        const rawBase =
          typeof settings.baseURL === "string" && settings.baseURL !== ""
            ? settings.baseURL
            : LMS_OPENAI_BASE_URL
        const openaiBase = resolveOpenAIBase(rawBase)
        targets.set(providerID, {
          baseURL: rawBase,
          apiKey: typeof settings.apiKey === "string" ? settings.apiKey : undefined,
        })

        editor.update(providerID, (p) => {
          const s = { ...(p.settings as Record<string, unknown> | undefined) } as Record<string, unknown>
          s.baseURL = openaiBase // normalize to the OpenAI-compatible chat endpoint
          delete s.isLMStudio   // never forward the marker to the AI SDK package
          p.settings = s as typeof p.settings
          if (!p.name) p.name = `LM Studio (${providerID})`
          if (!p.package) p.package = "@opencode/ai/providers/openai-compatible"
        })

        const synced = inventory.get(providerID)
        if (!synced) continue // nothing fetched yet: leave config-defined models untouched

        // Config-defined models always win; discovered models fill the rest.
        const manual = [...record.models.values()]
        const taken = new Set(manual.map((m) => m.id))
        const added = synced
          .filter((m) => !taken.has(m.id))
          .map((m) => toModelInfo(providerID, m))
        editor.models.set(providerID, [...manual, ...added])
      }

      // Drop targets whose flag was removed from config since the last replay.
      for (const id of [...targets.keys()]) if (!seen.has(id)) targets.delete(id)
    })

    // 2. Fetch LM Studio inventories (async, outside the transform), then
    //    reload so the transform replays with the new inventory.
    let refreshing = false
    const refresh = async (): Promise<void> => {
      if (refreshing) return
      refreshing = true
      try {
        if (targets.size === 0) {
          // A registry read replays the transform, which captures flagged providers.
          try { await ctx.provider.list() } catch { /* retry on the next cycle */ }
        }
        if (targets.size === 0) {
          log("info", "No providers with settings.isLMStudio=true found — nothing to sync")
          return
        }

        let total = 0
        for (const [providerID, target] of [...targets]) {
          const origin = resolveOrigin(target.baseURL)
          if (!origin) {
            log("warn", `Provider "${providerID}" baseURL "${target.baseURL}" is not a valid URL — skipping`)
            continue
          }
          const models = await discoverModels(
            origin,
            resolveOpenAIBase(target.baseURL),
            target.apiKey ?? process.env.LMSTUDIO_API_KEY,
          )
          if (models.length === 0) {
            inventory.delete(providerID)
            log("warn", `Provider "${providerID}" — no models reachable at ${origin} (is LM Studio running?)`)
          } else {
            inventory.set(providerID, models)
            total += models.length
            log("info", `Provider "${providerID}" synced ${models.length} model(s) from LM Studio at ${origin}`)
          }
        }

        await ctx.provider.reload()
        log("info", `Total: synced ${total} model(s) across ${targets.size} LM Studio provider(s)`)
      } finally {
        refreshing = false
      }
    }

    // Initial sync. LM Studio being down at startup is fine; the timer retries.
    await refresh().catch((error) => log("error", `Refresh failed: ${String(error)}`))

    // 3. Optional periodic refresh so models loaded/unloaded in LM Studio
    //    appear without restarting OpenCode. refreshMs: 0 disables it.
    let timer: ReturnType<typeof setInterval> | undefined
    if (refreshMs > 0) {
      timer = setInterval(() => {
        void refresh().catch((error) => log("error", `Refresh failed: ${String(error)}`))
      }, refreshMs)
    }

    // Cleanup on unload: stop the timer. Transform registration is disposed
    // automatically by the plugin scope.
    return () => {
      if (timer) clearInterval(timer)
    }
  },
})

export default LMStudioSyncPlugin
