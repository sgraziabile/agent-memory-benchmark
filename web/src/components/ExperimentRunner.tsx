"use client";

import { useEffect, useMemo, useState } from "react";
import {
  LEVEL_OPTIONS,
  buildArgs,
  displayCommand,
  expandExperiment,
  type CatalogIds,
  type ExperimentRequest,
} from "@/lib/experiment-types";
import type { Catalog } from "@/lib/types";
import { cx } from "@/lib/format";
import { JobsPanel } from "./JobsPanel";

function parseIntList(raw: string): { values: number[]; error: string | null } {
  const parts = raw.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean);
  if (parts.length === 0) return { values: [], error: "vacío" };
  const values: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isInteger(n)) return { values: [], error: `"${p}" no es entero` };
    values.push(n);
  }
  return { values: Array.from(new Set(values)).sort((a, b) => a - b), error: null };
}

const INPUT = "w-full rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-500";
const LBL = "block text-[10px] font-semibold uppercase tracking-wider text-zinc-500";
const CARD = "rounded-xl border border-zinc-800 bg-zinc-900/40 p-4";

export function ExperimentRunner() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [env, setEnv] = useState<Record<string, boolean>>({});
  const [loadError, setLoadError] = useState<string | null>(null);
  const [models, setModels] = useState<string[]>([]);
  const [prompt, setPrompt] = useState("baseline_react");
  const [levels, setLevels] = useState<string[]>(["0"]);
  const [scenarios, setScenarios] = useState<string[]>([]);
  const [allScenarios, setAllScenarios] = useState(false);
  const [scenarioQuery, setScenarioQuery] = useState("");
  const [topK, setTopK] = useState("5");
  const [chunkSize, setChunkSize] = useState("1200");
  const [chunkOverlap, setChunkOverlap] = useState("200");
  const [embedBatch, setEmbedBatch] = useState("8");
  const [maxToolCalls, setMaxToolCalls] = useState("3");
  const [embeddingModel, setEmbeddingModel] = useState("qwen3-embedding-0.6b");
  const [embedCacheEnabled, setEmbedCacheEnabled] = useState(true);
  const [embedCacheDir, setEmbedCacheDir] = useState("outputs/embed_cache");
  const [noDocuments, setNoDocuments] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [focusJobId, setFocusJobId] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    let alive = true;
    fetch("/api/catalog", { cache: "no-store" })
      .then((res) => res.json())
      .then((data) => {
        if (!alive) return;
        const cat = data.catalog as Catalog;
        setCatalog(cat);
        setEnv((data.env ?? {}) as Record<string, boolean>);
        setEmbeddingModel((cur) => {
          if (cat.embeddings.some((e) => e.id === cur)) return cur;
          const preferred = cat.embeddings.find((e) => e.id === "qwen3-embedding-0.6b");
          return preferred?.id ?? cat.embeddings[0]?.id ?? "";
        });
        setPrompt((cur) => (cat.prompts.some((p) => p.id === cur) ? cur : (cat.prompts[0]?.id ?? cur)));
      })
      .catch(() => { if (alive) setLoadError("No se pudo cargar el catálogo (/api/catalog)."); });
    return () => { alive = false; };
  }, []);

  const parsed = useMemo(() => ({
    topK: parseIntList(topK), chunkSize: parseIntList(chunkSize),
    chunkOverlap: parseIntList(chunkOverlap), maxToolCalls: parseIntList(maxToolCalls),
  }), [topK, chunkSize, chunkOverlap, maxToolCalls]);

  const ids: CatalogIds | null = useMemo(
    () =>
      catalog
        ? {
            models: new Set(catalog.models.map((m) => m.id)),
            prompts: new Set(catalog.prompts.map((p) => p.id)),
            scenarios: new Set(catalog.scenarios.map((s) => s.id)),
            embeddings: new Set(catalog.embeddings.map((e) => e.id)),
          }
        : null,
    [catalog],
  );

  const embedCacheValue = embedCacheEnabled
    ? embedCacheDir.trim() || "outputs/embed_cache"
    : null;

  const request: ExperimentRequest | null = useMemo(() => {
    if (!ids) return null;
    return {
      models,
      prompt,
      scenarios: allScenarios ? "all" : scenarios,
      levels,
      mem: {
        backend: "vector",
        embeddingModel,
        topKValues: parsed.topK.values,
        chunkSizeValues: parsed.chunkSize.values,
        chunkOverlapValues: parsed.chunkOverlap.values,
        embedBatchSize: Number(embedBatch),
        maxToolCallsValues: parsed.maxToolCalls.values,
        embedCache: embedCacheValue,
        noDocuments,
      },
    };
  }, [ids, models, prompt, allScenarios, scenarios, levels, embeddingModel, parsed, embedBatch, embedCacheValue, noDocuments]);

  const preview = useMemo(() => (ids && request ? expandExperiment(request, ids) : null), [ids, request]);

  const scenarioList = useMemo(() => {
    if (!catalog) return [];
    const q = scenarioQuery.trim().toLowerCase();
    if (!q) return catalog.scenarios;
    return catalog.scenarios.filter((s) =>
      `${s.id} ${s.name} ${s.theme} ${s.category}`.toLowerCase().includes(q),
    );
  }, [catalog, scenarioQuery]);

  const toggleModel = (id: string) =>
    setModels((prev) => (prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]));
  const toggleLevel = (v: string) =>
    setLevels((prev) => (prev.includes(v) ? prev.filter((l) => l !== v) : [...prev, v]));
  const toggleScenario = (id: string) =>
    setScenarios((prev) => (prev.includes(id) ? prev.filter((s) => s !== id) : [...prev, id]));

  const launch = async () => {
    if (!request) return;
    setSubmitting(true);
    setFormError(null);
    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
      const data = await res.json();
      if (!res.ok) {
        setFormError((data.errors ?? [data.error ?? "Error al encolar."]).join(" · "));
      } else {
        const firstJob = Array.isArray(data.jobs) && data.jobs[0] ? String(data.jobs[0].id) : null;
        setFocusJobId(firstJob);
        setRefreshTick((t) => t + 1);
      }
    } catch (err) {
      setFormError(`Fallo de red: ${String(err)}`);
    } finally {
      setSubmitting(false);
    }
  };

  if (!catalog) {
    return (
      <div className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
        {loadError ?? "Cargando catálogo…"}
      </div>
    );
  }

  const missingKey = env.NANOGPT_API_KEY === false && env.OLLAMA_BASE_URL === false;
  const specCount = preview?.specs.length ?? 0;
  const scenarioCount = allScenarios ? catalog.scenarios.length : scenarios.length;

  return (
    <div className="space-y-5">
      <header>
        <h1 className="text-xl font-semibold tracking-tight text-zinc-100">Nueva corrida</h1>
        <p className="mt-1 max-w-4xl text-xs text-zinc-500">
          Se arma la invocación de <code className="rounded bg-zinc-900 px-1 py-0.5">python -u run.py</code> y
          se lanza como job secuencial (un job por cada combinación modelo × top_k × chunk_size ×
          chunk_overlap × max_tool_calls; cada job recorre escenarios × niveles). Los resultados
          aparecen en <code className="rounded bg-zinc-900 px-1 py-0.5">outputs/runs/</code> al terminar.
        </p>
      </header>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <div className="space-y-4 xl:col-span-7">
          <section className={CARD}>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-zinc-100">
                Escenarios{" "}
                <span className="font-normal text-zinc-500">
                  ({allScenarios ? `todos · ${catalog.scenarios.length}` : `${scenarios.length} seleccionados`})
                </span>
              </h2>
              <div className="flex items-center gap-2">
                <input
                  value={scenarioQuery}
                  onChange={(e) => setScenarioQuery(e.target.value)}
                  placeholder="Filtrar por id / tema / categoría…"
                  className={cx(INPUT, "w-56")}
                />
                <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-zinc-300">
                  <input
                    type="checkbox"
                    checked={allScenarios}
                    onChange={(e) => setAllScenarios(e.target.checked)}
                    className="h-3.5 w-3.5 accent-sky-500"
                  />
                  --scenario all
                </label>
              </div>
            </div>
            <div
              className={cx(
                "max-h-64 space-y-0.5 overflow-auto scroll-thin rounded-md border border-zinc-800 bg-zinc-950/40 p-2",
                allScenarios && "pointer-events-none opacity-40",
              )}
            >
              {scenarioList.map((s) => (
                <label key={s.id} className="flex cursor-pointer items-start gap-2 rounded px-1.5 py-1 text-xs hover:bg-zinc-900">
                  <input
                    type="checkbox"
                    checked={scenarios.includes(s.id)}
                    onChange={() => toggleScenario(s.id)}
                    className="mt-0.5 h-3.5 w-3.5 accent-sky-500"
                  />
                  <span className="min-w-0">
                    <span className="font-mono text-[11px] text-zinc-200">{s.id}</span>
                    <span className="ml-2 text-[10px] text-zinc-500">
                      {s.theme}/{s.category} · {s.turns} turnos{s.docs > 0 ? ` · ${s.docs} docs` : ""} ·{" "}
                      {s.threadClass === "multi_thread" ? "multi-hilo" : "single-hilo"}
                    </span>
                    <span className="block truncate text-[10px] text-zinc-500" title={s.name}>
                      {s.name}
                    </span>
                  </span>
                </label>
              ))}
              {scenarioList.length === 0 && (
                <p className="px-2 py-3 text-xs text-zinc-500">Sin escenarios para el filtro.</p>
              )}
            </div>
          </section>
          <section className={CARD}>
            <h2 className="mb-3 text-sm font-semibold text-zinc-100">Modelo, prompt y niveles</h2>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <span className={LBL}>Modelos (∪ fan-out de jobs)</span>
                <div className="mt-1 max-h-44 space-y-0.5 overflow-auto scroll-thin rounded-md border border-zinc-800 bg-zinc-950/40 p-2">
                  {catalog.models.map((m) => (
                    <label key={m.id} className="flex cursor-pointer items-center gap-2 rounded px-1 py-0.5 text-xs hover:bg-zinc-900">
                      <input
                        type="checkbox"
                        checked={models.includes(m.id)}
                        onChange={() => toggleModel(m.id)}
                        className="h-3.5 w-3.5 accent-sky-500"
                      />
                      <span className="font-mono text-[11px] text-zinc-200">{m.id}</span>
                      <span className="ml-auto text-[10px] text-zinc-500">{m.provider}</span>
                    </label>
                  ))}
                </div>
              </div>
              <div className="space-y-3">
                <label className="block">
                  <span className={LBL}>Prompt</span>
                  <select
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    className={cx(INPUT, "mt-1")}
                  >
                    {catalog.prompts.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.id}
                      </option>
                    ))}
                  </select>
                  <span className="mt-1 block text-[10px] text-zinc-500">
                    {catalog.prompts.find((p) => p.id === prompt)?.description ?? ""}
                  </span>
                </label>
                <div>
                  <span className={LBL}>Niveles</span>
                  <div className="mt-1 space-y-1">
                    {LEVEL_OPTIONS.map((l) => (
                      <label
                        key={l.value}
                        className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300"
                        title={l.description}
                      >
                        <input
                          type="checkbox"
                          checked={levels.includes(l.value)}
                          onChange={() => toggleLevel(l.value)}
                          className="h-3.5 w-3.5 accent-sky-500"
                        />
                        <span className="font-mono text-[11px]">{l.label}</span>
                        <span className="truncate text-[10px] text-zinc-500">{l.description}</span>
                      </label>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </section>
          <section className={CARD}>
            <h2 className="mb-1 text-sm font-semibold text-zinc-100">Memoria y barrido de variables</h2>
            <p className="mb-3 text-[11px] text-zinc-500">
              Valores separados por coma generan un job por valor (ej. <code className="rounded bg-zinc-900 px-1">5, 8</code>{" "}
              → 2 jobs que solo cambian <code className="rounded bg-zinc-900 px-1">--top-k</code>). Solo aplican a
              niveles L2/L2b; en L0/L1 se aceptan pero se ignoran.
            </p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              <label className="block">
                <span className={LBL}>top_k (sweep)</span>
                <input value={topK} onChange={(e) => setTopK(e.target.value)} className={cx(INPUT, "mt-1")} />
                {parsed.topK.error && <span className="mt-0.5 block text-[10px] text-red-400">{parsed.topK.error}</span>}
              </label>
              <label className="block">
                <span className={LBL}>chunk_size (sweep)</span>
                <input value={chunkSize} onChange={(e) => setChunkSize(e.target.value)} className={cx(INPUT, "mt-1")} />
                {parsed.chunkSize.error && <span className="mt-0.5 block text-[10px] text-red-400">{parsed.chunkSize.error}</span>}
              </label>
              <label className="block">
                <span className={LBL}>chunk_overlap (sweep)</span>
                <input value={chunkOverlap} onChange={(e) => setChunkOverlap(e.target.value)} className={cx(INPUT, "mt-1")} />
                {parsed.chunkOverlap.error && <span className="mt-0.5 block text-[10px] text-red-400">{parsed.chunkOverlap.error}</span>}
              </label>
              <label className="block">
                <span className={LBL}>max_tool_calls (sweep)</span>
                <input value={maxToolCalls} onChange={(e) => setMaxToolCalls(e.target.value)} className={cx(INPUT, "mt-1")} />
                {parsed.maxToolCalls.error && <span className="mt-0.5 block text-[10px] text-red-400">{parsed.maxToolCalls.error}</span>}
              </label>
              <label className="block">
                <span className={LBL}>embed_batch_size</span>
                <input value={embedBatch} onChange={(e) => setEmbedBatch(e.target.value)} className={cx(INPUT, "mt-1")} />
              </label>
              <label className="block">
                <span className={LBL}>Modelo de embeddings</span>
                <select
                  value={embeddingModel}
                  onChange={(e) => setEmbeddingModel(e.target.value)}
                  className={cx(INPUT, "mt-1")}
                >
                  {catalog.embeddings.map((emb) => (
                    <option key={emb.id} value={emb.id}>
                      {emb.id}
                      {emb.dims ? ` (${emb.dims}d)` : ""}
                    </option>
                  ))}
                </select>
              </label>
              <div className="block sm:col-span-2">
                <span className={LBL}>embed_cache (caché de embeddings de ingesta)</span>
                <div className="mt-1 flex flex-wrap items-center gap-2">
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
                    <input
                      type="checkbox"
                      checked={embedCacheEnabled}
                      onChange={(e) => setEmbedCacheEnabled(e.target.checked)}
                      className="h-3.5 w-3.5 accent-sky-500"
                    />
                    --embed-cache
                  </label>
                  <input
                    value={embedCacheDir}
                    onChange={(e) => setEmbedCacheDir(e.target.value)}
                    disabled={!embedCacheEnabled}
                    placeholder="outputs/embed_cache"
                    className={cx(INPUT, "flex-1 disabled:opacity-40")}
                  />
                </div>
                <span className="mt-1 block text-[10px] leading-snug text-zinc-500">
                  Es un <span className="font-semibold text-zinc-400">directorio</span>, no un booleano: al
                  activarlo se usa el path indicado (por defecto{" "}
                  <code className="rounded bg-zinc-900 px-1">outputs/embed_cache</code>, git-ignored).
                  Desactivado = sin caché. Las queries nunca se cachean.
                </span>
              </div>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-zinc-300">
              <span className="text-[10px] uppercase tracking-wider text-zinc-500">
                backend{" "}
                <span className="ml-1 rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-200">vector</span>
              </span>
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={noDocuments}
                  onChange={(e) => setNoDocuments(e.target.checked)}
                  className="h-3.5 w-3.5 accent-sky-500"
                />
                --no-documents (control sin corpus)
              </label>
            </div>
          </section>
          <section className={CARD}>
            <h2 className="mb-3 text-sm font-semibold text-zinc-100">Plan de ejecución</h2>
            {missingKey && (
              <div className="mb-3 rounded-md border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                No se detectó <code className="font-mono">NANOGPT_API_KEY</code> ni{" "}
                <code className="font-mono">OLLAMA_BASE_URL</code> en <code className="font-mono">.env</code>/entorno.
                Los jobs igual se lanzan (run.py lee .env por su cuenta), pero verificá las credenciales antes de correr.
              </div>
            )}
            {preview && preview.errors.length > 0 && (
              <ul className="mb-3 list-disc space-y-0.5 rounded-md border border-red-500/40 bg-red-950/30 px-6 py-2 text-xs text-red-200">
                {preview.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            )}
            {preview && preview.specs.length > 0 && (
              <>
                <p className="mb-2 text-xs text-zinc-300">
                  <span className="font-semibold text-zinc-100">{specCount} job(s)</span> · cada job:{" "}
                  {scenarioCount} escenario(s) × {levels.length} nivel(es) · total estimado de tuplas:{" "}
                  <span className="font-semibold text-zinc-100">{specCount * scenarioCount * levels.length}</span>
                </p>
                <div className="space-y-1.5">
                  {preview.specs.slice(0, 4).map((spec, i) => (
                    <pre
                      key={i}
                      className="overflow-x-auto scroll-thin rounded-md bg-zinc-950/70 p-2 font-mono text-[10px] text-zinc-300"
                    >
                      {displayCommand(buildArgs(spec))}
                    </pre>
                  ))}
                  {preview.specs.length > 4 && (
                    <p className="text-[11px] text-zinc-500">
                      … y {preview.specs.length - 4} job(s) más con el mismo patrón.
                    </p>
                  )}
                </div>
              </>
            )}
            {formError && (
              <div className="mt-3 rounded-md border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200">
                {formError}
              </div>
            )}
            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={launch}
                disabled={submitting || !preview || preview.errors.length > 0 || preview.specs.length === 0}
                className="rounded-md bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-sky-500 disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500"
              >
                {submitting ? "Encolando…" : `Lanzar ${specCount} job(s)`}
              </button>
              <span className="text-[11px] text-zinc-500">
                Se ejecutan de a uno; podés cancelar desde el panel. Consume cuota de API real.
              </span>
            </div>
          </section>
        </div>
        <div className="space-y-4 xl:col-span-5">
          <JobsPanel focusJobId={focusJobId} refreshTick={refreshTick} />
        </div>
      </div>
    </div>
  );
}

