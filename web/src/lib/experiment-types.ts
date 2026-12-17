/**
 * Client-safe experiment types + pure helpers shared by the UI (command
 * preview) and the server (authoritative validation + job expansion).
 * No Node imports here: this module is bundled into client components.
 */

export type JobStatus =
  | "queued"
  | "running"
  | "done"
  | "failed"
  | "cancelled"
  | "interrupted";

export const LEVEL_OPTIONS = [
  { value: "0", label: "L0", description: "Reactivo — sin memoria (baseline amnésico)" },
  { value: "1", label: "L1", description: "Memoria de trabajo intra-hilo (MemorySaver)" },
  { value: "2", label: "L2", description: "RAG episódico cross-thread (backend vector)" },
  { value: "2b", label: "L2b", description: "L2 + recuperación agéntica (tool loop acotado)" },
] as const;

/** One CLI invocation worth of parameters (1 model, 1 prompt, N scenarios, N levels). */
export type JobSpec = {
  model: string;
  prompt: string;
  scenarios: string[] | "all";
  levels: string[];
  backend: "vector";
  embeddingModel: string;
  topK: number;
  chunkSize: number;
  chunkOverlap: number;
  embedBatchSize: number;
  maxToolCalls: number;
  embedCache: string | null;
  noDocuments: boolean;
};

/**
 * What the experiment form sends. The server fans it out into one job per
 * `model × top_k × chunk_size × chunk_overlap × max_tool_calls` combination.
 */
export type ExperimentRequest = {
  models: string[];
  prompt: string;
  scenarios: string[] | "all";
  levels: string[];
  mem: {
    backend: "vector";
    embeddingModel: string;
    topKValues: number[];
    chunkSizeValues: number[];
    chunkOverlapValues: number[];
    embedBatchSize: number;
    maxToolCallsValues: number[];
    embedCache: string | null;
    noDocuments: boolean;
  };
};

export type JobMeta = {
  id: string;
  sweepId: string;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
  status: JobStatus;
  args: string[];
  command: string;
  label: string;
  exitCode: number | null;
  newRunDir: string | null;
  progress: { current: number; total: number } | null;
  error: string | null;
  spec: JobSpec;
};

export const MAX_JOBS_PER_SWEEP = 96;

export function buildArgs(spec: JobSpec): string[] {
  const args = [
    "-u",
    "run.py",
    "--model",
    spec.model,
    "--scenario",
    spec.scenarios === "all" ? "all" : spec.scenarios.join(","),
    "--prompt",
    spec.prompt,
    "--level",
    spec.levels.join(","),
    "--backend",
    spec.backend,
    "--embedding-model",
    spec.embeddingModel,
    "--top-k",
    String(spec.topK),
    "--chunk-size",
    String(spec.chunkSize),
    "--chunk-overlap",
    String(spec.chunkOverlap),
    "--embed-batch-size",
    String(spec.embedBatchSize),
    "--max-tool-calls",
    String(spec.maxToolCalls),
  ];
  if (spec.embedCache) args.push("--embed-cache", spec.embedCache);
  if (spec.noDocuments) args.push("--no-documents");
  return args;
}

export function quoteArg(arg: string): string {
  return /[\s"']/.test(arg) ? `"${arg.replace(/"/g, '\\"')}"` : arg;
}

export function displayCommand(args: string[], pythonBin = "python"): string {
  return [pythonBin, ...args].map(quoteArg).join(" ");
}

export function jobLabel(spec: JobSpec): string {
  const parts = [
    spec.model,
    `k=${spec.topK}`,
    `chunk=${spec.chunkSize}/${spec.chunkOverlap}`,
  ];
  if (spec.maxToolCalls !== 3) parts.push(`tools=${spec.maxToolCalls}`);
  if (spec.noDocuments) parts.push("sin docs");
  return parts.join(" · ");
}

export type CatalogIds = {
  models: Set<string>;
  prompts: Set<string>;
  scenarios: Set<string>;
  embeddings: Set<string>;
};

/**
 * Validate an experiment request and expand it into the list of CLI jobs.
 * Pure function: the client calls it for the live preview and the server
 * calls it as the authoritative validation before enqueuing anything.
 */
export function expandExperiment(
  req: ExperimentRequest,
  ids: CatalogIds,
): { errors: string[]; specs: JobSpec[] } {
  const errors: string[] = [];

  if (!Array.isArray(req.models) || req.models.length === 0) {
    errors.push("Elegí al menos un modelo.");
  } else {
    for (const m of req.models) {
      if (!ids.models.has(m)) errors.push(`Modelo desconocido: ${m}`);
    }
  }

  if (!ids.prompts.has(req.prompt)) errors.push(`Prompt desconocido: ${req.prompt}`);

  if (req.scenarios !== "all") {
    if (!Array.isArray(req.scenarios) || req.scenarios.length === 0) {
      errors.push("Elegí al menos un escenario (o usá 'todos').");
    } else {
      for (const s of req.scenarios) {
        if (!ids.scenarios.has(s)) errors.push(`Escenario desconocido: ${s}`);
      }
    }
  }

  const allowedLevels = new Set<string>(LEVEL_OPTIONS.map((l) => l.value));
  const levels = Array.isArray(req.levels) ? Array.from(new Set(req.levels)) : [];
  if (levels.length === 0) errors.push("Elegí al menos un nivel.");
  for (const l of levels) {
    if (!allowedLevels.has(l)) errors.push(`Nivel inválido: ${l}`);
  }

  const mem = req.mem;
  if (!mem || mem.backend !== "vector") {
    errors.push("Backend de memoria no soportado (solo 'vector').");
    return { errors, specs: [] };
  }
  if (!ids.embeddings.has(mem.embeddingModel)) {
    errors.push(`Modelo de embeddings desconocido: ${mem.embeddingModel}`);
  }

  const checkIntList = (name: string, values: number[] | undefined, min: number) => {
    if (!Array.isArray(values) || values.length === 0) {
      errors.push(`Falta al menos un valor para ${name}.`);
      return;
    }
    for (const v of values) {
      if (!Number.isInteger(v) || v < min) {
        errors.push(`${name}: valor inválido ${v} (entero ≥ ${min}).`);
      }
    }
  };
  checkIntList("top_k", mem.topKValues, 0);
  checkIntList("chunk_size", mem.chunkSizeValues, 1);
  checkIntList("chunk_overlap", mem.chunkOverlapValues, 0);
  checkIntList("max_tool_calls", mem.maxToolCallsValues, 0);

  if (!Number.isInteger(mem.embedBatchSize) || mem.embedBatchSize < 1) {
    errors.push("embed_batch_size debe ser un entero ≥ 1.");
  }

  const chunkSizes = Array.isArray(mem.chunkSizeValues) ? mem.chunkSizeValues : [];
  const chunkOverlaps = Array.isArray(mem.chunkOverlapValues) ? mem.chunkOverlapValues : [];
  for (const cs of chunkSizes) {
    for (const co of chunkOverlaps) {
      if (Number.isInteger(cs) && Number.isInteger(co) && co >= cs) {
        errors.push(`chunk_overlap (${co}) debe ser < chunk_size (${cs}).`);
      }
    }
  }

  if (mem.embedCache !== null) {
    if (typeof mem.embedCache !== "string" || mem.embedCache.trim() === "") {
      errors.push("embed_cache: dejalo vacío (off) o indicá un directorio.");
    } else if (/^(on|true|yes|1)$/i.test(mem.embedCache.trim())) {
      errors.push(
        "embed_cache es un directorio, no un booleano: usá outputs/embed_cache (o vacío para desactivar).",
      );
    }
  }

  if (errors.length > 0) return { errors, specs: [] };

  const specs: JobSpec[] = [];
  for (const model of req.models) {
    for (const topK of mem.topKValues) {
      for (const chunkSize of mem.chunkSizeValues) {
        for (const chunkOverlap of mem.chunkOverlapValues) {
          for (const maxToolCalls of mem.maxToolCallsValues) {
            specs.push({
              model,
              prompt: req.prompt,
              scenarios: req.scenarios === "all" ? "all" : Array.from(new Set(req.scenarios)),
              levels,
              backend: "vector",
              embeddingModel: mem.embeddingModel,
              topK,
              chunkSize,
              chunkOverlap,
              embedBatchSize: mem.embedBatchSize,
              maxToolCalls,
              embedCache: mem.embedCache ? mem.embedCache.trim() : null,
              noDocuments: Boolean(mem.noDocuments),
            });
          }
        }
      }
    }
  }

  if (specs.length > MAX_JOBS_PER_SWEEP) {
    return {
      errors: [
        `El barrido genera ${specs.length} jobs (máximo ${MAX_JOBS_PER_SWEEP}). Reducí el producto de ejes.`,
      ],
      specs: [],
    };
  }
  return { errors: [], specs };
}
