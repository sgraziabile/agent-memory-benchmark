import fs from "node:fs";
import path from "node:path";
import YAML from "yaml";
import { BENCH_ROOT, CONFIGS_DIR, CONVERSATIONS_DIR } from "./paths";
import { LEVEL_OPTIONS } from "./experiment-types";
import type { CatalogIds } from "./experiment-types";
import type {
  Catalog,
  CatalogEmbedding,
  CatalogModel,
  CatalogPrompt,
  CatalogScenario,
  RunRow,
} from "./types";

let cache: { at: number; value: Catalog } | null = null;
const TTL_MS = 5000;

function readYaml(file: string): unknown {
  return YAML.parse(fs.readFileSync(file, "utf8"));
}

function loadModels(): CatalogModel[] {
  try {
    const data = readYaml(path.join(CONFIGS_DIR, "models.yaml")) as {
      models?: Record<string, { provider?: string; pricing?: Record<string, unknown> }>;
    };
    return Object.entries(data.models ?? {}).map(([id, cfg]) => ({
      id,
      provider: String(cfg?.provider ?? "unknown"),
      pricing:
        cfg?.pricing && typeof cfg.pricing === "object"
          ? {
              input_per_mtok: numOrNull(cfg.pricing.input_per_mtok),
              output_per_mtok: numOrNull(cfg.pricing.output_per_mtok),
            }
          : null,
    }));
  } catch (err) {
    console.warn("[catalog] failed to read configs/models.yaml:", err);
    return [];
  }
}

function loadEmbeddings(): CatalogEmbedding[] {
  try {
    const data = readYaml(path.join(CONFIGS_DIR, "models.yaml")) as {
      embeddings?: Record<string, { provider?: string; dims?: number; description?: string }>;
    };
    return Object.entries(data.embeddings ?? {}).map(([id, cfg]) => ({
      id,
      provider: String(cfg?.provider ?? "unknown"),
      dims: typeof cfg?.dims === "number" ? cfg.dims : null,
      description: cfg?.description ? String(cfg.description) : null,
    }));
  } catch (err) {
    console.warn("[catalog] failed to read embeddings:", err);
    return [];
  }
}

function loadPrompts(): CatalogPrompt[] {
  try {
    const data = readYaml(path.join(CONFIGS_DIR, "prompts.yaml")) as {
      prompts?: Record<string, { description?: string }>;
    };
    return Object.entries(data.prompts ?? {}).map(([id, cfg]) => ({
      id,
      description: String(cfg?.description ?? ""),
    }));
  } catch (err) {
    console.warn("[catalog] failed to read configs/prompts.yaml:", err);
    return [];
  }
}

function numOrNull(value: unknown): number | null {
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function walkScenarioFiles(dir: string): string[] {
  const out: string[] = [];
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkScenarioFiles(full));
    } else if (
      entry.isFile() &&
      entry.name.startsWith("test_") &&
      entry.name.endsWith(".yaml")
    ) {
      out.push(full);
    }
  }
  return out;
}

function loadScenarios(): CatalogScenario[] {
  const out: CatalogScenario[] = [];
  for (const file of walkScenarioFiles(CONVERSATIONS_DIR)) {
    try {
      const data = readYaml(file) as {
        id?: string;
        name?: string;
        category?: string;
        description?: string;
        turns?: Array<{ session_id?: string }>;
        documents?: unknown[];
      };
      const rel = path.relative(CONVERSATIONS_DIR, file);
      const dirs = path.dirname(rel).split(path.sep).filter(Boolean);
      // Layout: [<thread_class>]/<theme>/<category>/test_<id>.yaml (legacy: <theme>/<category>/...)
      // core/dataset_layout.py reads the LAST TWO directory components.
      const theme = dirs.length >= 2 ? dirs[dirs.length - 2] : (dirs[0] ?? "—");
      const category = dirs.length >= 1 ? dirs[dirs.length - 1] : "—";
      const turns = Array.isArray(data.turns) ? data.turns : [];
      const sessions = new Set(turns.map((t) => String(t?.session_id ?? "default")));
      const threadClass =
        dirs[0] === "single_thread" || dirs[0] === "multi_thread"
          ? dirs[0]
          : sessions.size > 1
            ? "multi_thread"
            : "single_thread";
      const id =
        typeof data.id === "string" && data.id.trim() !== ""
          ? data.id.trim()
          : path.basename(file).replace(/^test_/, "").replace(/\.yaml$/, "");
      out.push({
        id,
        name: String(data.name ?? id),
        theme,
        category: String(data.category ?? category),
        threadClass,
        turns: turns.length,
        docs: Array.isArray(data.documents) ? data.documents.length : 0,
        description: data.description ? String(data.description) : null,
      });
    } catch (err) {
      console.warn(`[catalog] failed to parse scenario ${file}:`, err);
    }
  }
  out.sort(
    (a, b) =>
      a.theme.localeCompare(b.theme) ||
      a.category.localeCompare(b.category) ||
      a.id.localeCompare(b.id),
  );
  return out;
}

export function getCatalog(force = false): Catalog {
  if (!force && cache && Date.now() - cache.at < TTL_MS) return cache.value;
  const value: Catalog = {
    models: loadModels(),
    embeddings: loadEmbeddings(),
    scenarios: loadScenarios(),
    prompts: loadPrompts(),
    levels: LEVEL_OPTIONS.map((l) => ({ ...l })),
    root: BENCH_ROOT,
  };
  cache = { at: Date.now(), value };
  return value;
}

export function catalogIds(cat: Catalog): CatalogIds {
  return {
    models: new Set(cat.models.map((m) => m.id)),
    prompts: new Set(cat.prompts.map((p) => p.id)),
    scenarios: new Set(cat.scenarios.map((s) => s.id)),
    embeddings: new Set(cat.embeddings.map((e) => e.id)),
  };
}

/** Attach theme/category (from the scenario YAML path) to summary rows. */
export function enrichRowsWithCatalog(rows: RunRow[]): RunRow[] {
  const cat = getCatalog();
  const byId = new Map(cat.scenarios.map((s) => [s.id, s]));
  return rows.map((row) => {
    const meta = byId.get(row.scenario_id);
    return { ...row, theme: meta?.theme ?? null, category: meta?.category ?? null };
  });
}
