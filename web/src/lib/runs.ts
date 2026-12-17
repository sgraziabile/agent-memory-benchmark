import fs from "node:fs";
import path from "node:path";
import { parseCsv } from "./csv";
import { RUNS_DIR } from "./paths";
import { getCatalog } from "./catalog";
import type {
  RunRow,
  RunSummary,
  RunSummaryHeader,
  ScenarioRunEntry,
  TurnResult,
} from "./types";

/**
 * Filesystem data layer for `outputs/runs/<ts>/`.
 * - `summary.csv` is the source for index / KPIs / charts (one row per tuple).
 * - `results.json` is loaded lazily for the turn inspector.
 * Every read is cached by file mtime.
 */

function num(value: string | undefined): number | null {
  if (value === undefined) return null;
  const t = value.trim();
  if (
    t === "" ||
    t.toLowerCase() === "null" ||
    t.toLowerCase() === "none" ||
    t.toLowerCase() === "nan"
  ) {
    return null;
  }
  const n = Number(t);
  return Number.isFinite(n) ? n : null;
}

function reqNum(value: string | undefined, fallback = 0): number {
  return num(value) ?? fallback;
}

function str(value: string | undefined): string | null {
  const t = (value ?? "").trim();
  return t === "" ? null : t;
}

export function parseSummaryCsv(text: string, dir: string): RunRow[] {
  return parseCsv(text).map((raw) => ({
    dir,
    run_id: raw.run_id ?? `${raw.scenario_id ?? "?"}_${raw.model_id ?? "?"}`,
    scenario_id: raw.scenario_id ?? "",
    model_id: raw.model_id ?? "",
    prompt_id: raw.prompt_id ?? "",
    agent_level: raw.agent_level ?? "",
    memory_backend: str(raw.memory_backend),
    embedding_model_id: str(raw.embedding_model_id),
    top_k: num(raw.top_k),
    chunk_size: num(raw.chunk_size),
    chunk_overlap: num(raw.chunk_overlap),
    documents_ingested: num(raw.documents_ingested),
    total_turns: reqNum(raw.total_turns),
    total_assertions: reqNum(raw.total_assertions),
    passed_assertions: reqNum(raw.passed_assertions),
    failed_assertions: reqNum(raw.failed_assertions),
    pass_rate: reqNum(raw.pass_rate),
    retrieval_assertions_total: num(raw.retrieval_assertions_total),
    retrieval_assertions_evaluated: num(raw.retrieval_assertions_evaluated),
    retrieval_assertions_passed: num(raw.retrieval_assertions_passed),
    retrieval_recall: num(raw.retrieval_recall),
    retrieval_recall_ci_low: num(raw.retrieval_recall_ci_low),
    retrieval_recall_ci_high: num(raw.retrieval_recall_ci_high),
    max_tool_calls: num(raw.max_tool_calls),
    total_tool_calls: num(raw.total_tool_calls),
    error_turns: reqNum(raw.error_turns),
    error_rate: reqNum(raw.error_rate),
    total_latency_ms: reqNum(raw.total_latency_ms),
    avg_latency_per_turn_ms: reqNum(raw.avg_latency_per_turn_ms),
    total_tokens: reqNum(raw.total_tokens),
    prompt_tokens: num(raw.prompt_tokens),
    completion_tokens: num(raw.completion_tokens),
    input_cost_usd: num(raw.input_cost_usd),
    output_cost_usd: num(raw.output_cost_usd),
    total_cost_usd: num(raw.total_cost_usd),
    timestamp: raw.timestamp ?? "",
    theme: null,
    category: null,
  }));
}

/** Reject path traversal and unknown names; only real run dirs pass. */
export function isValidRunDir(dir: string): boolean {
  if (!/^[A-Za-z0-9_.\-]+$/.test(dir)) return false;
  const base = path.resolve(RUNS_DIR);
  const full = path.resolve(base, dir);
  if (!full.startsWith(base + path.sep)) return false;
  return fs.existsSync(path.join(full, "summary.csv"));
}

const summaryCache = new Map<string, { mtimeMs: number; rows: RunRow[] }>();

export function loadRowsFromDir(dir: string): RunRow[] {
  const file = path.join(RUNS_DIR, dir, "summary.csv");
  const stat = fs.statSync(file);
  const cached = summaryCache.get(file);
  if (cached && cached.mtimeMs === stat.mtimeMs) return cached.rows;
  const rows = parseSummaryCsv(fs.readFileSync(file, "utf8"), dir);
  summaryCache.set(file, { mtimeMs: stat.mtimeMs, rows });
  return rows;
}

/**
 * Scenario-grouped index for the dashboard: one entry per
 * `(scenario_id × run dir)` pair, with the metrics of that scenario *within*
 * that run (`outputs/runs/<ts>/summary.csv` rows are already per-tuple, so a
 * dir that ran several scenarios yields one entry per scenario). The physical
 * storage layout is unchanged — `run.py` and the analysis scripts keep writing
 * `outputs/runs/<timestamp>/`.
 */
export function listScenarioRunIndex(): ScenarioRunEntry[] {
  if (!fs.existsSync(RUNS_DIR)) return [];
  const catalog = getCatalog();
  const scenarioMeta = new Map(catalog.scenarios.map((s) => [s.id, s]));
  const out: ScenarioRunEntry[] = [];
  for (const entry of fs.readdirSync(RUNS_DIR, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const dir = entry.name;
    if (!isValidRunDir(dir)) continue;
    let rows: RunRow[];
    try {
      rows = loadRowsFromDir(dir);
    } catch {
      continue;
    }
    if (rows.length === 0) continue;
    const byScenario = new Map<string, RunRow[]>();
    for (const row of rows) {
      const list = byScenario.get(row.scenario_id);
      if (list) list.push(row);
      else byScenario.set(row.scenario_id, [row]);
    }
    for (const [scenarioId, group] of byScenario) {
      const meta = scenarioMeta.get(scenarioId);
      let passed = 0;
      let total = 0;
      let failedTuples = 0;
      let errorTurns = 0;
      let totalTokens = 0;
      let cost = 0;
      let hasCost = false;
      let hasRecall = false;
      let lastTs: string | null = null;
      const models = new Set<string>();
      const levels = new Set<string>();
      const prompts = new Set<string>();
      for (const r of group) {
        passed += r.passed_assertions;
        total += r.total_assertions;
        if (r.failed_assertions > 0) failedTuples += 1;
        errorTurns += r.error_turns;
        totalTokens += r.total_tokens;
        if (r.total_cost_usd != null) {
          cost += r.total_cost_usd;
          hasCost = true;
        }
        if ((r.retrieval_assertions_total ?? 0) > 0) hasRecall = true;
        if (r.timestamp && (!lastTs || r.timestamp > lastTs)) lastTs = r.timestamp;
        if (r.model_id) models.add(r.model_id);
        if (r.agent_level) levels.add(r.agent_level);
        if (r.prompt_id) prompts.add(r.prompt_id);
      }
      out.push({
        scenario_id: scenarioId,
        scenario_name: meta?.name ?? null,
        theme: meta?.theme ?? null,
        category: meta?.category ?? null,
        dir,
        models: Array.from(models).sort(),
        levels: Array.from(levels).sort(),
        prompts: Array.from(prompts).sort(),
        tupleCount: group.length,
        passed,
        total,
        passRate: total > 0 ? passed / total : null,
        failedTuples,
        errorTurns,
        totalTokens,
        totalCostUsd: hasCost ? cost : null,
        hasRecall,
        lastTimestamp: lastTs,
      });
    }
  }
  return out;
}

/**
 * Identity of a result cell. Includes the swept memory knobs (when present)
 * so a `top_k` / chunking sweep is never collapsed by newest-wins merging.
 */
export function identityKey(row: RunRow): string {
  const fields: Array<keyof RunRow> = [
    "model_id",
    "scenario_id",
    "prompt_id",
    "agent_level",
    "memory_backend",
    "embedding_model_id",
    "top_k",
    "chunk_size",
    "chunk_overlap",
    "max_tool_calls",
    "documents_ingested",
  ];
  return fields.map((f) => String(row[f] ?? "null")).join("|");
}

export function mergeNewestWins(rows: RunRow[]): { rows: RunRow[]; replaced: number } {
  const sorted = [...rows].sort((a, b) => {
    const ta = a.timestamp ?? "";
    const tb = b.timestamp ?? "";
    if (ta < tb) return -1;
    if (ta > tb) return 1;
    return 0;
  });
  const byKey = new Map<string, RunRow>();
  for (const row of sorted) byKey.set(identityKey(row), row);
  const merged = Array.from(byKey.values()).sort(
    (a, b) =>
      a.scenario_id.localeCompare(b.scenario_id) ||
      a.model_id.localeCompare(b.model_id) ||
      a.agent_level.localeCompare(b.agent_level) ||
      (a.top_k ?? -1) - (b.top_k ?? -1) ||
      a.prompt_id.localeCompare(b.prompt_id),
  );
  return { rows: merged, replaced: rows.length - merged.length };
}

const jsonCache = new Map<string, { mtimeMs: number; data: RunSummary[] }>();

export function loadResultsJson(dir: string): RunSummary[] {
  const file = path.join(RUNS_DIR, dir, "results.json");
  const stat = fs.statSync(file);
  const cached = jsonCache.get(file);
  if (cached && cached.mtimeMs === stat.mtimeMs) return cached.data;
  const data = JSON.parse(fs.readFileSync(file, "utf8")) as RunSummary[];
  jsonCache.set(file, { mtimeMs: stat.mtimeMs, data });
  return data;
}

export type RunDetail = {
  header: RunSummaryHeader;
  turns: TurnResult[];
};

export function loadRunDetail(dir: string, runId: string): RunDetail | null {
  let all: RunSummary[];
  try {
    all = loadResultsJson(dir);
  } catch {
    return null;
  }
  const found = all.find((r) => r.run_id === runId);
  if (!found) return null;
  const { turn_results, ...header } = found;
  const turns = Array.isArray(turn_results) ? turn_results : [];
  return { header, turns };
}
