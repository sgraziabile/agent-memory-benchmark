import type { RunRow } from "./types";
import { shortLevel } from "./format";

/**
 * Pure aggregation helpers for the charts (client-safe).
 * Cells are weighted by assertions (pass rate), turns (latency) and pins
 * (retrieval recall), never averaged over mixed denominators.
 */

export type SeriesDim =
  | "model_id"
  | "agent_level"
  | "model_level"
  | "prompt_id"
  | "top_k"
  | "chunk_size";

export const SERIES_DIMS: { key: SeriesDim; label: string }[] = [
  { key: "model_id", label: "Modelo" },
  { key: "agent_level", label: "Nivel" },
  { key: "model_level", label: "Modelo + Nivel" },
  { key: "prompt_id", label: "Prompt" },
  { key: "top_k", label: "top_k" },
  { key: "chunk_size", label: "chunk_size" },
];

/** Dimensions promoted as quick "Comparar por" toggles in the UI. */
export const PRIMARY_SERIES_DIMS: SeriesDim[] = [
  "model_id",
  "agent_level",
  "model_level",
];
/** Dimensions offered in the secondary ("Otra…") selector (sweeps). */
export const SECONDARY_SERIES_DIMS: SeriesDim[] = [
  "prompt_id",
  "top_k",
  "chunk_size",
];

export function seriesValue(row: RunRow, dim: SeriesDim): string {
  switch (dim) {
    case "model_id":
      return row.model_id || "–";
    case "agent_level":
      return shortLevel(row.agent_level);
    case "model_level":
      return `${row.model_id || "–"} · ${shortLevel(row.agent_level)}`;
    case "prompt_id":
      return row.prompt_id || "–";
    case "top_k":
      return row.top_k == null ? "k=–" : `k=${row.top_k}`;
    case "chunk_size":
      return row.chunk_size == null
        ? "chunk=–"
        : `${row.chunk_size}/${row.chunk_overlap ?? "?"}`;
  }
}

/**
 * Default "compare by" dimension for a set of rows:
 * - several levels, one model  → compare by level (e.g. L2 vs L2b)
 * - several models, one level  → compare by model
 * - several models AND levels  → compare by model + level (nothing is averaged away)
 * - otherwise                  → model
 */
export function defaultSeriesDim(rows: RunRow[]): SeriesDim {
  const models = new Set(rows.map((r) => r.model_id).filter(Boolean));
  const levels = new Set(rows.map((r) => r.agent_level).filter(Boolean));
  if (models.size > 1 && levels.size > 1) return "model_level";
  if (levels.size > 1) return "agent_level";
  return "model_id";
}

export function distinctSeries(rows: RunRow[], dim: SeriesDim): string[] {
  const set = new Set<string>();
  for (const r of rows) set.add(seriesValue(r, dim));
  return Array.from(set).sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true }),
  );
}

type Bucket = {
  passed: number;
  total: number;
  recallPassed: number;
  recallTotal: number;
  latencyMs: number;
  turns: number;
  tokens: number;
  cost: number;
  hasCost: boolean;
  errorTurns: number;
  count: number;
};

function emptyBucket(): Bucket {
  return {
    passed: 0,
    total: 0,
    recallPassed: 0,
    recallTotal: 0,
    latencyMs: 0,
    turns: 0,
    tokens: 0,
    cost: 0,
    hasCost: false,
    errorTurns: 0,
    count: 0,
  };
}

function addRow(b: Bucket, r: RunRow): void {
  b.passed += r.passed_assertions;
  b.total += r.total_assertions;
  if ((r.retrieval_assertions_total ?? 0) > 0) {
    b.recallPassed += r.retrieval_assertions_passed ?? 0;
    b.recallTotal += r.retrieval_assertions_total ?? 0;
  }
  b.latencyMs += r.total_latency_ms;
  b.turns += r.total_turns;
  b.tokens += r.total_tokens;
  if (r.total_cost_usd != null) {
    b.cost += r.total_cost_usd;
    b.hasCost = true;
  }
  b.errorTurns += r.error_turns;
  b.count += 1;
}

function bucketPassRate(b: Bucket): number | null {
  return b.total > 0 ? (b.passed / b.total) * 100 : null;
}

function bucketLatency(b: Bucket): number | null {
  return b.turns > 0 ? b.latencyMs / b.turns : null;
}

/** Wilson score interval over fractions (returns [low, high] in [0,1]). */
export function wilson(k: number, n: number, z = 1.96): [number, number] | null {
  if (n <= 0) return null;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half =
    (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

export type Kpis = {
  tuples: number;
  passed: number;
  total: number;
  passRate: number | null;
  failedTuples: number;
  errorTurns: number;
  latencyPerTurnMs: number | null;
  totalTokens: number;
  promptTokens: number;
  completionTokens: number;
  costUsd: number | null;
  recall: {
    passed: number;
    total: number;
    pct: number;
    ci95: [number, number] | null;
  } | null;
};

export function aggregateKpis(rows: RunRow[]): Kpis {
  let passed = 0;
  let total = 0;
  let failedTuples = 0;
  let errorTurns = 0;
  let latencyMs = 0;
  let turns = 0;
  let totalTokens = 0;
  let promptTokens = 0;
  let completionTokens = 0;
  let cost = 0;
  let hasCost = false;
  let recallPassed = 0;
  let recallTotal = 0;
  for (const r of rows) {
    passed += r.passed_assertions;
    total += r.total_assertions;
    if (r.failed_assertions > 0) failedTuples += 1;
    errorTurns += r.error_turns;
    latencyMs += r.total_latency_ms;
    turns += r.total_turns;
    totalTokens += r.total_tokens;
    promptTokens += r.prompt_tokens ?? 0;
    completionTokens += r.completion_tokens ?? 0;
    if (r.total_cost_usd != null) {
      cost += r.total_cost_usd;
      hasCost = true;
    }
    if ((r.retrieval_assertions_total ?? 0) > 0) {
      recallPassed += r.retrieval_assertions_passed ?? 0;
      recallTotal += r.retrieval_assertions_total ?? 0;
    }
  }
  const ci = recallTotal > 0 ? wilson(recallPassed, recallTotal) : null;
  return {
    tuples: rows.length,
    passed,
    total,
    passRate: total > 0 ? (passed / total) * 100 : null,
    failedTuples,
    errorTurns,
    latencyPerTurnMs: turns > 0 ? latencyMs / turns : null,
    totalTokens,
    promptTokens,
    completionTokens,
    costUsd: hasCost ? cost : null,
    recall:
      recallTotal > 0
        ? {
            passed: recallPassed,
            total: recallTotal,
            pct: (recallPassed / recallTotal) * 100,
            ci95: ci ? [ci[0] * 100, ci[1] * 100] : null,
          }
        : null,
  };
}

export type BarRow = {
  name: string;
  [key: string]: number | [number, number] | string | null;
};

function groupBuckets(
  rows: RunRow[],
  dim: SeriesDim,
): Map<string, Map<string, Bucket>> {
  const buckets = new Map<string, Map<string, Bucket>>();
  for (const r of rows) {
    const scenario = r.scenario_id;
    const series = seriesValue(r, dim);
    let bySeries = buckets.get(scenario);
    if (!bySeries) {
      bySeries = new Map();
      buckets.set(scenario, bySeries);
    }
    let bucket = bySeries.get(series);
    if (!bucket) {
      bucket = emptyBucket();
      bySeries.set(series, bucket);
    }
    addRow(bucket, r);
  }
  return buckets;
}

function buildBarData(
  rows: RunRow[],
  dim: SeriesDim,
  value: (b: Bucket) => number | null,
): { data: BarRow[]; series: string[] } {
  const series = distinctSeries(rows, dim);
  const scenarios = Array.from(new Set(rows.map((r) => r.scenario_id))).sort();
  const buckets = groupBuckets(rows, dim);
  const data: BarRow[] = scenarios.map((scenario) => {
    const row: BarRow = { name: scenario };
    const bySeries = buckets.get(scenario);
    for (const s of series) {
      const bucket = bySeries?.get(s);
      row[s] = bucket ? value(bucket) : null;
    }
    return row;
  });
  return { data, series };
}

export function aggregatePassRate(
  rows: RunRow[],
  dim: SeriesDim,
): { data: BarRow[]; series: string[] } {
  return buildBarData(rows, dim, bucketPassRate);
}

export function aggregateLatency(
  rows: RunRow[],
  dim: SeriesDim,
): { data: BarRow[]; series: string[] } {
  return buildBarData(rows, dim, bucketLatency);
}

/**
 * Retrieval recall (%) with pooled Wilson 95% CI, only for scenarios that
 * declare retrieval pins (`retrieval_assertions_total > 0`). Returns null when
 * the filtered rows contain no pins (chart is hidden).
 */
export function aggregateRecall(
  rows: RunRow[],
  dim: SeriesDim,
): { data: BarRow[]; series: string[] } | null {
  const withPins = rows.filter((r) => (r.retrieval_assertions_total ?? 0) > 0);
  if (withPins.length === 0) return null;
  const series = distinctSeries(withPins, dim);
  const scenarios = Array.from(new Set(withPins.map((r) => r.scenario_id))).sort();
  const buckets = groupBuckets(withPins, dim);
  const data: BarRow[] = scenarios.map((scenario) => {
    const row: BarRow = { name: scenario };
    const bySeries = buckets.get(scenario);
    for (const s of series) {
      const bucket = bySeries?.get(s);
      if (!bucket || bucket.recallTotal <= 0) {
        row[s] = null;
        row[`${s}__ci`] = null;
        continue;
      }
      const pct = (bucket.recallPassed / bucket.recallTotal) * 100;
      const ci = wilson(bucket.recallPassed, bucket.recallTotal);
      row[s] = pct;
      row[`${s}__ci`] = ci ? [ci[0] * 100, ci[1] * 100] : null;
    }
    return row;
  });
  return { data, series };
}

export type ScatterPoint = {
  x: number;
  y: number;
  z: number;
  label: string;
  scenario: string;
  series: string;
};

/** One bubble per (scenario × series): tokens (log x), pass rate (y), latency (size). */
export function scatterBySeries(
  rows: RunRow[],
  dim: SeriesDim,
): { series: string[]; points: Record<string, ScatterPoint[]> } {
  const series = distinctSeries(rows, dim);
  const buckets = groupBuckets(rows, dim);
  const points: Record<string, ScatterPoint[]> = {};
  for (const s of series) points[s] = [];
  for (const [scenario, bySeries] of buckets) {
    for (const [s, bucket] of bySeries) {
      const y = bucketPassRate(bucket);
      const z = bucketLatency(bucket);
      if (y == null || z == null || bucket.tokens <= 0) continue;
      points[s].push({
        x: bucket.tokens,
        y,
        z,
        label: `${scenario} · ${s}`,
        scenario,
        series: s,
      });
    }
  }
  return { series, points };
}

export type TokenProfileRow = { name: string; prompt: number; completion: number };

/** Stacked token profile (prompt vs completion) aggregated per series value. */
export function aggregateTokenProfile(
  rows: RunRow[],
  dim: SeriesDim,
): TokenProfileRow[] {
  const series = distinctSeries(rows, dim);
  const acc = new Map<string, { p: number; c: number }>();
  for (const r of rows) {
    const s = seriesValue(r, dim);
    const cur = acc.get(s) ?? { p: 0, c: 0 };
    cur.p += r.prompt_tokens ?? 0;
    cur.c += r.completion_tokens ?? 0;
    acc.set(s, cur);
  }
  return series.map((s) => ({
    name: s,
    prompt: acc.get(s)?.p ?? 0,
    completion: acc.get(s)?.c ?? 0,
  }));
}
