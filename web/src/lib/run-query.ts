import type { RunDirIndex, RunPageResult, RunSort } from "./types";

/**
 * Pure query helpers over the run index (filter by level, sort, paginate).
 * Shared by the server page (initial page), the `/api/runs` route handler
 * (subsequent pages for infinite scroll) and the client component (sort
 * options). No Node imports: safe to bundle into client code.
 */

const LEVEL_RANK: Record<string, number> = {
  level_0_reactive: 0,
  level_1_working_memory: 1,
  level_2_episodic_rag: 2,
  level_2b_agentic_rag: 3,
};

export const RUN_PAGE_SIZE_DEFAULT = 20;
export const RUN_PAGE_SIZE_MAX = 100;

export const SORT_OPTIONS: { key: RunSort; label: string }[] = [
  { key: "date_desc", label: "Fecha ↓ (más recientes primero)" },
  { key: "date_asc", label: "Fecha ↑ (más antiguas primero)" },
  { key: "pass_desc", label: "Pass rate ↓" },
  { key: "pass_asc", label: "Pass rate ↑" },
  { key: "level_asc", label: "Nivel (L0 → L2b)" },
  { key: "tuples_desc", label: "Tuplas ↓" },
  { key: "scenarios_desc", label: "Escenarios ↓" },
  { key: "tokens_desc", label: "Tokens ↓" },
  { key: "cost_desc", label: "Costo ↓" },
  { key: "errors_desc", label: "Turnos con error ↓" },
];

export function isRunSort(value: string): value is RunSort {
  return SORT_OPTIONS.some((option) => option.key === value);
}

function levelRank(level: string): number {
  return level in LEVEL_RANK ? LEVEL_RANK[level] : 50;
}

/** Highest persistence level touched by the run (L0 → L2b → unknown). */
export function highestLevelRank(run: RunDirIndex): number {
  return run.levels.reduce((max, level) => Math.max(max, levelRank(level)), -1);
}

export function allLevels(index: RunDirIndex[]): string[] {
  const set = new Set<string>();
  for (const run of index) {
    for (const level of run.levels) set.add(level);
  }
  return Array.from(set).sort(
    (a, b) => levelRank(a) - levelRank(b) || a.localeCompare(b),
  );
}

function toFiniteInt(value: unknown, fallback: number): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

function numericSortValue(run: RunDirIndex, sort: RunSort): number | null {
  switch (sort) {
    case "pass_desc":
    case "pass_asc":
      return run.passRate;
    case "tuples_desc":
      return run.tupleCount;
    case "scenarios_desc":
      return run.scenarioCount;
    case "tokens_desc":
      return run.totalTokens;
    case "cost_desc":
      return run.totalCostUsd;
    case "errors_desc":
      return run.errorTurns;
    case "level_asc":
      return highestLevelRank(run);
    default:
      return null;
  }
}

function sortRuns(runs: RunDirIndex[], sort: RunSort): RunDirIndex[] {
  const byDateDesc = (a: RunDirIndex, b: RunDirIndex) => b.dir.localeCompare(a.dir);
  if (sort === "date_desc") return [...runs].sort(byDateDesc);
  if (sort === "date_asc") return [...runs].sort((a, b) => a.dir.localeCompare(b.dir));
  const direction = sort === "level_asc" || sort.endsWith("_asc") ? 1 : -1;
  return [...runs].sort((a, b) => {
    const va = numericSortValue(a, sort);
    const vb = numericSortValue(b, sort);
    if (va == null && vb == null) return byDateDesc(a, b);
    if (va == null) return 1; // nulls last regardless of direction
    if (vb == null) return -1;
    if (va !== vb) return va < vb ? -direction : direction;
    return byDateDesc(a, b);
  });
}

export type RunQueryInput = {
  levels?: string[];
  sort?: string;
  page?: number | string;
  pageSize?: number | string;
};

/**
 * Filter the run index by level (a run matches if it contains ANY of the
 * selected levels), sort it and return one page plus the totals needed by
 * the infinite-scroll UI.
 */
export function queryRunIndex(
  index: RunDirIndex[],
  query: RunQueryInput = {},
): RunPageResult {
  const levels = allLevels(index);
  const selected = Array.isArray(query.levels)
    ? Array.from(new Set(query.levels.filter((l) => levels.includes(l))))
    : [];
  const sort: RunSort =
    query.sort && isRunSort(query.sort) ? query.sort : "date_desc";
  const pageSize = Math.min(
    RUN_PAGE_SIZE_MAX,
    Math.max(1, toFiniteInt(query.pageSize, RUN_PAGE_SIZE_DEFAULT)),
  );
  const page = Math.max(0, toFiniteInt(query.page, 0));
  const filtered =
    selected.length > 0
      ? index.filter((run) => run.levels.some((l) => selected.includes(l)))
      : index;
  const sorted = sortRuns(filtered, sort);
  const start = page * pageSize;
  const items = sorted.slice(start, start + pageSize);
  return {
    items,
    page,
    pageSize,
    total: sorted.length,
    all: index.length,
    hasMore: start + items.length < sorted.length,
    levels,
  };
}
