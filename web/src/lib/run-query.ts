import type {
  ScenarioGroup,
  ScenarioGroupPageResult,
  ScenarioRunEntry,
  ScenarioRunPageResult,
  RunSort,
} from "./types";

/**
 * Pure query helpers over the scenario-grouped run index: level filter,
 * scenario search, sorting inside scenario groups, pagination. Shared by the
 * server page (initial page), `/api/runs` (subsequent infinite-scroll pages)
 * and the client component (sort options). No Node imports: client-safe.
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
  { key: "pass_desc", label: "Pass rate ↓ (escenario)" },
  { key: "pass_asc", label: "Pass rate ↑ (escenario)" },
  { key: "level_asc", label: "Nivel (L0 → L2b)" },
  { key: "tuples_desc", label: "Tuplas ↓ (escenario)" },
  { key: "tokens_desc", label: "Tokens ↓ (escenario)" },
  { key: "cost_desc", label: "Costo ↓ (escenario)" },
  { key: "errors_desc", label: "Turnos con error ↓ (escenario)" },
];

export function isRunSort(value: string): value is RunSort {
  return SORT_OPTIONS.some((option) => option.key === value);
}

function levelRank(level: string): number {
  return level in LEVEL_RANK ? LEVEL_RANK[level] : 50;
}

function highestLevelRank(levels: string[]): number {
  return levels.reduce((max, level) => Math.max(max, levelRank(level)), -1);
}

export function allLevels(entries: ScenarioRunEntry[]): string[] {
  const set = new Set<string>();
  for (const entry of entries) {
    for (const level of entry.levels) set.add(level);
  }
  return Array.from(set).sort(
    (a, b) => levelRank(a) - levelRank(b) || a.localeCompare(b),
  );
}

function toFiniteInt(value: unknown, fallback: number): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

function numericSortValue(entry: ScenarioRunEntry, sort: RunSort): number | null {
  switch (sort) {
    case "pass_desc":
    case "pass_asc":
      return entry.passRate;
    case "tuples_desc":
      return entry.tupleCount;
    case "tokens_desc":
      return entry.totalTokens;
    case "cost_desc":
      return entry.totalCostUsd;
    case "errors_desc":
      return entry.errorTurns;
    case "level_asc":
      return highestLevelRank(entry.levels);
    default:
      return null;
  }
}

function byDateDesc(a: ScenarioRunEntry, b: ScenarioRunEntry): number {
  return b.dir.localeCompare(a.dir);
}

/**
 * Sort entries: scenario groups stay together (alphabetical by scenario_id)
 * and the chosen criterion orders the runs INSIDE each group.
 */
function sortEntries(entries: ScenarioRunEntry[], sort: RunSort): ScenarioRunEntry[] {
  const compareWithin = (a: ScenarioRunEntry, b: ScenarioRunEntry): number => {
    if (sort === "date_desc") return byDateDesc(a, b);
    if (sort === "date_asc") return a.dir.localeCompare(b.dir);
    const direction = sort === "level_asc" || sort.endsWith("_asc") ? 1 : -1;
    const va = numericSortValue(a, sort);
    const vb = numericSortValue(b, sort);
    if (va == null && vb == null) return byDateDesc(a, b);
    if (va == null) return 1; // nulls last regardless of direction
    if (vb == null) return -1;
    if (va !== vb) return va < vb ? -direction : direction;
    return byDateDesc(a, b);
  };
  return [...entries].sort((a, b) => {
    const byScenario = a.scenario_id.localeCompare(b.scenario_id);
    if (byScenario !== 0) return byScenario;
    return compareWithin(a, b);
  });
}

export type ScenarioRunQueryInput = {
  levels?: string[];
  /** Substring filter over `scenario_id` (case-insensitive). */
  scenario?: string;
  /** Exact scenario filter (used to load one expanded scenario's runs). */
  scenarioExact?: string;
  sort?: string;
  page?: number | string;
  pageSize?: number | string;
};

/**
 * Filter (level + scenario search), sort (scenario groups, criterion inside
 * each group) and paginate the scenario-grouped entries, returning the counts
 * needed by the infinite-scroll UI (including per-scenario totals).
 */
export function queryScenarioRunIndex(
  entries: ScenarioRunEntry[],
  query: ScenarioRunQueryInput = {},
): ScenarioRunPageResult {
  const levels = allLevels(entries);
  const selected = Array.isArray(query.levels)
    ? Array.from(new Set(query.levels.filter((l) => levels.includes(l))))
    : [];
  const scenarioQuery = (query.scenario ?? "").trim().toLowerCase();
  const sort: RunSort =
    query.sort && isRunSort(query.sort) ? query.sort : "date_desc";
  const pageSize = Math.min(
    RUN_PAGE_SIZE_MAX,
    Math.max(1, toFiniteInt(query.pageSize, RUN_PAGE_SIZE_DEFAULT)),
  );
  const page = Math.max(0, toFiniteInt(query.page, 0));
  const filtered = entries.filter((entry) => {
    if (selected.length > 0 && !entry.levels.some((l) => selected.includes(l))) {
      return false;
    }
    if (scenarioQuery !== "" && !entry.scenario_id.toLowerCase().includes(scenarioQuery)) {
      return false;
    }
    if (query.scenarioExact && entry.scenario_id !== query.scenarioExact) {
      return false;
    }
    return true;
  });
  const scenarioTotals: Record<string, number> = {};
  for (const entry of filtered) {
    scenarioTotals[entry.scenario_id] = (scenarioTotals[entry.scenario_id] ?? 0) + 1;
  }
  const sorted = sortEntries(filtered, sort);
  const start = page * pageSize;
  const items = sorted.slice(start, start + pageSize);
  return {
    items,
    page,
    pageSize,
    total: sorted.length,
    all: entries.length,
    hasMore: start + items.length < sorted.length,
    levels,
    scenarioTotals,
  };
}

export type ScenarioGroupQueryInput = {
  levels?: string[];
  /** Substring filter over `scenario_id` (case-insensitive). */
  scenario?: string;
  page?: number | string;
  pageSize?: number | string;
};

/**
 * Collapsed scenario headers for the expandable run list: one group per
 * scenario matching the level / search filters, with its run count, levels
 * seen and newest run dir. Paginated over scenarios; the runs themselves are
 * fetched per scenario when the user expands it (`scenarioExact`).
 */
export function queryScenarioGroups(
  entries: ScenarioRunEntry[],
  query: ScenarioGroupQueryInput = {},
): ScenarioGroupPageResult {
  const levels = allLevels(entries);
  const selected = Array.isArray(query.levels)
    ? Array.from(new Set(query.levels.filter((l) => levels.includes(l))))
    : [];
  const scenarioQuery = (query.scenario ?? "").trim().toLowerCase();
  const pageSize = Math.min(
    RUN_PAGE_SIZE_MAX,
    Math.max(1, toFiniteInt(query.pageSize, RUN_PAGE_SIZE_DEFAULT)),
  );
  const page = Math.max(0, toFiniteInt(query.page, 0));
  const filtered = entries.filter((entry) => {
    if (selected.length > 0 && !entry.levels.some((l) => selected.includes(l))) {
      return false;
    }
    if (scenarioQuery !== "" && !entry.scenario_id.toLowerCase().includes(scenarioQuery)) {
      return false;
    }
    return true;
  });
  const levelSets = new Map<string, Set<string>>();
  const groups = new Map<string, ScenarioGroup>();
  for (const entry of filtered) {
    let group = groups.get(entry.scenario_id);
    if (!group) {
      group = {
        scenario_id: entry.scenario_id,
        scenario_name: entry.scenario_name,
        theme: entry.theme,
        category: entry.category,
        runCount: 0,
        levels: [],
        lastDir: null,
        lastTimestamp: null,
      };
      groups.set(entry.scenario_id, group);
      levelSets.set(entry.scenario_id, new Set());
    }
    group.runCount += 1;
    const set = levelSets.get(entry.scenario_id);
    if (set) {
      for (const level of entry.levels) set.add(level);
    }
    if (group.lastDir == null || entry.dir > group.lastDir) {
      group.lastDir = entry.dir;
      group.lastTimestamp = entry.lastTimestamp;
    }
  }
  for (const group of groups.values()) {
    const set = levelSets.get(group.scenario_id);
    group.levels = set
      ? Array.from(set).sort((a, b) => levelRank(a) - levelRank(b) || a.localeCompare(b))
      : [];
  }
  const sortedGroups = Array.from(groups.values()).sort((a, b) =>
    a.scenario_id.localeCompare(b.scenario_id),
  );
  const allScenarios = new Set(entries.map((entry) => entry.scenario_id)).size;
  const start = page * pageSize;
  const slice = sortedGroups.slice(start, start + pageSize);
  return {
    groups: slice,
    page,
    pageSize,
    total: sortedGroups.length,
    all: allScenarios,
    hasMore: start + slice.length < sortedGroups.length,
    levels,
    entriesTotal: filtered.length,
  };
}


