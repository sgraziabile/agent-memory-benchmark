"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import type {
  RunSort,
  ScenarioGroup,
  ScenarioGroupPageResult,
  ScenarioRunEntry,
  ScenarioRunPageResult,
} from "@/lib/types";
import { SORT_OPTIONS } from "@/lib/run-query";
import { cx, formatFraction, formatTokens, formatUsd, shortLevel } from "@/lib/format";

const LBL = "block text-[10px] font-semibold uppercase tracking-wider text-zinc-500";

function EntryRow({
  entry,
  checked,
  onToggle,
}: {
  entry: ScenarioRunEntry;
  checked: boolean;
  onToggle: () => void;
}) {
  const scenarioHref = `/runs/${entry.dir}?scenario=${encodeURIComponent(entry.scenario_id)}`;
  return (
    <tr className={cx("hover:bg-zinc-900/60", checked && "bg-sky-950/30")}>
      <td className="px-3 py-2">
        <input
          type="checkbox"
          checked={checked}
          onChange={onToggle}
          className="h-3.5 w-3.5 accent-sky-500"
          aria-label={`Seleccionar corrida ${entry.dir} (${entry.scenario_id})`}
        />
      </td>
      <td className="px-2.5 py-2">
        <Link href={scenarioHref} className="font-mono text-[11px] text-sky-300 hover:underline">
          {entry.dir}
        </Link>
        {entry.lastTimestamp && (
          <div className="text-[10px] text-zinc-500">
            {entry.lastTimestamp.slice(0, 16).replace("T", " ")}
          </div>
        )}
      </td>
      <td className="px-2.5 py-2">
        <div className="flex max-w-[260px] flex-wrap gap-1">
          {entry.models.map((m) => (
            <span key={m} className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">{m}</span>
          ))}
        </div>
      </td>
      <td className="px-2.5 py-2">
        <div className="flex flex-wrap gap-1">
          {entry.levels.map((l) => (
            <span key={l} className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">{shortLevel(l)}</span>
          ))}
        </div>
      </td>
      <td className="px-2.5 py-2 text-zinc-400">{entry.prompts.join(", ")}</td>
      <td className="px-2.5 py-2 tabular-nums text-zinc-300">{entry.tupleCount}</td>
      <td
        className={cx(
          "px-2.5 py-2 font-semibold tabular-nums",
          (entry.passRate ?? 0) >= 0.999 ? "text-emerald-400" : (entry.passRate ?? 0) >= 0.5 ? "text-amber-300" : "text-red-400",
        )}
      >
        {entry.passRate == null ? "–" : formatFraction(entry.passRate)}
      </td>
      <td className="px-2.5 py-2 text-zinc-400">{entry.hasRecall ? "sí" : "–"}</td>
      <td className="px-2.5 py-2 tabular-nums text-zinc-300">{entry.errorTurns}</td>
      <td className="px-2.5 py-2 tabular-nums text-zinc-300">{formatTokens(entry.totalTokens)}</td>
      <td className="px-2.5 py-2 tabular-nums text-zinc-300">{formatUsd(entry.totalCostUsd)}</td>
      <td className="px-2.5 py-2">
        <div className="flex items-center gap-1.5">
          <Link
            href={scenarioHref}
            className="whitespace-nowrap rounded-md border border-zinc-700 px-2 py-1 text-[11px] text-zinc-300 hover:border-sky-500 hover:text-sky-300"
          >
            Ver escenario
          </Link>
          <Link
            href={`/runs/${entry.dir}`}
            title="Abrir la corrida completa (todos los escenarios)"
            className="whitespace-nowrap px-1 py-1 text-[11px] text-zinc-500 hover:text-zinc-300"
          >
            Corrida
          </Link>
        </div>
      </td>
    </tr>
  );
}

/**
 * Expanded content of one scenario: fetches its runs lazily
 * (`/api/runs?scenarioExact=...`) when the scenario is opened, and refetches
 * when the level filter or the sort criterion changes.
 */
function ScenarioRunsPanel({
  scenarioId,
  levels,
  sort,
  selected,
  onToggle,
  onSelectAll,
}: {
  scenarioId: string;
  levels: string[];
  sort: RunSort;
  selected: Set<string>;
  onToggle: (dir: string) => void;
  onSelectAll: (dirs: string[]) => void;
}) {
  const [entries, setEntries] = useState<ScenarioRunEntry[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);
  const levelsKey = levels.join(",");

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(null);
    const params = new URLSearchParams();
    params.set("scenarioExact", scenarioId);
    params.set("page", "0");
    params.set("pageSize", "100");
    params.set("sort", sort);
    if (levelsKey !== "") params.set("levels", levelsKey);
    fetch(`/api/runs?${params.toString()}`, { cache: "no-store" })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((data: ScenarioRunPageResult) => {
        if (!alive) return;
        setEntries(data.items);
        setLoading(false);
      })
      .catch((err) => {
        if (!alive) return;
        setError(`No se pudieron cargar las corridas (${String(err)}).`);
        setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [scenarioId, levelsKey, sort, reloadTick]);

  if (error) {
    return (
      <div className="flex flex-wrap items-center gap-3 px-4 py-4 text-xs text-red-400">
        {error}
        <button type="button" onClick={() => setReloadTick((t) => t + 1)} className="underline hover:text-red-300">
          Reintentar
        </button>
      </div>
    );
  }
  if (entries == null) {
    return <div className="px-4 py-4 text-xs text-zinc-500">Cargando corridas…</div>;
  }
  if (entries.length === 0) {
    return (
      <div className="px-4 py-4 text-xs text-zinc-500">
        Este escenario no tiene corridas con los niveles seleccionados.
      </div>
    );
  }
  return (
    <div className="space-y-2 px-3 pb-3 sm:px-4">
      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-[11px] text-zinc-500">
        <span>
          {entries.length} corrida(s){loading ? " · actualizando…" : ""}
        </span>
        <button
          type="button"
          onClick={() => onSelectAll(entries.map((e) => e.dir))}
          className="rounded-md border border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300 hover:border-sky-500 hover:text-sky-300"
        >
          Seleccionar todas ({entries.length})
        </button>
      </div>
      <div className="overflow-x-auto scroll-thin rounded-lg border border-zinc-800">
        <table className="w-full min-w-[1180px] text-left text-xs">
          <thead className="bg-zinc-900 text-[10px] uppercase tracking-wider text-zinc-400">
            <tr>
              <th className="w-8 px-3 py-2" />
              {["Corrida", "Modelos", "Niveles", "Prompt", "Tuplas", "Pass rate", "Recall", "Errores", "Tokens", "Costo", ""].map((h) => (
                <th key={h} className="whitespace-nowrap px-2.5 py-2 font-semibold">{h}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70">
            {entries.map((entry) => (
              <EntryRow
                key={`${entry.scenario_id}|${entry.dir}`}
                entry={entry}
                checked={selected.has(entry.dir)}
                onToggle={() => onToggle(entry.dir)}
              />
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function RunList({ initial }: { initial: ScenarioGroupPageResult }) {
  const router = useRouter();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [levelFilter, setLevelFilter] = useState<string[]>([]);
  const [sort, setSort] = useState<RunSort>("date_desc");
  const [scenarioInput, setScenarioInput] = useState("");
  const [scenarioQuery, setScenarioQuery] = useState("");
  const [groups, setGroups] = useState<ScenarioGroup[]>(initial.groups);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [page, setPage] = useState(initial.page);
  const [hasMore, setHasMore] = useState(initial.hasMore);
  const [total, setTotal] = useState(initial.total);
  const [allCount, setAllCount] = useState(initial.all);
  const [entriesTotal, setEntriesTotal] = useState(initial.entriesTotal);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const levels = initial.levels;

  const firstRender = useRef(true);
  const requestSeq = useRef(0);
  const loadingRef = useRef(false);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const pageSizeRef = useRef(initial.pageSize);

  // Debounce the scenario search box (250 ms).
  useEffect(() => {
    const timer = setTimeout(() => setScenarioQuery(scenarioInput.trim().toLowerCase()), 250);
    return () => clearTimeout(timer);
  }, [scenarioInput]);

  const loadGroups = useCallback(
    async (opts: { page: number; replace: boolean; levels: string[]; scenario: string }) => {
      const seq = ++requestSeq.current;
      loadingRef.current = true;
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams();
        params.set("page", String(opts.page));
        params.set("pageSize", String(pageSizeRef.current));
        if (opts.levels.length > 0) params.set("levels", opts.levels.join(","));
        if (opts.scenario !== "") params.set("scenario", opts.scenario);
        const res = await fetch(`/api/scenarios?${params.toString()}`, { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as ScenarioGroupPageResult;
        if (seq !== requestSeq.current) return; // superseded by a newer query
        setGroups((prev) => (opts.replace ? data.groups : [...prev, ...data.groups]));
        setPage(data.page);
        setHasMore(data.hasMore);
        setTotal(data.total);
        setAllCount(data.all);
        setEntriesTotal(data.entriesTotal);
        if (opts.replace) setExpanded(new Set());
      } catch (err) {
        if (seq === requestSeq.current) {
          setError(`No se pudieron cargar los escenarios (${String(err)}).`);
        }
      } finally {
        if (seq === requestSeq.current) {
          loadingRef.current = false;
          setLoading(false);
        }
      }
    },
    [],
  );

  // Re-query from page 0 whenever the level filter or the search changes.
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    void loadGroups({ page: 0, replace: true, levels: levelFilter, scenario: scenarioQuery });
  }, [levelFilter, scenarioQuery, loadGroups]);

  // Infinite scroll over the scenario list.
  useEffect(() => {
    const node = sentinelRef.current;
    if (!node || !hasMore) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting) && !loadingRef.current) {
          void loadGroups({ page: page + 1, replace: false, levels: levelFilter, scenario: scenarioQuery });
        }
      },
      { rootMargin: "400px 0px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [hasMore, page, levelFilter, scenarioQuery, loadGroups]);

  const toggleScenario = (scenarioId: string) =>
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(scenarioId)) next.delete(scenarioId);
      else next.add(scenarioId);
      return next;
    });

  const toggleRun = (dir: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(dir)) next.delete(dir);
      else next.add(dir);
      return next;
    });

  const selectAllRuns = (dirs: string[]) =>
    setSelected((prev) => new Set([...prev, ...dirs]));

  const toggleLevel = (level: string) =>
    setLevelFilter((prev) =>
      prev.includes(level) ? prev.filter((l) => l !== level) : [...prev, level],
    );

  const retry = () => {
    if (groups.length === 0) {
      void loadGroups({ page: 0, replace: true, levels: levelFilter, scenario: scenarioQuery });
    } else {
      void loadGroups({ page: page + 1, replace: false, levels: levelFilter, scenario: scenarioQuery });
    }
  };

  const analyze = () => {
    if (selected.size === 0) return;
    const dirs = Array.from(selected).sort();
    router.push(`/compare?dirs=${encodeURIComponent(dirs.join(","))}`);
  };

  const list = (
    <div className="space-y-2">
      {groups.map((group) => {
        const isOpen = expanded.has(group.scenario_id);
        return (
          <section
            key={group.scenario_id}
            className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/30"
          >
            <button
              type="button"
              onClick={() => toggleScenario(group.scenario_id)}
              aria-expanded={isOpen}
              className="flex w-full flex-wrap items-center gap-2 px-4 py-3 text-left transition-colors hover:bg-zinc-900/70"
            >
              <span className="w-4 text-[11px] text-zinc-400">{isOpen ? "▾" : "▸"}</span>
              <span className="font-mono text-[13px] font-semibold text-zinc-100">
                {group.scenario_id}
              </span>
              {group.scenario_name && (
                <span className="hidden text-[11px] text-zinc-400 xl:inline">
                  {group.scenario_name}
                </span>
              )}
              {(group.theme || group.category) && (
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">
                  {group.theme ?? "—"}/{group.category ?? "—"}
                </span>
              )}
              <span className="ml-auto flex items-center gap-2 text-[11px] text-zinc-500">
                <span className="flex flex-wrap gap-1">
                  {group.levels.map((l) => (
                    <span
                      key={l}
                      className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300"
                    >
                      {shortLevel(l)}
                    </span>
                  ))}
                </span>
                <span>{group.runCount} corrida(s)</span>
              </span>
            </button>
            {isOpen && (
              <div className="border-t border-zinc-800">
                <ScenarioRunsPanel
                  scenarioId={group.scenario_id}
                  levels={levelFilter}
                  sort={sort}
                  selected={selected}
                  onToggle={toggleRun}
                  onSelectAll={selectAllRuns}
                />
              </div>
            )}
          </section>
        );
      })}
      {groups.length === 0 && !loading && (
        <div className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
          Sin escenarios para el filtro/búsqueda actual.
        </div>
      )}
    </div>
  );

  if (allCount === 0) {
    return (
      <div className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
        No hay corridas en <code className="rounded bg-zinc-900 px-1.5 py-0.5">outputs/runs/</code>.
        Lanzá una desde <Link href="/experiment" className="text-sky-400 hover:underline">Nueva corrida</Link>.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
        <div>
          <span className={LBL}>Filtrar por nivel</span>
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {levels.map((lvl) => {
              const active = levelFilter.includes(lvl);
              return (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => toggleLevel(lvl)}
                  aria-pressed={active}
                  title={lvl}
                  className={cx(
                    "rounded-md border px-2.5 py-1 font-mono text-[11px] transition-colors",
                    active
                      ? "border-sky-500/60 bg-sky-500/20 text-sky-200"
                      : "border-zinc-700 bg-zinc-900 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200",
                  )}
                >
                  {shortLevel(lvl)}
                </button>
              );
            })}
            {levelFilter.length > 0 && (
              <button
                type="button"
                onClick={() => setLevelFilter([])}
                className="ml-1 rounded-md border border-zinc-700 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-zinc-500"
              >
                Limpiar niveles
              </button>
            )}
          </div>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <label className="block">
            <span className={LBL}>Buscar escenario</span>
            <input
              value={scenarioInput}
              onChange={(e) => setScenarioInput(e.target.value)}
              placeholder="ej. entity_binding"
              className="mt-1 block w-52 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-500"
            />
          </label>
          <label className="block">
            <span className={LBL}>Ordenar corridas</span>
            <select
              value={sort}
              onChange={(e) => setSort(e.target.value as RunSort)}
              className="mt-1 block min-w-[230px] rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-500"
            >
              {SORT_OPTIONS.map((option) => (
                <option key={option.key} value={option.key}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
        <p className="text-xs text-zinc-400">
          Mostrando {groups.length} de {total} escenario(s) · {entriesTotal} corrida(s)
          {scenarioQuery !== "" ? ` · búsqueda: "${scenarioQuery}"` : ""}
          {levelFilter.length > 0 ? ` · nivel: ${levelFilter.map(shortLevel).join(", ")}` : ""} ·{" "}
          {allCount} escenario(s) en total · {selected.size} corrida(s) seleccionada(s)
        </p>
        <div className="flex items-center gap-2">
          {selected.size > 0 && (
            <button
              type="button"
              onClick={() => setSelected(new Set())}
              className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:border-zinc-500"
            >
              Limpiar
            </button>
          )}
          <button
            type="button"
            onClick={analyze}
            disabled={selected.size === 0}
            className="rounded-md bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-sky-500 disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500"
          >
            Analizar selección ({selected.size})
          </button>
        </div>
      </div>

      {list}

      <div ref={sentinelRef} className="h-1" aria-hidden="true" />
      <div className="flex items-center justify-center pb-2 text-[11px] text-zinc-500">
        {loading ? (
          <span>Cargando más escenarios…</span>
        ) : error ? (
          <span className="text-red-400">
            {error}{" "}
            <button type="button" onClick={retry} className="underline hover:text-red-300">
              Reintentar
            </button>
          </span>
        ) : hasMore ? (
          <span>Desplazate hacia abajo para cargar más escenarios…</span>
        ) : (
          <span>— fin · {groups.length} de {total} escenarios —</span>
        )}
      </div>
    </div>
  );
}




