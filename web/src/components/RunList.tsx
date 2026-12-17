"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import type { RunDirIndex, RunPageResult, RunSort } from "@/lib/types";
import { SORT_OPTIONS } from "@/lib/run-query";
import { cx, formatFraction, formatTokens, formatUsd, shortLevel } from "@/lib/format";

const LBL = "block text-[10px] font-semibold uppercase tracking-wider text-zinc-500";

export function RunList({ initial }: { initial: RunPageResult }) {
  const router = useRouter();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [levelFilter, setLevelFilter] = useState<string[]>([]);
  const [sort, setSort] = useState<RunSort>("date_desc");
  const [items, setItems] = useState<RunDirIndex[]>(initial.items);
  const [page, setPage] = useState(initial.page);
  const [hasMore, setHasMore] = useState(initial.hasMore);
  const [total, setTotal] = useState(initial.total);
  const [allCount, setAllCount] = useState(initial.all);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const levels = initial.levels;

  const firstRender = useRef(true);
  const requestSeq = useRef(0);
  const loadingRef = useRef(false);
  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const pageSizeRef = useRef(initial.pageSize);

  const loadPage = useCallback(
    async (opts: { page: number; replace: boolean; levels: string[]; sort: RunSort }) => {
      const seq = ++requestSeq.current;
      loadingRef.current = true;
      setLoading(true);
      setError(null);
      try {
        const params = new URLSearchParams();
        params.set("page", String(opts.page));
        params.set("pageSize", String(pageSizeRef.current));
        params.set("sort", opts.sort);
        if (opts.levels.length > 0) params.set("levels", opts.levels.join(","));
        const res = await fetch(`/api/runs?${params.toString()}`, { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as RunPageResult;
        if (seq !== requestSeq.current) return; // superseded by a newer query
        setItems((prev) => (opts.replace ? data.items : [...prev, ...data.items]));
        setPage(data.page);
        setHasMore(data.hasMore);
        setTotal(data.total);
        setAllCount(data.all);
      } catch (err) {
        if (seq === requestSeq.current) {
          setError(`No se pudieron cargar las corridas (${String(err)}).`);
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

  // Re-query from page 0 whenever the level filter or the sort criterion changes.
  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    void loadPage({ page: 0, replace: true, levels: levelFilter, sort });
  }, [levelFilter, sort, loadPage]);

  // Infinite scroll: fetch the next page when the sentinel enters the viewport.
  useEffect(() => {
    const node = sentinelRef.current;
    if (!node || !hasMore) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting) && !loadingRef.current) {
          void loadPage({ page: page + 1, replace: false, levels: levelFilter, sort });
        }
      },
      { rootMargin: "400px 0px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [hasMore, page, levelFilter, sort, loadPage]);

  const toggle = (dir: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(dir)) next.delete(dir);
      else next.add(dir);
      return next;
    });

  const toggleLevel = (level: string) =>
    setLevelFilter((prev) =>
      prev.includes(level) ? prev.filter((l) => l !== level) : [...prev, level],
    );

  const retry = () => {
    if (items.length === 0) {
      void loadPage({ page: 0, replace: true, levels: levelFilter, sort });
    } else {
      void loadPage({ page: page + 1, replace: false, levels: levelFilter, sort });
    }
  };

  const analyze = () => {
    if (selected.size === 0) return;
    const dirs = Array.from(selected).sort();
    router.push(`/compare?dirs=${encodeURIComponent(dirs.join(","))}`);
  };

  const table = (
    <div className="overflow-x-auto scroll-thin rounded-xl border border-zinc-800">
      <table className="w-full min-w-[1040px] text-left text-xs">
        <thead className="bg-zinc-900 text-[10px] uppercase tracking-wider text-zinc-400">
          <tr>
            <th className="w-8 px-3 py-2" />
            {["Corrida", "Tuplas", "Esc.", "Modelos", "Niveles", "Pass rate", "Recall", "Errores", "Tokens", "Costo", ""].map((h) => (
              <th key={h} className="whitespace-nowrap px-2.5 py-2 font-semibold">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-800/70">
          {items.map((run) => (
            <tr key={run.dir} className={cx("hover:bg-zinc-900/60", selected.has(run.dir) && "bg-sky-950/30")}>
              <td className="px-3 py-2">
                <input
                  type="checkbox"
                  checked={selected.has(run.dir)}
                  onChange={() => toggle(run.dir)}
                  className="h-3.5 w-3.5 accent-sky-500"
                  aria-label={`Seleccionar corrida ${run.dir}`}
                />
              </td>
              <td className="px-2.5 py-2">
                <Link href={`/runs/${run.dir}`} className="font-mono text-[11px] text-sky-300 hover:underline">
                  {run.dir}
                </Link>
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{run.tupleCount}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{run.scenarioCount}</td>
              <td className="px-2.5 py-2">
                <div className="flex max-w-[320px] flex-wrap gap-1">
                  {run.models.map((m) => (
                    <span key={m} className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300">{m}</span>
                  ))}
                </div>
              </td>
              <td className="px-2.5 py-2">
                <div className="flex flex-wrap gap-1">
                  {run.levels.map((l) => (
                    <span key={l} className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">{shortLevel(l)}</span>
                  ))}
                </div>
              </td>
              <td
                className={cx(
                  "px-2.5 py-2 font-semibold tabular-nums",
                  (run.passRate ?? 0) >= 0.999 ? "text-emerald-400" : (run.passRate ?? 0) >= 0.5 ? "text-amber-300" : "text-red-400",
                )}
              >
                {formatFraction(run.passRate)}
              </td>
              <td className="px-2.5 py-2 text-zinc-400">{run.hasRecall ? "sí" : "–"}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{run.errorTurns}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{formatTokens(run.totalTokens)}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{formatUsd(run.totalCostUsd)}</td>
              <td className="px-2.5 py-2">
                <Link
                  href={`/runs/${run.dir}`}
                  className="whitespace-nowrap rounded-md border border-zinc-700 px-2 py-1 text-[11px] text-zinc-300 hover:border-sky-500 hover:text-sky-300"
                >
                  Abrir
                </Link>
              </td>
            </tr>
          ))}
          {items.length === 0 && !loading && (
            <tr>
              <td colSpan={12} className="px-3 py-6 text-center text-zinc-500">
                Ninguna corrida usa el/los nivel(es) seleccionado(s).
              </td>
            </tr>
          )}
        </tbody>
      </table>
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
        <label className="block">
          <span className={LBL}>Ordenar por</span>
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

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
        <p className="text-xs text-zinc-400">
          Mostrando {items.length} de {total} corrida(s)
          {levelFilter.length > 0 ? ` · filtro: ${levelFilter.map(shortLevel).join(", ")}` : ""} ·{" "}
          {allCount} en total · {selected.size} seleccionada(s) para comparar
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

      {table}

      <div ref={sentinelRef} className="h-1" aria-hidden="true" />
      <div className="flex items-center justify-center pb-2 text-[11px] text-zinc-500">
        {loading ? (
          <span>Cargando más corridas…</span>
        ) : error ? (
          <span className="text-red-400">
            {error}{" "}
            <button type="button" onClick={retry} className="underline hover:text-red-300">
              Reintentar
            </button>
          </span>
        ) : hasMore ? (
          <span>Desplazate hacia abajo para cargar más…</span>
        ) : (
          <span>— fin · {items.length} de {total} corridas —</span>
        )}
      </div>
    </div>
  );
}


