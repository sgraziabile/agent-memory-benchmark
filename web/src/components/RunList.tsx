"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import type { RunDirIndex } from "@/lib/types";
import { cx, formatFraction, formatTokens, formatUsd, shortLevel } from "@/lib/format";

export function RunList({ runs }: { runs: RunDirIndex[] }) {
  const router = useRouter();
  const [selected, setSelected] = useState<Set<string>>(new Set());

  const toggle = (dir: string) =>
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(dir)) next.delete(dir);
      else next.add(dir);
      return next;
    });

  const analyze = () => {
    if (selected.size === 0) return;
    const dirs = Array.from(selected).sort();
    router.push(`/compare?dirs=${encodeURIComponent(dirs.join(","))}`);
  };

  if (runs.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
        No hay corridas en <code className="rounded bg-zinc-900 px-1.5 py-0.5">outputs/runs/</code>.
        Lanzá una desde <Link href="/experiment" className="text-sky-400 hover:underline">Nueva corrida</Link>.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3">
        <p className="text-xs text-zinc-400">
          {runs.length} corridas · {selected.size} seleccionada(s) para comparar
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
            {runs.map((run) => (
              <tr
                key={run.dir}
                className={cx("hover:bg-zinc-900/60", selected.has(run.dir) && "bg-sky-950/30")}
              >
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
          </tbody>
        </table>
      </div>
    </div>
  );
}
