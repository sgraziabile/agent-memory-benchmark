"use client";

import { Fragment } from "react";
import { cx } from "@/lib/format";

type Props = {
  rows: string[];
  cols: string[];
  cell: (row: string, col: string) => { value: number | null; sub?: string };
};

function heatBg(value: number | null): string {
  if (value == null) return "bg-zinc-900 text-zinc-600";
  if (value >= 99.95) return "bg-emerald-600 text-white";
  if (value >= 85) return "bg-emerald-700/80 text-emerald-50";
  if (value >= 70) return "bg-lime-700/70 text-lime-50";
  if (value >= 50) return "bg-amber-600/80 text-amber-50";
  if (value >= 25) return "bg-orange-700/80 text-orange-50";
  return "bg-red-700/80 text-red-50";
}

/** Scenario × series matrix heatmap (pass rate in %). */
export function Heatmap({ rows, cols, cell }: Props) {
  if (rows.length === 0 || cols.length === 0) {
    return <p className="text-sm text-zinc-500">Sin datos para el heatmap.</p>;
  }
  return (
    <div className="overflow-auto scroll-thin">
      <div className="min-w-max">
        <div
          className="grid gap-1"
          style={{
            gridTemplateColumns: `230px repeat(${cols.length}, minmax(86px, 1fr))`,
          }}
        >
          <div />
          {cols.map((col) => (
            <div
              key={col}
              className="truncate px-1 pb-1 text-center text-[11px] font-medium text-zinc-400"
              title={col}
            >
              {col}
            </div>
          ))}
          {rows.map((row) => (
            <Fragment key={row}>
              <div
                className="truncate py-1 pr-2 text-right font-mono text-[11px] text-zinc-400"
                title={row}
              >
                {row}
              </div>
              {cols.map((col) => {
                const { value, sub } = cell(row, col);
                return (
                  <div
                    key={`${row}|${col}`}
                    title={`${row} · ${col}${sub ? ` — ${sub}` : ""}`}
                    className={cx(
                      "flex h-8 items-center justify-center rounded text-[11px] font-semibold tabular-nums",
                      heatBg(value),
                    )}
                  >
                    {value == null ? "–" : `${value.toFixed(0)}%`}
                  </div>
                );
              })}
            </Fragment>
          ))}
        </div>
      </div>
    </div>
  );
}
