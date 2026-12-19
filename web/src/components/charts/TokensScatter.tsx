"use client";

import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { ScatterPoint } from "@/lib/aggregate";
import { formatTokens } from "@/lib/format";
import { axisLine, axisTick, compactNumber, gridStroke } from "./common";

type Props = {
  series: string[];
  points: Record<string, ScatterPoint[]>;
  colors: Record<string, string>;
  height?: number;
};

function PointTooltip({ active, payload }: any) {
  if (!active || !payload?.length) return null;
  const p = payload[0]?.payload as ScatterPoint | undefined;
  if (!p) return null;
  return (
    <div className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-200 shadow-xl">
      <div className="mb-1 font-medium text-zinc-100">{p.label}</div>
      <div>
        Pass rate: <span className="font-semibold">{p.y.toFixed(1)}%</span>
      </div>
      <div>
        Tokens: <span className="font-semibold">{formatTokens(p.x)}</span>
      </div>
      <div>
        Latencia: <span className="font-semibold">{Math.round(p.z)} ms/turno</span>
      </div>
    </div>
  );
}

/** Pass rate vs total tokens (log x); bubble size = avg latency per turn. */
export function TokensScatter({ series, points, colors, height = 340 }: Props) {
  const xs = series
    .flatMap((s) => (points[s] ?? []).map((p) => p.x))
    .filter((x) => Number.isFinite(x) && x > 0);
  if (xs.length === 0) {
    return <p className="text-sm text-zinc-500">Sin datos de tokens.</p>;
  }
  // Log scale cannot take 0 or a degenerate domain: pad it explicitly so a
  // single-point run (1 scenario × 1 series) still renders.
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const xDomain: [number, number] =
    minX === maxX ? [minX / 1.5, maxX * 1.5] : [minX / 1.3, maxX * 1.3];
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 12, right: 20, bottom: 28, left: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
        <XAxis
          type="number"
          dataKey="x"
          name="Tokens"
          scale="log"
          domain={xDomain}
          tickFormatter={(v) => compactNumber(Number(v))}
          tick={axisTick}
          axisLine={axisLine}
          tickLine={false}
          label={{
            value: "Total tokens (escala log)",
            position: "insideBottom",
            offset: -16,
            fill: "#a1a1aa",
            fontSize: 11,
          }}
        />
        <YAxis
          type="number"
          dataKey="y"
          name="Pass rate"
          domain={[0, 100]}
          unit="%"
          tick={axisTick}
          axisLine={axisLine}
          tickLine={false}
          width={46}
        />
        <ZAxis type="number" dataKey="z" name="Latencia (ms/turno)" range={[50, 420]} />
        <Tooltip content={<PointTooltip />} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {series.map((s) => (
          <Scatter
            key={s}
            name={s}
            data={points[s] ?? []}
            fill={colors[s] ?? "#56B4E9"}
            fillOpacity={0.8}
            stroke="#09090b"
            strokeWidth={1}
            isAnimationActive={false}
          />
        ))}
      </ScatterChart>
    </ResponsiveContainer>
  );
}
