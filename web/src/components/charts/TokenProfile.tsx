"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TokenProfileRow } from "@/lib/aggregate";
import { formatTokens } from "@/lib/format";
import { axisLine, axisTick, gridStroke, tooltipProps } from "./common";

/** Stacked prompt/completion token profile per series value. */
export function TokenProfile({
  data,
  height = 340,
}: {
  data: TokenProfileRow[];
  height?: number;
}) {
  const rows = data.filter((d) => d.prompt + d.completion > 0);
  if (rows.length === 0) {
    return <p className="text-sm text-zinc-500">Sin tokens registrados.</p>;
  }
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 70, left: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
        <XAxis
          dataKey="name"
          angle={-32}
          textAnchor="end"
          interval={0}
          height={70}
          tick={axisTick}
          tickLine={false}
          axisLine={axisLine}
        />
        <YAxis
          tickFormatter={(v) => formatTokens(Number(v))}
          tick={axisTick}
          tickLine={false}
          axisLine={axisLine}
          width={58}
        />
        <Tooltip
          {...tooltipProps}
          formatter={(value: any, name: any) => [formatTokens(Number(value)), String(name)]}
          cursor={{ fill: "rgba(255,255,255,0.04)" }}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Bar
          dataKey="prompt"
          name="Prompt tokens"
          stackId="t"
          fill="#56B4E9"
          isAnimationActive={false}
          maxBarSize={56}
        />
        <Bar
          dataKey="completion"
          name="Completion tokens"
          stackId="t"
          fill="#E69F00"
          isAnimationActive={false}
          maxBarSize={56}
          radius={[2, 2, 0, 0]}
        />
      </BarChart>
    </ResponsiveContainer>
  );
}
