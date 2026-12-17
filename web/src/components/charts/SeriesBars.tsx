"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { axisLine, axisTick, compactNumber, gridStroke, tooltipProps } from "./common";

type Props = {
  data: Array<Record<string, any>>;
  series: string[];
  colors: Record<string, string>;
  height?: number;
  yMax?: number;
  unit?: "%" | "ms";
  withCi?: boolean;
};

/** Grouped bars: pass rate (%) or latency (ms) per scenario × series. */
export function SeriesBars({
  data,
  series,
  colors,
  height = 340,
  yMax,
  unit = "%",
  withCi = false,
}: Props) {
  if (data.length === 0 || series.length === 0) {
    return <p className="text-sm text-zinc-500">Sin datos para graficar.</p>;
  }
  const format = (v: number) =>
    unit === "%" ? `${v.toFixed(1)}%` : `${Math.round(v).toLocaleString("es-AR")} ms`;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart
        data={data}
        margin={{ top: 8, right: 12, bottom: withCi ? 96 : 96, left: 4 }}
        barCategoryGap="18%"
      >
        <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} vertical={false} />
        <XAxis
          dataKey="name"
          angle={-32}
          textAnchor="end"
          interval={0}
          height={96}
          tick={axisTick}
          tickLine={false}
          axisLine={axisLine}
        />
        <YAxis
          domain={yMax != null ? [0, yMax] : ["auto", "auto"]}
          tick={axisTick}
          tickFormatter={(v) => (unit === "%" ? `${v}%` : compactNumber(Number(v)))}
          width={56}
          axisLine={axisLine}
          tickLine={false}
        />
        <Tooltip
          {...tooltipProps}
          formatter={(value: any, name: any) => [format(Number(value)), String(name)]}
          cursor={{ fill: "rgba(255,255,255,0.04)" }}
        />
        <Legend wrapperStyle={{ fontSize: 11, paddingTop: 4 }} />
        {series.map((s) => (
          <Bar
            key={s}
            dataKey={s}
            name={s}
            fill={colors[s] ?? "#56B4E9"}
            radius={[2, 2, 0, 0]}
            isAnimationActive={false}
            maxBarSize={44}
          >
            {withCi && (
              <ErrorBar
                dataKey={`${s}__ci`}
                width={4}
                strokeWidth={1.5}
                stroke="#e4e4e7"
                direction="y"
              />
            )}
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
