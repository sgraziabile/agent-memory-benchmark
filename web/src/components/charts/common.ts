export const tooltipProps = {
  contentStyle: {
    backgroundColor: "#18181b",
    border: "1px solid #3f3f46",
    borderRadius: 8,
    fontSize: 12,
  },
  labelStyle: { color: "#e4e4e7", marginBottom: 4 },
  itemStyle: { color: "#e4e4e7" },
} as const;

export const axisTick = { fontSize: 10, fill: "#a1a1aa" } as const;
export const axisLine = { stroke: "#3f3f46" } as const;
export const gridStroke = "#27272a";

export function compactNumber(value: number): string {
  if (!Number.isFinite(value)) return "–";
  if (Math.abs(value) >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (Math.abs(value) >= 1_000) return `${(value / 1_000).toFixed(0)}k`;
  return String(Math.round(value));
}
