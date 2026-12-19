"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import type { RunRow } from "@/lib/types";
import {
  PRIMARY_SERIES_DIMS,
  SECONDARY_SERIES_DIMS,
  SERIES_DIMS,
  aggregateKpis,
  aggregateLatency,
  aggregatePassRate,
  aggregateRecall,
  aggregateTokenProfile,
  defaultSeriesDim,
  distinctSeries,
  scatterBySeries,
  type SeriesDim,
} from "@/lib/aggregate";
import { seriesColorMap } from "@/lib/colors";
import {
  cx,
  formatFraction,
  formatInt,
  formatMs,
  formatPct,
  formatTokens,
  formatUsd,
  shortLevel,
} from "@/lib/format";
import { ChartCard } from "./ChartCard";
import { Heatmap } from "./charts/Heatmap";
import { SeriesBars } from "./charts/SeriesBars";
import { TokenProfile } from "./charts/TokenProfile";
import { TokensScatter } from "./charts/TokensScatter";

type FilterKey = "theme" | "category" | "model" | "level" | "prompt" | "scenario";

function Select({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: Array<{ value: string; label: string }>;
}) {
  return (
    <label className="flex min-w-[150px] flex-col gap-1">
      <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
        {label}
      </span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-100 outline-none focus:border-sky-500"
      >
        <option value="">Todos</option>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function ResultsView({
  rows,
  dirs,
  replaced,
  title,
  initialScenario,
}: {
  rows: RunRow[];
  dirs: string[];
  replaced: number;
  title: string;
  /** Optional scenario filter preset (e.g. `/runs/<dir>?scenario=<id>`). */
  initialScenario?: string | null;
}) {
  const validInitialScenario =
    typeof initialScenario === "string" &&
    rows.some((r) => r.scenario_id === initialScenario);
  const [filters, setFilters] = useState<Record<FilterKey, string>>({
    theme: "",
    category: "",
    model: "",
    level: "",
    prompt: "",
    scenario: validInitialScenario ? (initialScenario as string) : "",
  });
  const [seriesDim, setSeriesDim] = useState<SeriesDim>(() => defaultSeriesDim(rows));

  const options = useMemo(() => {
    const uniq = (values: Array<string | null>) =>
      Array.from(new Set(values.filter((v): v is string => !!v))).sort((a, b) =>
        a.localeCompare(b),
      );
    return {
      themes: uniq(rows.map((r) => r.theme)),
      categories: uniq(rows.map((r) => r.category)),
      models: uniq(rows.map((r) => r.model_id)),
      levels: uniq(rows.map((r) => r.agent_level)),
      prompts: uniq(rows.map((r) => r.prompt_id)),
      scenarios: uniq(rows.map((r) => r.scenario_id)),
    };
  }, [rows]);

  const filtered = useMemo(
    () =>
      rows.filter((r) => {
        if (filters.theme && r.theme !== filters.theme) return false;
        if (filters.category && r.category !== filters.category) return false;
        if (filters.model && r.model_id !== filters.model) return false;
        if (filters.level && r.agent_level !== filters.level) return false;
        if (filters.prompt && r.prompt_id !== filters.prompt) return false;
        if (filters.scenario && r.scenario_id !== filters.scenario) return false;
        return true;
      }),
    [rows, filters],
  );

  // Palette built from ALL rows so colors stay stable while filtering.
  const allSeries = useMemo(() => distinctSeries(rows, seriesDim), [rows, seriesDim]);
  const colors = useMemo(() => seriesColorMap(allSeries), [allSeries]);

  const kpis = useMemo(() => aggregateKpis(filtered), [filtered]);
  const passBars = useMemo(() => aggregatePassRate(filtered, seriesDim), [filtered, seriesDim]);
  const latencyBars = useMemo(() => aggregateLatency(filtered, seriesDim), [filtered, seriesDim]);
  const recallBars = useMemo(() => aggregateRecall(filtered, seriesDim), [filtered, seriesDim]);
  const scatter = useMemo(() => scatterBySeries(filtered, seriesDim), [filtered, seriesDim]);
  const tokenProfile = useMemo(
    () => aggregateTokenProfile(filtered, seriesDim),
    [filtered, seriesDim],
  );

  const passLookup = useMemo(() => {
    const map = new Map<string, number | null>();
    for (const row of passBars.data) {
      for (const s of passBars.series) {
        const raw = row[s];
        map.set(`${String(row.name)}|${s}`, typeof raw === "number" ? raw : null);
      }
    }
    return map;
  }, [passBars]);
  const heatRows = useMemo(() => passBars.data.map((d) => String(d.name)), [passBars]);

  const activeSeries = distinctSeries(filtered, seriesDim);
  const seriesLabel = SERIES_DIMS.find((d) => d.key === seriesDim)?.label ?? seriesDim;
  const seriesNote = `comparando por ${seriesLabel} · ${activeSeries.length} serie${
    activeSeries.length === 1 ? ` (${activeSeries[0]})` : "s"
  }`;
  const caption = `Fuente: outputs/runs/${dirs.join(", ")} · ${seriesNote}`;
  const hasFilters = Object.values(filters).some((v) => v !== "");

  const kpiItems: Array<{ label: string; value: string; sub?: string }> = [
    { label: "Tuplas", value: formatInt(kpis.tuples) },
    {
      label: "Pass rate",
      value: formatPct(kpis.passRate),
      sub: `${formatInt(kpis.passed)}/${formatInt(kpis.total)} aserciones`,
    },
    {
      label: "Recall (pines)",
      value: kpis.recall ? formatPct(kpis.recall.pct) : "–",
      sub: kpis.recall
        ? `${kpis.recall.passed}/${kpis.recall.total} pines`
        : "sin pines en el filtro",
    },
    { label: "Latencia media", value: formatMs(kpis.latencyPerTurnMs), sub: "por turno" },
    {
      label: "Tokens",
      value: formatTokens(kpis.totalTokens),
      sub: `prompt ${formatTokens(kpis.promptTokens)} · compl. ${formatTokens(kpis.completionTokens)}`,
    },
    { label: "Costo", value: formatUsd(kpis.costUsd) },
    {
      label: "Turnos con error",
      value: formatInt(kpis.errorTurns),
      sub: `${formatInt(kpis.failedTuples)} tuplas con fallas`,
    },
  ];

  const charts = (
    <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <ChartCard
        className="xl:col-span-2"
        title="Pass rate por escenario × serie (heatmap)"
        caption={caption}
      >
        <Heatmap
          rows={heatRows}
          cols={passBars.series}
          cell={(row, col) => ({ value: passLookup.get(`${row}|${col}`) ?? null })}
        />
      </ChartCard>
      <ChartCard title="Pass rate por escenario" caption={caption}>
        <SeriesBars
          data={passBars.data}
          series={passBars.series}
          colors={colors}
          yMax={100}
          unit="%"
        />
      </ChartCard>
      <ChartCard title="Latencia media por turno" caption={caption}>
        <SeriesBars
          data={latencyBars.data}
          series={latencyBars.series}
          colors={colors}
          unit="ms"
        />
      </ChartCard>
      <ChartCard
        title="Pass rate vs. costo en tokens"
        caption={`${caption} · burbuja = latencia media por turno; eje X logarítmico`}
      >
        <TokensScatter
          series={scatter.series}
          points={scatter.points}
          colors={colors}
        />
      </ChartCard>
      <ChartCard
        title="Perfil de tokens"
        caption={`${caption} · prompt vs. completion (suma sobre el filtro)`}
      >
        <TokenProfile data={tokenProfile} />
      </ChartCard>
      {recallBars && (
        <ChartCard
          className="xl:col-span-2"
          title="Recall de recuperación (pines must_retrieve_chunk)"
          caption={`${caption} · barras de error = IC95 Wilson agrupado`}
        >
          <SeriesBars
            data={recallBars.data}
            series={recallBars.series}
            colors={colors}
            yMax={100}
            unit="%"
            withCi
          />
        </ChartCard>
      )}
    </section>
  );

  const table = (
    <div className="max-h-[560px] overflow-auto scroll-thin rounded-xl border border-zinc-800">
      <table className="w-full min-w-[1180px] text-left text-xs">
        <thead className="sticky top-0 z-10 bg-zinc-900 text-[10px] uppercase tracking-wider text-zinc-400">
          <tr>
            {[
              "Escenario",
              "Modelo",
              "Nivel",
              "Prompt",
              "Turnos",
              "Aserciones",
              "Pass rate",
              "Recall (IC95)",
              "Latencia/turno",
              "Tokens",
              "Costo",
              "Errores",
              "Corrida",
              "",
            ].map((h) => (
              <th key={h} className="whitespace-nowrap px-2.5 py-2 font-semibold">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-zinc-800/70">
          {filtered.map((r) => (
            <tr key={`${r.dir}|${r.run_id}`} className="hover:bg-zinc-900/60">
              <td className="px-2.5 py-2">
                <div className="font-mono text-[11px] text-zinc-200">
                  {r.scenario_id}
                </div>
                <div className="text-[10px] text-zinc-500">
                  {r.theme ?? "—"} / {r.category ?? "—"}
                </div>
              </td>
              <td className="px-2.5 py-2 text-zinc-300">{r.model_id}</td>
              <td className="px-2.5 py-2">
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                  {shortLevel(r.agent_level)}
                </span>
              </td>
              <td className="px-2.5 py-2 text-zinc-400">{r.prompt_id}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{r.total_turns}</td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">
                {r.passed_assertions}/{r.total_assertions}
              </td>
              <td
                className={cx(
                  "px-2.5 py-2 font-semibold tabular-nums",
                  r.pass_rate >= 0.999
                    ? "text-emerald-400"
                    : r.pass_rate >= 0.5
                      ? "text-amber-300"
                      : "text-red-400",
                )}
              >
                {formatFraction(r.pass_rate)}
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">
                {r.retrieval_recall != null ? (
                  <>
                    {formatFraction(r.retrieval_recall)}{" "}
                    <span className="text-zinc-500">
                      [{formatFraction(r.retrieval_recall_ci_low, 0)}–
                      {formatFraction(r.retrieval_recall_ci_high, 0)}]
                    </span>
                  </>
                ) : (
                  "–"
                )}
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">
                {formatMs(r.avg_latency_per_turn_ms)}
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">
                {formatTokens(r.total_tokens)}
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">
                {formatUsd(r.total_cost_usd)}
              </td>
              <td className="px-2.5 py-2 tabular-nums text-zinc-300">{r.error_turns}</td>
              <td className="px-2.5 py-2">
                <Link className="text-sky-400 hover:underline" href={`/runs/${r.dir}`}>
                  {r.dir}
                </Link>
              </td>
              <td className="px-2.5 py-2">
                <Link
                  href={`/runs/${r.dir}/${encodeURIComponent(r.run_id)}`}
                  className="whitespace-nowrap rounded-md border border-zinc-700 px-2 py-1 text-[11px] text-zinc-300 hover:border-sky-500 hover:text-sky-300"
                >
                  Ver turnos
                </Link>
              </td>
            </tr>
          ))}
          {filtered.length === 0 && (
            <tr>
              <td colSpan={14} className="px-3 py-6 text-center text-zinc-500">
                Sin tuplas para el filtro actual.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-100">
            {title}
          </h1>
          <p className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-zinc-500">
            {dirs.map((d) => (
              <Link
                key={d}
                href={`/runs/${d}`}
                className="rounded bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[11px] text-sky-300 hover:bg-zinc-800"
              >
                {d}
              </Link>
            ))}
            {replaced > 0 && (
              <span className="text-amber-400/90">
                · {replaced} duplicado(s) reemplazados por el más reciente
                (newest-wins por identidad)
              </span>
            )}
          </p>
        </div>
        <Link
          href="/"
          className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:border-zinc-500"
        >
          ← Todas las corridas
        </Link>
      </header>

      <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="Tema"
            value={filters.theme}
            onChange={(v) => setFilters((f) => ({ ...f, theme: v }))}
            options={options.themes.map((v) => ({ value: v, label: v }))}
          />
          <Select
            label="Categoría"
            value={filters.category}
            onChange={(v) => setFilters((f) => ({ ...f, category: v }))}
            options={options.categories.map((v) => ({ value: v, label: v }))}
          />
          <Select
            label="Modelo"
            value={filters.model}
            onChange={(v) => setFilters((f) => ({ ...f, model: v }))}
            options={options.models.map((v) => ({ value: v, label: v }))}
          />
          <Select
            label="Nivel"
            value={filters.level}
            onChange={(v) => setFilters((f) => ({ ...f, level: v }))}
            options={options.levels.map((v) => ({ value: v, label: shortLevel(v) }))}
          />
          <Select
            label="Prompt"
            value={filters.prompt}
            onChange={(v) => setFilters((f) => ({ ...f, prompt: v }))}
            options={options.prompts.map((v) => ({ value: v, label: v }))}
          />
          <Select
            label="Escenario"
            value={filters.scenario}
            onChange={(v) => setFilters((f) => ({ ...f, scenario: v }))}
            options={options.scenarios.map((v) => ({ value: v, label: v }))}
          />
          <div className="flex min-w-[280px] flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              Comparar por (serie de los gráficos)
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              {PRIMARY_SERIES_DIMS.map((key) => {
                const active = seriesDim === key;
                return (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setSeriesDim(key)}
                    className={cx(
                      "rounded-md border px-2.5 py-1.5 text-xs transition-colors",
                      active
                        ? "border-sky-500/60 bg-sky-500/20 text-sky-200"
                        : "border-zinc-700 bg-zinc-900 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200",
                    )}
                  >
                    {SERIES_DIMS.find((d) => d.key === key)?.label ?? key}
                  </button>
                );
              })}
              <select
                value={SECONDARY_SERIES_DIMS.includes(seriesDim) ? seriesDim : ""}
                onChange={(e) => {
                  if (e.target.value) setSeriesDim(e.target.value as SeriesDim);
                }}
                title="Otra dimensión de serie (barridos de variables)"
                className="rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs text-zinc-300 outline-none focus:border-sky-500"
              >
                <option value="">Otra…</option>
                {SECONDARY_SERIES_DIMS.map((key) => (
                  <option key={key} value={key}>
                    {SERIES_DIMS.find((d) => d.key === key)?.label ?? key}
                  </option>
                ))}
              </select>
            </div>
          </div>
          {hasFilters && (
            <button
              type="button"
              onClick={() =>
                setFilters({
                  theme: "",
                  category: "",
                  model: "",
                  level: "",
                  prompt: "",
                  scenario: "",
                })
              }
              className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:border-zinc-500"
            >
              Limpiar filtros
            </button>
          )}
        </div>
      </section>

      <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-7">
        {kpiItems.map((item) => (
          <div
            key={item.label}
            className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-3"
          >
            <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
              {item.label}
            </div>
            <div className="mt-1 text-lg font-semibold tabular-nums text-zinc-100">
              {item.value}
            </div>
            {item.sub && (
              <div className="mt-0.5 text-[10px] leading-tight text-zinc-500">
                {item.sub}
              </div>
            )}
          </div>
        ))}
      </section>

      {charts}

      <section>
        <h2 className="mb-2 text-sm font-semibold text-zinc-200">
          Tuplas ({filtered.length}/{rows.length})
        </h2>
        {table}
      </section>
    </div>
  );
}
