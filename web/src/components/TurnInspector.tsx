"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import type { RunSummaryHeader, TurnResult } from "@/lib/types";
import { cx, formatFraction, formatMs, formatTokens, formatUsd, shortLevel } from "@/lib/format";

type Outcome = "fail" | "error" | "pass" | "ungraded";

function turnOutcome(turn: TurnResult): Outcome {
  if (turn.status === "error") return "error";
  if ((turn.assertions_failed ?? 0) > 0) return "fail";
  if ((turn.assertions_passed ?? 0) > 0) return "pass";
  return "ungraded";
}

const OUTCOME_META: Record<Outcome, { label: string; card: string; badge: string }> = {
  fail: { label: "FALLA", card: "border-red-500/60 bg-red-950/30 border-l-red-500", badge: "bg-red-500/20 text-red-300 border-red-500/40" },
  error: { label: "ERROR", card: "border-amber-500/50 bg-amber-950/20 border-l-amber-500", badge: "bg-amber-500/20 text-amber-300 border-amber-500/40" },
  pass: { label: "OK", card: "border-zinc-800 bg-zinc-900/40 border-l-emerald-500", badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30" },
  ungraded: { label: "SIN ASERCIONES", card: "border-zinc-800 bg-zinc-900/40 border-l-zinc-600", badge: "bg-zinc-800 text-zinc-400 border-zinc-700" },
};

const LBL = "text-[10px] font-semibold uppercase tracking-wider text-zinc-500";

function TurnCard({ turn }: { turn: TurnResult }) {
  const meta = OUTCOME_META[turnOutcome(turn)];
  const memories = turn.retrieved_memories ?? [];
  const details = turn.assertion_details ?? [];
  return (
    <article className={cx("rounded-lg border border-l-4 p-4", meta.card)}>
      <header className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-semibold text-zinc-100">Turno {turn.turn_number}</span>
        <span className={cx("rounded border px-1.5 py-0.5 text-[10px] font-bold tracking-wide", meta.badge)}>{meta.label}</span>
        {turn.session_id && (
          <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">sesión {turn.session_id}</span>
        )}
        {turn.role === "system_event" && (
          <span className="rounded bg-violet-500/15 px-1.5 py-0.5 text-[10px] text-violet-300">system_event</span>
        )}
        <span className="ml-auto text-[11px] tabular-nums text-zinc-400">
          {formatMs(turn.latency_ms)} · {formatTokens(turn.total_tokens ?? 0)} tokens
          {turn.total_cost_usd != null ? ` · ${formatUsd(turn.total_cost_usd)}` : ""}
        </span>
      </header>

      {turn.status === "error" && (
        <div className="mt-3 rounded-md border border-amber-500/40 bg-amber-950/40 px-3 py-2 text-xs text-amber-200">
          Error de infraestructura (excluido de métricas): <span className="font-mono">{turn.error ?? "sin detalle"}</span>
        </div>
      )}

      {turn.role !== "system_event" ? (
        <>
          <div className="mt-3">
            <div className={cx("mb-1", LBL)}>Usuario</div>
            <div className="whitespace-pre-wrap rounded-md bg-zinc-950/60 p-3 text-xs leading-relaxed text-zinc-200">{turn.user_input}</div>
          </div>
          <div className="mt-2">
            <div className={cx("mb-1", LBL)}>Agente</div>
            <div className="whitespace-pre-wrap rounded-md bg-zinc-950/60 p-3 text-xs leading-relaxed text-zinc-200">
              {turn.agent_response || <span className="text-zinc-500">(respuesta vacía)</span>}
            </div>
          </div>
        </>
      ) : (
        <div className="mt-3 whitespace-pre-wrap rounded-md bg-zinc-950/60 p-3 text-xs text-zinc-300">
          <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-violet-300/80">Evento de sistema (documento adjunto)</div>
          {turn.user_input}
        </div>
      )}

      {details.length > 0 && (
        <div className="mt-3 space-y-1">
          <div className={LBL}>Aserciones ({turn.assertions_passed} ✓ / {turn.assertions_failed} ✗)</div>
          {details.map((a, i) => (
            <div
              key={`${turn.turn_number}-${i}`}
              className={cx(
                "flex flex-wrap items-center gap-2 rounded-md px-2.5 py-1.5 text-[11px]",
                a.passed ? "bg-emerald-950/30 text-emerald-200" : "bg-red-950/40 text-red-200",
              )}
            >
              <span className={cx("font-bold", a.passed ? "text-emerald-400" : "text-red-400")}>{a.passed ? "✓" : "✗"}</span>
              <span className="font-mono text-[10px] text-zinc-400">{a.rule_type}</span>
              <code className="break-all rounded bg-zinc-950/60 px-1.5 py-0.5 font-mono text-[11px]">{a.value}</code>
              {a.matched_chunks && a.matched_chunks.length > 0 && (
                <span className="text-[10px] text-zinc-400">chunks: {a.matched_chunks.join(", ")}</span>
              )}
              {!a.passed && a.found_in_response === false && (
                <span className="text-[10px] text-zinc-400">no presente en la respuesta</span>
              )}
            </div>
          ))}
        </div>
      )}

      {memories.length > 0 && (
        <details className="mt-3 rounded-md border border-zinc-800 bg-zinc-950/40">
          <summary className="cursor-pointer px-3 py-2 text-[11px] font-medium text-zinc-300">
            Memorias recuperadas ({memories.length})
          </summary>
          <div className="max-h-64 space-y-2 overflow-auto scroll-thin px-3 pb-3">
            {memories.map((m, i) => (
              <div key={`${turn.turn_number}-m-${i}`} className="rounded border border-zinc-800 bg-zinc-900/60 p-2">
                <div className="flex flex-wrap items-center gap-2 text-[10px] text-zinc-400">
                  <span className="font-mono text-zinc-300">#{m.rank != null ? m.rank : i + 1}</span>
                  <span className="font-mono text-sky-300">{m.chunk_id ?? "?"}</span>
                  {m.source && <span className="rounded bg-zinc-800 px-1.5 py-0.5">{m.source}</span>}
                  {m.session_id && <span>sesión {m.session_id}</span>}
                  {m.score != null && <span>score {m.score.toFixed(3)}</span>}
                </div>
                {m.content && (
                  <div className="mt-1 max-h-28 overflow-auto whitespace-pre-wrap text-[11px] leading-relaxed text-zinc-300">{m.content}</div>
                )}
              </div>
            ))}
          </div>
        </details>
      )}

    </article>
  );
}

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-3">
      <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="mt-1 text-lg font-semibold tabular-nums text-zinc-100">{value}</div>
      {sub && <div className="mt-0.5 text-[10px] leading-tight text-zinc-500">{sub}</div>}
    </div>
  );
}

export function TurnInspector({
  dir,
  runId,
  header,
  turns,
}: {
  dir: string;
  runId: string;
  header: RunSummaryHeader;
  turns: TurnResult[];
}) {
  const [failedOnly, setFailedOnly] = useState(false);
  const [showSystemEvents, setShowSystemEvents] = useState(true);

  const stats = useMemo(() => {
    let fail = 0;
    let error = 0;
    let pass = 0;
    let ungraded = 0;
    for (const t of turns) {
      const o = turnOutcome(t);
      if (o === "fail") fail++;
      else if (o === "error") error++;
      else if (o === "pass") pass++;
      else ungraded++;
    }
    return { fail, error, pass, ungraded };
  }, [turns]);

  const visible = useMemo(
    () =>
      turns.filter((t) => {
        const o = turnOutcome(t);
        if (failedOnly && o !== "fail" && o !== "error") return false;
        if (!showSystemEvents && t.role === "system_event") return false;
        return true;
      }),
    [turns, failedOnly, showSystemEvents],
  );

  const hasPins = (header.retrieval_assertions_total ?? 0) > 0;
  const recall = hasPins ? (header.retrieval_recall ?? null) : null;
  const ciLow = header.retrieval_recall_ci_low;
  const ciHigh = header.retrieval_recall_ci_high;
  const failedCount = stats.fail + stats.error;

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Link href={`/runs/${dir}`} className="text-xs text-sky-400 hover:underline">← {dir}</Link>
            <span className="text-zinc-600">/</span>
            <h1 className="text-lg font-semibold tracking-tight text-zinc-100">{header.scenario_id}</h1>
          </div>
          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-zinc-400">
            <span className="rounded bg-zinc-800 px-1.5 py-0.5">{header.model_id}</span>
            <span className="rounded bg-zinc-800 px-1.5 py-0.5">{header.prompt_id}</span>
            <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono">{shortLevel(header.agent_level)}</span>
            {header.top_k != null && (
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono">k={header.top_k}</span>
            )}
            <span className="font-mono text-[10px] text-zinc-500">{runId}</span>
          </div>
        </div>
        <a
          href={`/api/runs/${dir}/turns/${encodeURIComponent(runId)}`}
          target="_blank"
          rel="noreferrer"
          className="rounded-md border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 hover:border-zinc-500"
        >
          JSON crudo ↗
        </a>
      </header>

      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
        <Kpi label="Pass rate" value={formatFraction(header.pass_rate)} sub={`${header.passed_assertions}/${header.total_assertions} aserciones`} />
        <Kpi label="Turnos fallidos" value={String(failedCount)} sub={`${stats.fail} falla(s) de aserción · ${stats.error} error(es)`} />
        <Kpi
          label="Recall (pines)"
          value={recall != null ? formatFraction(recall) : "–"}
          sub={
            hasPins
              ? `${header.retrieval_assertions_passed ?? 0}/${header.retrieval_assertions_total} pines${
                  ciLow != null && ciHigh != null
                    ? ` · IC95 [${formatFraction(ciLow, 0)}–${formatFraction(ciHigh, 0)}]`
                    : ""
                }`
              : "el escenario no declara pines"
          }
        />
        <Kpi label="Latencia media" value={formatMs(header.avg_latency_per_turn_ms)} sub="por turno" />
        <Kpi label="Tokens" value={formatTokens(header.total_tokens)} sub={`prompt ${formatTokens(header.prompt_tokens ?? 0)} · compl. ${formatTokens(header.completion_tokens ?? 0)}`} />
        <Kpi label="Costo" value={formatUsd(header.total_cost_usd)} />
      </section>

      <div className="flex flex-wrap items-center gap-4 rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3 text-xs">
        <label className="flex cursor-pointer items-center gap-2 text-zinc-300">
          <input type="checkbox" checked={failedOnly} onChange={(e) => setFailedOnly(e.target.checked)} className="h-3.5 w-3.5 accent-red-500" />
          Solo turnos fallidos ({failedCount})
        </label>
        <label className="flex cursor-pointer items-center gap-2 text-zinc-300">
          <input type="checkbox" checked={showSystemEvents} onChange={(e) => setShowSystemEvents(e.target.checked)} className="h-3.5 w-3.5 accent-violet-500" />
          Mostrar system_event
        </label>
        <span className="ml-auto text-zinc-500">
          Mostrando {visible.length} de {turns.length} · {stats.pass} OK · {stats.fail} FALLA · {stats.error} ERROR · {stats.ungraded} sin aserciones
        </span>
      </div>

      <div className="space-y-3">
        {visible.length === 0 && (
          <p className="rounded-xl border border-dashed border-zinc-700 p-8 text-center text-sm text-zinc-400">
            Sin turnos para el filtro actual.
          </p>
        )}
        {visible.map((turn) => (
          <TurnCard key={turn.turn_number} turn={turn} />
        ))}
      </div>
    </div>
  );
}
