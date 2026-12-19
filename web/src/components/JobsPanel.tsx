"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import type { JobMeta } from "@/lib/experiment-types";
import { cx } from "@/lib/format";

const STATUS_STYLE: Record<string, string> = {
  queued: "bg-zinc-800 text-zinc-300 border-zinc-700",
  running: "bg-sky-500/20 text-sky-300 border-sky-500/40",
  done: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  failed: "bg-red-500/20 text-red-300 border-red-500/40",
  cancelled: "bg-zinc-800 text-zinc-400 border-zinc-700",
  interrupted: "bg-amber-500/20 text-amber-300 border-amber-500/40",
};

const STATUS_LABEL: Record<string, string> = {
  queued: "en cola",
  running: "corriendo",
  done: "completado",
  failed: "falló",
  cancelled: "cancelado",
  interrupted: "interrumpido",
};

function fmtTime(iso: string | null): string {
  if (!iso) return "–";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString("es-AR", { hour12: false });
}

export function JobsPanel({
  focusJobId,
  refreshTick,
}: {
  focusJobId: string | null;
  refreshTick: number;
}) {
  const [jobs, setJobs] = useState<JobMeta[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [log, setLog] = useState("");
  const logRef = useRef<HTMLPreElement | null>(null);

  // Job list polling (2s). `refreshTick` forces an immediate reload.
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const res = await fetch("/api/jobs", { cache: "no-store" });
        if (!res.ok) return;
        const data = await res.json();
        if (alive) setJobs((data.jobs ?? []) as JobMeta[]);
      } catch {
        // transient network error — next tick retries
      }
    };
    load();
    const timer = setInterval(load, 2000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [refreshTick]);

  useEffect(() => {
    if (focusJobId) setSelectedId(focusJobId);
  }, [focusJobId]);

  // Selected job detail + log polling (1.5s).
  useEffect(() => {
    if (!selectedId) {
      setLog("");
      return;
    }
    let alive = true;
    const load = async () => {
      try {
        const res = await fetch(`/api/jobs/${selectedId}?tail=400`, { cache: "no-store" });
        if (!res.ok) return;
        const data = await res.json();
        if (!alive) return;
        setLog(data.log ?? "");
        setJobs((prev) =>
          prev.map((j) => (j.id === data.job.id ? (data.job as JobMeta) : j)),
        );
      } catch {
        // transient
      }
    };
    load();
    const timer = setInterval(load, 1500);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [selectedId]);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);

  const cancel = async (id: string) => {
    try {
      const res = await fetch(`/api/jobs/${id}/cancel`, { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        setJobs((prev) => prev.map((j) => (j.id === id ? (data.job as JobMeta) : j)));
      }
    } catch {
      // ignore
    }
  };

  const selected = jobs.find((j) => j.id === selectedId) ?? null;
  const active = jobs.filter((j) => j.status === "queued" || j.status === "running");

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-xl border border-zinc-800 bg-zinc-900/40 px-4 py-3 text-xs text-zinc-400">
        <span>Cola de jobs · un job activo por vez</span>
        <span>
          {active.length > 0 ? `${active.length} pendiente(s) o corriendo` : "sin jobs activos"}
        </span>
      </div>

      <div className="max-h-[420px] space-y-2 overflow-auto scroll-thin pr-1">
        {jobs.length === 0 && (
          <p className="rounded-xl border border-dashed border-zinc-700 p-6 text-center text-sm text-zinc-400">
            Todavía no se lanzó ningún job desde esta interfaz.
          </p>
        )}
        {jobs.map((job) => (
          <div
            key={job.id}
            className={cx(
              "rounded-lg border p-3 transition-colors",
              selectedId === job.id
                ? "border-sky-500/60 bg-sky-950/20"
                : "border-zinc-800 bg-zinc-900/40 hover:border-zinc-700",
            )}
          >
            <div className="cursor-pointer" onClick={() => setSelectedId(job.id)}>
              <div className="flex flex-wrap items-center gap-2">
                <span className={cx("rounded border px-1.5 py-0.5 text-[10px] font-semibold", STATUS_STYLE[job.status] ?? "")}>
                  {STATUS_LABEL[job.status] ?? job.status}
                </span>
                <span className="text-xs font-medium text-zinc-200">{job.label}</span>
                {job.progress && (
                  <span className="text-[10px] tabular-nums text-zinc-400">
                    Run {job.progress.current}/{job.progress.total}
                  </span>
                )}
                <span className="ml-auto font-mono text-[10px] text-zinc-500">{job.sweepId}</span>
              </div>
              <div className="mt-1 flex flex-wrap gap-3 text-[10px] text-zinc-500">
                <span>creado {fmtTime(job.createdAt)}</span>
                {job.startedAt && <span>inicio {fmtTime(job.startedAt)}</span>}
                {job.finishedAt && <span>fin {fmtTime(job.finishedAt)}</span>}
                {job.exitCode != null && <span>exit {job.exitCode}</span>}
              </div>
              {job.error && <div className="mt-1 text-[11px] text-amber-300/90">{job.error}</div>}
            </div>
            <div className="mt-2 flex items-center gap-3">
              {job.newRunDir && (
                <Link href={`/runs/${job.newRunDir}`} className="text-[11px] text-sky-300 hover:underline">
                  Ver resultados de {job.newRunDir} →
                </Link>
              )}
              {(job.status === "queued" || job.status === "running") && (
                <button
                  type="button"
                  onClick={() => cancel(job.id)}
                  className="rounded-md border border-red-500/40 px-2 py-1 text-[11px] text-red-300 hover:bg-red-950/40"
                >
                  Cancelar
                </button>
              )}
            </div>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-zinc-800 bg-zinc-950/60">
        <div className="flex items-center justify-between gap-3 border-b border-zinc-800 px-3 py-2 text-[11px] text-zinc-400">
          <span>{selected ? `Log · ${selected.id}` : "Log (seleccioná un job)"}</span>
          {selected && (
            <code className="truncate font-mono text-[10px] text-zinc-500" title={selected.command}>
              {selected.command}
            </code>
          )}
        </div>
        <pre
          ref={logRef}
          className="max-h-[320px] overflow-auto scroll-thin whitespace-pre-wrap break-words p-3 font-mono text-[11px] leading-relaxed text-zinc-300"
        >
          {log || (selected ? "(sin salida todavía)" : "")}
        </pre>
      </div>
    </div>
  );
}

