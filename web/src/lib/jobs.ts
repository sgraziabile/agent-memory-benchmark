import { spawn, type ChildProcess } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { BENCH_ROOT, JOBS_DIR, PYTHON_BIN, RUNS_DIR } from "./paths";
import { catalogIds, getCatalog } from "./catalog";
import {
  buildArgs,
  displayCommand,
  expandExperiment,
  jobLabel,
  type ExperimentRequest,
  type JobMeta,
  type JobSpec,
} from "./experiment-types";

const MAX_STORED_JOBS = 80;

/**
 * Sequential job manager for `python -u run.py ...` child processes.
 *
 * Design constraints (see plan §3):
 * - Jobs run ONE AT A TIME (API quota is the scarce resource).
 * - State lives on disk (`.web-jobs/<id>.json` + `<id>.log`) so Next's dev
 *   HMR / server restarts never lose the queue view; the in-memory singleton
 *   is stored on `globalThis` because route bundles may be evaluated more
 *   than once in dev.
 * - `spawn` without shell; args are built server-side from an allowlisted
 *   expanded spec (no user string ever reaches a command line unquoted).
 */
class JobManager {
  private metas = new Map<string, JobMeta>();
  private queue: string[] = [];
  private active: {
    id: string;
    child: ChildProcess;
    cancelled: boolean;
    beforeDirs: Set<string>;
  } | null = null;
  private initialized = false;

  private metaPath(id: string): string {
    return path.join(JOBS_DIR, `${id}.json`);
  }

  private logPath(id: string): string {
    return path.join(JOBS_DIR, `${id}.log`);
  }

  init(): void {
    if (this.initialized) return;
    this.initialized = true;
    try {
      fs.mkdirSync(JOBS_DIR, { recursive: true });
      const files = fs
        .readdirSync(JOBS_DIR)
        .filter((f) => f.endsWith(".json"));
      for (const f of files) {
        try {
          const meta = JSON.parse(
            fs.readFileSync(path.join(JOBS_DIR, f), "utf8"),
          ) as JobMeta;
          if (!meta || typeof meta.id !== "string") continue;
          if (meta.status === "running" || meta.status === "queued") {
            meta.status = "interrupted";
            meta.finishedAt = new Date().toISOString();
            meta.error = "El servidor web se reinició antes de terminar este job.";
            this.write(meta);
          }
          this.metas.set(meta.id, meta);
        } catch {
          // ignore corrupt metadata file
        }
      }
      this.prune();
    } catch (err) {
      console.warn("[jobs] could not initialize job store:", err);
    }
  }

  private prune(): void {
    const all = this.listUnfiltered();
    if (all.length <= MAX_STORED_JOBS) return;
    const remove = all.slice(MAX_STORED_JOBS);
    for (const meta of remove) {
      if (meta.status === "running" || meta.status === "queued") continue;
      this.metas.delete(meta.id);
      try {
        fs.rmSync(this.metaPath(meta.id), { force: true });
        fs.rmSync(this.logPath(meta.id), { force: true });
      } catch {
        // best-effort cleanup
      }
    }
  }

  private write(meta: JobMeta): void {
    try {
      fs.writeFileSync(this.metaPath(meta.id), JSON.stringify(meta, null, 2), "utf8");
    } catch (err) {
      console.warn(`[jobs] could not persist job ${meta.id}:`, err);
    }
  }

  private persist(meta: JobMeta): void {
    this.metas.set(meta.id, meta);
    this.write(meta);
  }

  private listUnfiltered(): JobMeta[] {
    return Array.from(this.metas.values()).sort((a, b) =>
      a.createdAt < b.createdAt ? 1 : a.createdAt > b.createdAt ? -1 : 0,
    );
  }

  list(): JobMeta[] {
    this.init();
    return this.listUnfiltered();
  }

  get(id: string): JobMeta | null {
    this.init();
    return this.metas.get(id) ?? null;
  }

  tailLog(id: string, maxLines = 200): string {
    try {
      const text = fs.readFileSync(this.logPath(id), "utf8");
      const lines = text.split(/\r?\n/);
      return lines.slice(-Math.max(1, maxLines)).join("\n");
    } catch {
      return "";
    }
  }

  enqueueSpecs(specs: JobSpec[]): { sweepId: string; jobs: JobMeta[] } {
    this.init();
    const stamp = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
    const sweepId = `sweep_${stamp}_${crypto.randomBytes(2).toString("hex")}`;
    const jobs: JobMeta[] = [];
    for (const spec of specs) {
      const id = `job_${crypto.randomBytes(4).toString("hex")}`;
      const args = buildArgs(spec);
      const meta: JobMeta = {
        id,
        sweepId,
        createdAt: new Date().toISOString(),
        startedAt: null,
        finishedAt: null,
        status: "queued",
        args,
        command: displayCommand(args, PYTHON_BIN),
        label: jobLabel(spec),
        exitCode: null,
        newRunDir: null,
        progress: null,
        error: null,
        spec,
      };
      this.persist(meta);
      try {
        fs.writeFileSync(this.logPath(id), "", "utf8");
      } catch {
        // log file is recreated on demand
      }
      this.queue.push(id);
      jobs.push(meta);
    }
    this.pump();
    return { sweepId, jobs };
  }

  private appendLog(id: string, text: string): void {
    try {
      fs.appendFileSync(this.logPath(id), text, "utf8");
    } catch {
      // logging is best-effort
    }
  }

  private pump(): void {
    if (this.active) return;
    const id = this.queue.shift();
    if (!id) return;
    const meta = this.metas.get(id);
    if (!meta || meta.status !== "queued") {
      this.pump();
      return;
    }

    let beforeDirs = new Set<string>();
    try {
      beforeDirs = new Set(fs.readdirSync(RUNS_DIR));
    } catch {
      // RUNS_DIR may not exist yet
    }
    meta.status = "running";
    meta.startedAt = new Date().toISOString();
    this.persist(meta);

    let child: ChildProcess;
    try {
      child = spawn(PYTHON_BIN, meta.args, {
        cwd: BENCH_ROOT,
        env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8" },
        windowsHide: true,
      });
    } catch (err) {
      meta.status = "failed";
      meta.error = `No se pudo lanzar ${PYTHON_BIN}: ${String(err)}`;
      meta.finishedAt = new Date().toISOString();
      this.persist(meta);
      this.pump();
      return;
    }

    const activeState = { id, child, cancelled: false, beforeDirs };
    this.active = activeState;

    const onChunk = (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      this.appendLog(id, text);
      const m = /Run\s+(\d+)\/(\d+)/.exec(text);
      if (m) meta.progress = { current: Number(m[1]), total: Number(m[2]) };
    };
    child.stdout?.on("data", onChunk);
    child.stderr?.on("data", onChunk);

    child.on("error", (err) => {
      meta.error = `No se pudo lanzar ${PYTHON_BIN}: ${err.message}`;
      this.appendLog(id, `\n[web] ${meta.error}\n`);
    });

    child.on("close", (code) => {
      meta.finishedAt = new Date().toISOString();
      meta.exitCode = code;
      if (activeState.cancelled) {
        meta.status = "cancelled";
        meta.error = "Cancelado por el usuario.";
      } else if (code === 0) {
        meta.status = "done";
      } else if (code === 2) {
        meta.status = "done";
        meta.error =
          "Exit 2: la corrida terminó con error turns (fallos de infraestructura, ej. rate limits). Los resultados sí se exportaron.";
      } else {
        meta.status = "failed";
        if (!meta.error) meta.error = `run.py salió con código ${code}. Revisá el log.`;
      }
      try {
        const after = fs
          .readdirSync(RUNS_DIR)
          .filter((d) => !beforeDirs.has(d))
          .sort();
        if (after.length > 0) meta.newRunDir = after[after.length - 1];
      } catch {
        // directory scan is best-effort
      }
      this.appendLog(id, `\n[web] job ${meta.status} (exit=${code})\n`);
      this.persist(meta);
      this.active = null;
      this.pump();
    });
  }

  cancel(id: string): JobMeta | null {
    this.init();
    const meta = this.metas.get(id);
    if (!meta) return null;
    if (meta.status === "queued") {
      this.queue = this.queue.filter((q) => q !== id);
      meta.status = "cancelled";
      meta.finishedAt = new Date().toISOString();
      meta.error = "Cancelado antes de empezar.";
      this.persist(meta);
      return meta;
    }
    if (meta.status === "running" && this.active && this.active.id === id) {
      const child = this.active.child;
      this.active.cancelled = true;
      this.appendLog(id, "\n[web] cancelación solicitada…\n");
      try {
        if (process.platform === "win32" && child.pid) {
          spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], {
            windowsHide: true,
          });
        } else {
          child.kill("SIGTERM");
        }
      } catch {
        // if the kill call fails the close handler still settles the job
      }
      return meta;
    }
    return meta;
  }
}

const globalStore = globalThis as unknown as { __benchJobManager?: JobManager };

export function getJobManager(): JobManager {
  if (!globalStore.__benchJobManager) {
    globalStore.__benchJobManager = new JobManager();
  }
  return globalStore.__benchJobManager;
}

/** Authoritative validation + enqueue (used by POST /api/jobs). */
export function validateAndEnqueue(req: ExperimentRequest): {
  errors: string[];
  sweepId?: string;
  jobs?: JobMeta[];
} {
  const catalog = getCatalog();
  const { errors, specs } = expandExperiment(req, catalogIds(catalog));
  if (errors.length > 0) return { errors };
  const { sweepId, jobs } = getJobManager().enqueueSpecs(specs);
  return { errors: [], sweepId, jobs };
}
