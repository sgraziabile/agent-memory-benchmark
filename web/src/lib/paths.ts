import fs from "node:fs";
import path from "node:path";

/**
 * Repo root detection.
 *
 * The Next.js app lives in `<repo>/web`, so when `next dev`/`next start` run
 * from the `web/` folder the benchmark repo root is the parent directory.
 * `BENCHMARK_ROOT` overrides it (e.g. to read a copy of `outputs/runs` kept on
 * another disk for a presentation).
 */
function detectRoot(): string {
  const env = process.env.BENCHMARK_ROOT;
  if (env && env.trim() !== "") return path.resolve(env);
  const cwd = process.cwd();
  const candidates = [path.resolve(cwd, ".."), cwd];
  for (const candidate of candidates) {
    try {
      if (fs.existsSync(path.join(candidate, "run.py"))) return candidate;
    } catch {
      // keep probing
    }
  }
  return path.resolve(cwd, "..");
}

export const BENCH_ROOT = detectRoot();
export const RUNS_DIR = path.join(BENCH_ROOT, "outputs", "runs");
export const CONFIGS_DIR = path.join(BENCH_ROOT, "configs");
export const CONVERSATIONS_DIR = path.join(BENCH_ROOT, "datasets", "conversations");
export const JOBS_DIR = path.join(BENCH_ROOT, ".web-jobs");
export const PYTHON_BIN = process.env.PYTHON_BIN?.trim() || "python";
