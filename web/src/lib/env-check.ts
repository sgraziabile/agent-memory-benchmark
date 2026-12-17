import fs from "node:fs";
import path from "node:path";
import { BENCH_ROOT } from "./paths";

/**
 * Presence-only check of the API keys declared in `.env` (never reads or
 * returns key values). `run.py` loads `.env` itself via python-dotenv, so a
 * job can still work even if the web server was started without those vars;
 * this is only a pre-flight warning for the experiment form.
 */
export function envPresence(): Record<string, boolean> {
  const keys = new Set<string>();
  const envFile = path.join(BENCH_ROOT, ".env");
  try {
    const text = fs.readFileSync(envFile, "utf8");
    for (const line of text.split(/\r?\n/)) {
      const m = /^\s*([A-Z0-9_]+)\s*=\s*(.*)$/.exec(line);
      if (m && m[2].trim() !== "") keys.add(m[1]);
    }
  } catch {
    // no .env on disk
  }
  for (const [k, v] of Object.entries(process.env)) {
    if (v && v.trim() !== "") keys.add(k);
  }
  const relevant = [
    "NANOGPT_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "OLLAMA_BASE_URL",
  ];
  const out: Record<string, boolean> = {};
  for (const k of relevant) out[k] = keys.has(k);
  return out;
}
