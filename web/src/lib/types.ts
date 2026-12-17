/**
 * Shared types between server and client. Partial TypeScript mirrors of
 * `core/schemas.py` (`BenchmarkRunSummary`, `TurnResult`, `AssertionRule`).
 */

/** One row of `outputs/runs/<ts>/summary.csv`, parsed by column name. */
export type RunRow = {
  dir: string;
  run_id: string;
  scenario_id: string;
  model_id: string;
  prompt_id: string;
  agent_level: string;
  memory_backend: string | null;
  embedding_model_id: string | null;
  top_k: number | null;
  chunk_size: number | null;
  chunk_overlap: number | null;
  documents_ingested: number | null;
  total_turns: number;
  total_assertions: number;
  passed_assertions: number;
  failed_assertions: number;
  pass_rate: number;
  retrieval_assertions_total: number | null;
  retrieval_assertions_evaluated: number | null;
  retrieval_assertions_passed: number | null;
  retrieval_recall: number | null;
  retrieval_recall_ci_low: number | null;
  retrieval_recall_ci_high: number | null;
  max_tool_calls: number | null;
  total_tool_calls: number | null;
  error_turns: number;
  error_rate: number;
  total_latency_ms: number;
  avg_latency_per_turn_ms: number;
  total_tokens: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  input_cost_usd: number | null;
  output_cost_usd: number | null;
  total_cost_usd: number | null;
  timestamp: string;
  /** Enriched from the scenario catalog (derived from the YAML path). */
  theme: string | null;
  category: string | null;
};

export type AssertionDetail = {
  rule_type: string;
  value: string;
  passed: boolean;
  found_in_response?: boolean;
  matched_chunks?: string[];
};

export type RetrievedMemory = {
  chunk_id?: string;
  session_id?: string;
  turn_number?: number;
  source?: string;
  content?: string;
  score?: number;
  rank?: number;
  char_count?: number;
  estimated_tokens?: number;
  metadata?: Record<string, unknown>;
};

export type TurnResult = {
  turn_number: number;
  user_input: string;
  agent_response: string;
  assertions_passed: number;
  assertions_failed: number;
  assertion_details: AssertionDetail[];
  latency_ms: number;
  token_usage?: Record<string, unknown> | null;
  status: string;
  error?: string | null;
  session_id?: string | null;
  role?: string | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  reasoning_tokens?: number | null;
  cached_prompt_tokens?: number | null;
  retrieved_memories?: RetrievedMemory[];
  appended_chunk_ids?: string[];
  total_cost_usd?: number | null;
};

/** One entry of `outputs/runs/<ts>/results.json`. */
export type RunSummary = {
  run_id: string;
  scenario_id: string;
  model_id: string;
  prompt_id: string;
  agent_level: string;
  total_turns: number;
  total_assertions: number;
  passed_assertions: number;
  failed_assertions: number;
  pass_rate: number;
  error_turns: number;
  error_rate: number;
  total_latency_ms: number;
  avg_latency_per_turn_ms: number;
  total_tokens: number;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  top_k?: number | null;
  chunk_size?: number | null;
  chunk_overlap?: number | null;
  retrieval_assertions_total?: number | null;
  retrieval_assertions_passed?: number | null;
  retrieval_recall?: number | null;
  retrieval_recall_ci_low?: number | null;
  retrieval_recall_ci_high?: number | null;
  total_cost_usd?: number | null;
  timestamp?: string;
  turn_results: TurnResult[];
};

/** Run detail payload without the (possibly huge) turn array. */
export type RunSummaryHeader = Omit<RunSummary, "turn_results">;

export type CatalogModel = {
  id: string;
  provider: string;
  pricing?: { input_per_mtok?: number | null; output_per_mtok?: number | null } | null;
};

export type CatalogEmbedding = {
  id: string;
  provider: string;
  dims?: number | null;
  description?: string | null;
};

export type CatalogScenario = {
  id: string;
  name: string;
  theme: string;
  category: string;
  threadClass: string;
  turns: number;
  docs: number;
  description?: string | null;
};

export type CatalogPrompt = {
  id: string;
  description: string;
};

export type CatalogLevel = {
  value: string;
  label: string;
  description: string;
};

export type Catalog = {
  models: CatalogModel[];
  embeddings: CatalogEmbedding[];
  scenarios: CatalogScenario[];
  prompts: CatalogPrompt[];
  levels: CatalogLevel[];
  root: string;
};

/** One run directory (`outputs/runs/<ts>/`) summary for the dashboard index. */
export type RunDirIndex = {
  dir: string;
  tupleCount: number;
  models: string[];
  levels: string[];
  prompts: string[];
  scenarioCount: number;
  passed: number;
  total: number;
  passRate: number | null;
  failedTuples: number;
  errorTurns: number;
  totalTokens: number;
  totalCostUsd: number | null;
  hasRecall: boolean;
  firstTimestamp: string | null;
  lastTimestamp: string | null;
};

/** Sort keys accepted by `queryRunIndex` / `GET /api/runs`. */
export type RunSort =
  | "date_desc"
  | "date_asc"
  | "pass_desc"
  | "pass_asc"
  | "level_asc"
  | "tuples_desc"
  | "scenarios_desc"
  | "tokens_desc"
  | "cost_desc"
  | "errors_desc";

/** Response of `GET /api/runs` (paginated run index). */
export type RunPageResult = {
  items: RunDirIndex[];
  page: number;
  pageSize: number;
  /** Runs after the level filter (before pagination). */
  total: number;
  /** All runs in outputs/runs (unfiltered). */
  all: number;
  hasMore: boolean;
  /** Distinct levels present in the index, ordered L0 → L2b. */
  levels: string[];
};

