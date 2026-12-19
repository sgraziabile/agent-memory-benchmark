"""run.py — CLI entrypoint for agent-memory-benchmark.

Allows running benchmark scenarios against selected models and prompts
from the command line.

Examples:
    # Run a single scenario (NanoGPT subscription model):
    python run.py --model glm-5.3-flash --scenario belief_revision_01

    # Run with a custom provider-qualified model string:
    python run.py --model google:gemini-2.0-flash --scenario needle_haystack_01

    # Run with strict epistemic prompt:
    python run.py --model glm-5.3-flash --scenario belief_revision_01 --prompt strict_epistemic

    # Select agent level(s) by number — full registry names also accepted:
    python run.py --level 1 --model glm-5.3-flash --scenario belief_revision_01
    python run.py --level 0,1 --model glm-5.3-flash --scenario belief_revision_01

    # List available components:
    python run.py --list-models
    python run.py --list-scenarios
    python run.py --list-prompts
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env if present (python-dotenv is a declared dependency — a missing
# install must fail loudly, never silently skip the user's API keys).
load_dotenv()

from agents import AGENT_REGISTRY, resolve_level_ids
from agents.level_2_episodic_rag.backends.vector import VectorMemoryBackend
from agents.level_2_episodic_rag.graph import DEFAULT_TOP_K
from core.model_factory import create_embeddings, get_embedding_dims
from core.runner import BenchmarkRunner


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _resolve_backend_choice(raw: str) -> str:
    """Validate the ``--backend`` argument; return the single backend name.

    Comma-separated values (e.g. ``vector,markdown``) are reserved for a
    future multi-backend milestone — they are parsed here and rejected
    loudly so the flag's syntax stays stable when that lands.

    Raises:
        ValueError: on empty input, multiple backends, or an unknown name.
    """
    backends = [b.strip() for b in raw.split(",") if b.strip()]
    if not backends:
        raise ValueError("No memory backend specified — use --backend vector.")
    if len(backends) > 1:
        raise ValueError(
            f"Multi-backend runs ({raw!r}) are not supported yet — run one "
            "backend per invocation."
        )
    if backends[0] != "vector":
        raise ValueError(
            f"Memory backend {backends[0]!r} is not implemented yet. "
            "Available backends: vector"
        )
    return backends[0]


def _build_memory_backend(
    backend_name: str,
    embedding_model_id: str,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    embed_batch_size: int = 8,
    embed_cache_dir: Path | str | None = None,
) -> VectorMemoryBackend:
    """Construct the requested ``EpisodicMemoryBackend`` (L2+ levels only).

    ``vector`` → :class:`VectorMemoryBackend` backed by the registry
    embedding client (:func:`create_embeddings`) with its declared
    dimensionality (:func:`get_embedding_dims`) so the ``InMemoryStore``
    index is never built with a hardcoded vector size.

    ``chunk_size`` / ``chunk_overlap`` are exposed on the CLI (plan WS-D) so
    context-heavy document runs can sweep chunking without code edits; the
    backend validates that ``chunk_overlap < chunk_size``.

    ``embed_batch_size`` sets how many chunks are embedded per provider call
    (the backend writes them through ``InMemoryStore.batch()``); keep it small
    enough that a single call fits the embedding client's timeout.

    ``embed_cache_dir`` opts into the on-disk ingestion-embedding cache
    (``--embed-cache``): the client is wrapped so chunk vectors are reused
    across runs, while query embeddings stay live (they sit inside the
    measured retrieval window).
    """
    embeddings = create_embeddings(embedding_model_id, cache_dir=embed_cache_dir)
    dims = get_embedding_dims(embedding_model_id)
    return VectorMemoryBackend(
        embeddings,
        dims,
        embedding_id=embedding_model_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_batch_size=embed_batch_size,
    )



def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (extracted for testability)."""
    parser = argparse.ArgumentParser(
        description="agent-memory-benchmark: Experimental harness runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="glm-5.3-flash",
        help="Model ID from configs/models.yaml or 'provider:model_name'",
    )
    parser.add_argument(
        "--scenario",
        "-s",
        type=str,
        default="all",
        help="Scenario ID from datasets/conversations/, 'all' (default), or a comma-separated list",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Alternative scenario YAML root scanned instead of "
            "datasets/conversations (external-benchmark imports, e.g. "
            "datasets/external/longmemeval/scenarios)"
        ),
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default="baseline_react",
        help="Prompt ID from configs/prompts.yaml",
    )
    parser.add_argument(
        "--level",
        "-l",
        type=str,
        default="0",
        help="Agent level(s): number (0-4), full registry name, 'all', or comma-separated list",
    )
    parser.add_argument(
        "--backend",
        "-b",
        type=str,
        default="vector",
        help="Memory backend for levels that require one (L2+): 'vector' (default). Comma-separated lists are reserved for future multi-backend runs",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="qwen3-embedding-8b",
        help="Embedding model ID from the 'embeddings:' section of configs/models.yaml (vector backend only)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Retrieval cut-off for L2+ (0 disables retrieval entirely — a no-memory control)",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=3,
        metavar="N",
        help=(
            "Hard per-turn cap on the retrieval tool loop for agentic levels "
            "(L2b). Ignored by L0/L1/L2a, whose configurable is left untouched. "
            "The cap is recorded in results.json (tool_call_cap_hits)."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Max characters per chunk before splitting (L2+ ingestion and long turns)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Character overlap between adjacent chunks (must be < --chunk-size)",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=8,
        metavar="N",
        help=(
            "Chunks per embedding request. 8 ≈ 17-22 s on CPU Ollama; larger "
            "windows are faster but need the embedding timeout raised."
        ),
    )
    parser.add_argument(
        "--embed-cache",
        type=str,
        default=None,
        metavar="DIR",
        help=(
            "Directory for the on-disk ingestion-embedding cache (opt-in; "
            "one SQLite file per embedding model). Query embeddings are never "
            "cached. Off by default."
        ),
    )
    parser.add_argument(
        "--no-documents",

        action="store_true",
        help="Ignore scenario-declared documents and system_event attachments (control runs)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all registered models in configs/models.yaml and exit",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List all available benchmark scenarios and exit",
    )
    parser.add_argument(
        "--list-prompts",
        action="store_true",
        help="List all available system prompts and exit",
    )
    return parser


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args()
    setup_logging(args.verbose)

    runner = (
        BenchmarkRunner(dataset_dir=args.dataset_dir)
        if args.dataset_dir
        else BenchmarkRunner()
    )

    # ── Inspection helpers ───────────────────────────────────────────
    if args.list_models:
        models = runner.load_model_ids()
        print("\nRegistered Models (configs/models.yaml):")
        for mid in models:
            print(f"  - {mid}")
        return 0

    if args.list_scenarios:
        scenarios = runner.load_scenarios()
        print(
            "\nAvailable Scenarios "
            "(datasets/conversations/{single,multi}_thread/):"
        )
        for sc in scenarios:
            docs = f", {len(sc.documents)} docs" if sc.documents else ""
            print(
                f"  - {sc.id:22s} ({sc.category}) — "
                f"{len(sc.turns)} turns{docs}: {sc.name}"
            )
        return 0

    if args.list_prompts:
        prompts = runner.load_prompts()
        print("\nAvailable Prompts (configs/prompts.yaml):")
        for pid, pdata in prompts.items():
            print(f"  - {pid:18s} — {pdata.get('description', '')}")
        return 0

    # ── Level resolution ('0', '1', '0,1', 'all', or full names) ──────
    try:
        level_ids = resolve_level_ids(args.level)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    # ── Memory backend resolution (validated once, before any run) ──
    # Only levels with requires_memory_backend=True actually construct one;
    # L0/L1 never need an embedding API key (full backward compatibility).
    try:
        backend_name = _resolve_backend_choice(args.backend)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    # ── Memory knobs (plan WS-D) ─────────────────────────────────────────
    # Validated once, before any run, so a bad sweep parameter can never
    # burn embedding tokens on the first tuple before failing.
    if args.top_k < 0:
        print("Error: --top-k must be >= 0 (0 disables retrieval entirely).")
        return 1
    if args.chunk_size <= 0:
        print("Error: --chunk-size must be > 0.")
        return 1
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        print("Error: --chunk-overlap must be >= 0 and < --chunk-size.")
        return 1
    if args.embed_batch_size < 1:
        print("Error: --embed-batch-size must be >= 1.")
        return 1
    # An empty --embed-cache string would silently create the cache file in the
    # working directory; make "off" (omit the flag) the only way to disable it.
    embed_cache_dir = (args.embed_cache or "").strip() or None
    if args.embed_cache is not None and embed_cache_dir is None:
        print("Error: --embed-cache needs a directory (omit the flag for no cache).")
        return 1


    # ── Filter setup ─────────────────────────────────────────────────
    scenario_ids = (
        None
        if args.scenario.strip().lower() == "all"
        else [s.strip() for s in args.scenario.split(",") if s.strip()]
    )
    prompt_ids = [args.prompt]
    model_ids = [args.model]

    # ── Model validation (once, before the per-level loop) ───────────
    # Registry IDs run via run_matrix; 'provider:model_name' strings run
    # inline — scenario/prompt are validated up front so the loop never
    # repeats that work.
    inline_model = ":" in args.model
    scenarios = None
    prompt_content = None
    if not inline_model:
        registered_models = runner.load_model_ids()
        if args.model not in registered_models:
            print(f"Error: Model '{args.model}' not found in configs/models.yaml.")
            print(f"Available registered models: {', '.join(registered_models)}")
            print("Tip: If you want to use an unregistered model, use the 'provider:model_name' format.")
            print(f"     Example: --model google:{args.model}")
            return 1
    else:
        scenarios = runner.load_scenarios(filter_ids=scenario_ids)
        if not scenarios:
            print(f"Error: Scenario '{args.scenario}' not found.")
            return 1

        prompts = runner.load_prompts()
        if args.prompt not in prompts:
            print(f"Error: Prompt '{args.prompt}' not found.")
            return 1

        prompt_content = prompts[args.prompt]["content"]

    print("\n" + "=" * 60)
    print("AGENT MEMORY BENCHMARK — EXECUTION RUN")
    print("=" * 60)
    print(f"  Level:    {', '.join(level_ids)}")
    print(f"  Model:    {args.model}")
    print(f"  Prompt:   {args.prompt}")
    print(f"  Scenario: {args.scenario}")
    if args.dataset_dir:
        print(f"  Dataset:  {args.dataset_dir}")
    if any(
        getattr(AGENT_REGISTRY[lid], "requires_memory_backend", False)
        for lid in level_ids
    ):
        print(
            f"  Backend:  {backend_name} (embedding model: {args.embedding_model})"
        )
        print(
            f"  Memory:   top_k={args.top_k}, chunk_size={args.chunk_size}, "
            f"chunk_overlap={args.chunk_overlap}, "
            f"documents={'off' if args.no_documents else 'on'}, "
            f"embed_cache={embed_cache_dir or 'off'}"
        )

    print("=" * 60 + "\n")

    # ── Execute one pass per level ────────────────────────────────────
    # Per-pass exports are suppressed (run_matrix(export=False), deferred
    # for the inline path) so ONE invocation writes ONE results directory
    # containing every requested level.
    all_results: list = []
    for level_id in level_ids:
        if len(level_ids) > 1:
            print(f"\n─── Level: {level_id} ────────────────────────")

        agent = AGENT_REGISTRY[level_id]()
        graph = agent.build_graph()

        # Tool-loop budget (L2b only). Levels without a tool loop must not gain
        # a configurable key they ignore: their recorded run identity would
        # change for no scientific gain (same discipline as the backend keys
        # injected just below).
        tool_budget = (
            args.max_tool_calls
            if getattr(agent, "supports_tool_calls", False)
            else None
        )

        # ── Memory backend lifecycle (plan §4.3, Milestone 5) ─────────
        # Constructed ONLY for levels that require one, so L0/L1 never
        # touches the embedding API (backward compatible, no keys needed).
        # The backend + identity dict flow into run_matrix / run_single,
        # which inject them via config["configurable"] for the graph,
        # export the snapshot before returning, and reset after each
        # tuple for isolation.
        memory_backend = None
        memory_backend_config: dict | None = None
        if getattr(agent, "requires_memory_backend", False):
            try:
                memory_backend = _build_memory_backend(
                    backend_name,
                    args.embedding_model,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.chunk_overlap,
                    embed_batch_size=args.embed_batch_size,
                    embed_cache_dir=embed_cache_dir,
                )

            except Exception as exc:
                print(
                    f"Error: Could not construct {backend_name!r} memory "
                    f"backend with embedding model {args.embedding_model!r}: {exc}"
                )
                return 1
            # Identity recorded in every summary/manifest: top_k and chunking
            # are swept dimensions for context-heavy document scenarios, so
            # they must travel with the results (plan WS-D).
            memory_backend_config = {
                "backend": backend_name,
                "embedding_model_id": args.embedding_model,
                "top_k": args.top_k,
                "chunk_size": args.chunk_size,
                "chunk_overlap": args.chunk_overlap,
                # Batching identity: how many chunks went into one embedding
                # request (and therefore how a slow ingestion is explained).
                "embed_batch_size": args.embed_batch_size,
                # Ingestion-cache identity: a warm run must be distinguishable
                # from a cold one *in the artifact*, never from speed alone.
                "embed_cache": embed_cache_dir,
            }
            print(
                f"  Memory backend: {backend_name} "
                f"(embedding: {args.embedding_model}, top_k={args.top_k}, "
                f"chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap}, "
                f"embed_batch_size={args.embed_batch_size}, "
                f"embed_cache={embed_cache_dir or 'off'})"
            )

        if tool_budget is not None:
            print(f"  Tool loop budget: max_tool_calls={tool_budget}")


        if inline_model:
            # Inline path mirrors run_matrix: snapshots land under the
            # shared run dir's memory/ tree, and the backend is reset
            # after every scenario (the snapshot was already exported
            # inside run_single, before it returned).
            snapshot_dir = None
            if memory_backend is not None:
                snapshot_dir = runner.ensure_shared_run_dir() / "memory"
            for sc in scenarios:
                summary = runner.run_single(
                    scenario=sc,
                    prompt_id=args.prompt,
                    prompt_content=prompt_content,
                    model_id=args.model,
                    agent_graph=graph,
                    agent_level=agent.level,
                    memory_backend=memory_backend,
                    memory_backend_config=memory_backend_config,
                    snapshot_dir=snapshot_dir,
                    documents_enabled=not args.no_documents,
                    max_tool_calls=tool_budget,
                )
                if memory_backend is not None:
                    memory_backend.reset()
                all_results.append(summary)
        else:
            all_results.extend(
                runner.run_matrix(
                    agent_graph=graph,
                    agent_level=agent.level,
                    scenario_ids=scenario_ids,
                    prompt_ids=prompt_ids,
                    model_ids=model_ids,
                    export=False,
                    memory_backend=memory_backend,
                    memory_backend_config=memory_backend_config,
                    documents_enabled=not args.no_documents,
                    max_tool_calls=tool_budget,
                )
            )

    if not all_results:
        print("No runs executed. Check your scenario, model, or prompt IDs.")
        return 1

    # Single export per invocation — the directory covers all levels.
    run_dir = runner._export_results(all_results)
    _print_run_report(all_results, run_dir)
    return _error_exit_code(all_results)


def _error_exit_code(results: list) -> int:
    """Return 2 if any turn errored (e.g. provider rate limits), else 0.

    Distinct from 1 (invalid IDs/configuration) so shell wrappers can retry
    only the combinations that hit infrastructure failures. A re-run gets a
    fresh thread_id, so the retried conversation starts clean.
    """
    error_turns = sum(res.error_turns for res in results)
    if error_turns:
        print(
            f"\n⚠  {error_turns} error turn(s) detected (e.g. API rate limits)."
            " Exit code 2 — re-run this combination when quotas reset."
        )
        return 2
    return 0


def _print_run_report(results: list, run_dir: Path | None = None) -> None:
    print("\n" + "=" * 60)
    print("EXECUTION SUMMARY")
    print("=" * 60)
    for res in results:
        pass_pct = res.pass_rate * 100
        print(f"Scenario:     {res.scenario_id}")
        print(f"Model:        {res.model_id}")
        print(f"Prompt:       {res.prompt_id}")
        print(f"Total Turns:  {res.total_turns}")
        if res.error_turns:
            print(f"Error Turns:  {res.error_turns} ({res.error_rate * 100:.1f}%) — excluded from metrics")
        print(f"Assertions:   {res.passed_assertions}/{res.total_assertions} passed ({pass_pct:.1f}%)")
        if res.retrieval_assertions_total > 0:
            recall = res.retrieval_recall or 0.0
            ci = ""
            if res.retrieval_recall_ci_low is not None:
                ci = (
                    f"  CI95 [{res.retrieval_recall_ci_low * 100:.0f}%, "
                    f"{res.retrieval_recall_ci_high * 100:.0f}%]"
                )
            print(
                f"Retrieval:    {res.retrieval_assertions_passed}/"
                f"{res.retrieval_assertions_total} must_retrieve pins hit "
                f"({recall * 100:.1f}%){ci}"
            )
            lost = res.retrieval_assertions_total - res.retrieval_assertions_evaluated
            if lost:
                print(
                    f"              {lost} declared pin(s) never evaluated "
                    "(infrastructure error) - scored as misses"
                )
        print(f"Avg Latency:  {res.avg_latency_per_turn_ms:.1f} ms/turn")
        print(f"Total Time:   {res.total_latency_ms:.1f} ms")
        if res.total_tokens > 0:
            print(f"Total Tokens: {res.total_tokens:,} (prompt: {res.prompt_tokens:,}, completion: {res.completion_tokens:,})")
        priced = (
            res.input_cost_per_mtok is not None
            or res.output_cost_per_mtok is not None
        )
        if priced:
            print(
                f"Total Cost:   ${res.total_cost_usd:.6f} "
                f"(input: ${res.input_cost_usd:.6f}, output: ${res.output_cost_usd:.6f})"
            )
        print("-" * 60)
        print("Detailed Turn Breakdown:")
        for tr in res.turn_results:
            if tr.status == "error":
                print(f"  [Turn {tr.turn_number}] (ERROR) latency={tr.latency_ms:.1f}ms — excluded from metrics")
                print(f"    User:     {tr.user_input[:80]}...")
                print(f"    Error:    {tr.error}")
                continue
            status = "PASS" if tr.assertions_failed == 0 else "FAIL"
            tok_info = ""
            if tr.token_usage:
                t_count = tr.token_usage.get("total_tokens") or (
                    (tr.token_usage.get("input_tokens", 0) or tr.token_usage.get("prompt_tokens", 0)) +
                    (tr.token_usage.get("output_tokens", 0) or tr.token_usage.get("completion_tokens", 0))
                )
                if t_count:
                    tok_info = f" tokens={t_count}"
                if priced:
                    tok_info += f" cost=${tr.total_cost_usd:.6f}"
            print(f"  [Turn {tr.turn_number}] ({status}) latency={tr.latency_ms:.1f}ms{tok_info}")
            print(f"    User:     {tr.user_input[:80]}...")
            print(f"    Agent:    {tr.agent_response[:100]}...")
            if tr.assertion_details:
                for a in tr.assertion_details:
                    mark = "[PASS]" if a["passed"] else "[FAIL]"
                    print(f"      {mark} {a['rule_type']}: '{a['value']}'")
        print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
