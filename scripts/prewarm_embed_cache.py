#!/usr/bin/env python3
"""Pre-warm the ingestion-embedding cache without running any scenario.

The L2 cold-embed of the LongMemEval oracle is ~15k chunks (~8 h on CPU
Ollama) and is paid once: every later run reuses
``<embed-cache>/<embedding_id>.sqlite``. This script fills that cache directly:

* chunks ``_transcripts/*.md`` with the **same** ``RecursiveCharacterTextSplitter``
  the vector backend uses (``--chunk-size`` / ``--chunk-overlap`` must match the
  L2 run), mirroring ``VectorMemoryBackend._chunk_record`` (short documents stay
  one chunk);
* calls ``create_embeddings(embedding_id, cache_dir=...)`` — the same
  content-addressed wrapper the runner uses (key = sha256(model, dims, text)),
  so the keys are byte-identical to what the L2 run looks up;
* embeds only the misses, batch by batch, through the cached client. It is
  **resumable**: re-running skips every chunk already stored (cache hits cost
  0 provider calls).

Nothing here touches the chat model — only the embedding client is created.
Query embeddings are never cached, so a later run still pays one live query
embedding per scenario (plus the probe/answer chunk appended during the run).

Usage::

    python scripts/prewarm_embed_cache.py \
        --dataset-dir datasets/external/longmemeval/scenarios/oracle_500 \
        --embedding-model qwen3-embedding-0.6b \
        --embed-cache outputs/embed_cache/longmemeval \
        --chunk-size 1200 --chunk-overlap 200 --embed-batch-size 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/prewarm_embed_cache.py`
    sys.path.insert(0, str(REPO_ROOT))

load_dotenv()

from core.model_factory import create_embeddings  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "models.yaml"
TRANSCRIPTS_DIRNAME = "_transcripts"


def collect_chunks(
    transcripts_dir: Path | str, *, chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Chunk every unique transcript exactly like the vector backend does.

    Mirrors ``VectorMemoryBackend._chunk_record``: content fitting in one
    chunk stays whole; longer content is split with the same
    ``RecursiveCharacterTextSplitter(chunk_size, chunk_overlap)``. Duplicate
    chunk texts are collapsed (the cache is content-addressed anyway).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})"
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    unique: dict[str, None] = {}
    for path in sorted(Path(transcripts_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if len(text) <= chunk_size:
            pieces = [text]
        else:
            pieces = [piece for piece in splitter.split_text(text) if piece.strip()]
        for piece in pieces:
            unique.setdefault(piece, None)
    return list(unique)


def prewarm(
    chunks: list[str],
    embeddings: Any,
    *,
    batch_size: int = 8,
    limit: int | None = None,
    progress: Callable[[int, int, dict[str, int], float], None] | None = None,
) -> dict[str, Any]:
    """Embed ``chunks`` through the cached client; returns counters.

    ``embedded`` counts vectors actually sent to the provider this run,
    ``cached`` counts chunks served from SQLite (already warm).
    """
    selected = chunks if limit is None else chunks[: max(0, limit)]
    batches = [
        selected[start : start + batch_size]
        for start in range(0, len(selected), batch_size)
    ]
    stats: dict[str, Any] = {
        "chunks": len(selected),
        "embedded": 0,
        "cached": 0,
        "batches": len(batches),
    }
    started = time.perf_counter()
    for index, batch in enumerate(batches, start=1):
        embeddings.embed_documents(batch)
        last = getattr(embeddings, "last_call_stats", None) or {}
        stats["embedded"] += int(last.get("misses", 0))
        stats["cached"] += int(last.get("hits", 0))
        if progress is not None:
            progress(index, len(batches), stats, time.perf_counter() - started)
    stats["elapsed_s"] = round(time.perf_counter() - started, 1)
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-warm the ingestion-embedding cache (no chat LLM calls).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Imported scenario root (holds _transcripts/)",
    )
    parser.add_argument(
        "--embed-cache",
        type=Path,
        required=True,
        help="Cache directory (same value as run.py --embed-cache)",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="qwen3-embedding-0.6b",
        help="Embedding model ID from configs/models.yaml",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Must match the L2 run --chunk-size",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Must match the L2 run --chunk-overlap",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=8,
        help="Chunks per provider request (same as run.py --embed-batch-size)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="models.yaml path",
    )
    parser.add_argument(
        "--limit-chunks",
        type=int,
        default=None,
        help="Only warm the first N chunks (smoke)",
    )
    return parser


def _progress_printer(total_chunks: int):
    def progress(index: int, batches: int, stats: dict[str, Any], elapsed: float) -> None:
        fraction = index / batches if batches else 1.0
        eta = elapsed * (1.0 - fraction) / fraction if fraction > 0 else 0.0
        print(
            f"[batch {index}/{batches}] new={stats['embedded']} "
            f"cached={stats['cached']} of {total_chunks} | "
            f"elapsed={elapsed:.0f}s eta~{eta:.0f}s",
            flush=True,
        )

    return progress


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    transcripts = args.dataset_dir / TRANSCRIPTS_DIRNAME
    if not transcripts.is_dir():
        print(
            f"Error: {transcripts} not found — pass the --dataset-dir of an "
            "imported scenario root."
        )
        return 2
    try:
        chunks = collect_chunks(
            transcripts,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 2
    if not chunks:
        print(f"Error: no transcript chunks found under {transcripts}")
        return 2
    if args.limit_chunks is not None:
        chunks = chunks[: max(0, args.limit_chunks)]
    print(
        f"Chunks to warm: {len(chunks)} "
        f"(chunk_size={args.chunk_size}, chunk_overlap={args.chunk_overlap})",
        flush=True,
    )
    try:
        embeddings = create_embeddings(
            args.embedding_model,
            config_path=args.config,
            cache_dir=args.embed_cache,
        )
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error: could not build embeddings client: {exc}")
        return 2

    cache = getattr(embeddings, "cache", None)
    cache_path = getattr(embeddings, "cache_path", None)
    try:
        stats = prewarm(
            chunks,
            embeddings,
            batch_size=args.embed_batch_size,
            progress=_progress_printer(len(chunks)),
        )
        rows = cache.count() if cache is not None else None
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error while embedding: {exc}")
        return 2
    finally:
        if cache is not None:
            cache.close()

    print(
        f"Done: embedded {stats['embedded']} new vector(s), "
        f"{stats['cached']} cached chunk(s), {stats['elapsed_s']}s"
    )
    if cache_path is not None and rows is not None:
        print(f"Cache: {cache_path} ({rows} vector(s))")
    print(
        "Re-run to resume. The L2 run must use the same --embed-cache, "
        "--embedding-model, --chunk-size and --chunk-overlap."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

