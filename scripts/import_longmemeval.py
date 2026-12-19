#!/usr/bin/env python3
"""Materialize LongMemEval instances as harness scenarios (external anchor).

LongMemEval (Wu et al., ICLR 2025, MIT; HuggingFace ``xiaowu0162/longmemeval-cleaned``)
asks one question against a compiled, timestamped chat history. This importer
freezes every selected instance into the harness-native shape:

* **History -> ``documents:``** — one transcript file per haystack session
  (``_transcripts/<sha1>.md``), declared as a ``DocumentSpec`` whose ``doc_id``
  is ``sess_<session_id>__``. Documents are ingested by the runner **without
  invoking the chat model** (embedding cost only), which is what makes a
  40-session history affordable, and each scenario carries exactly one probe
  turn, so no probe can contaminate the next one in L2 (the backend has no
  snapshot restore and appends every chat turn it sees).
* **Question -> the single ``user`` turn**, with the gold answer kept in
  ``metadata``. Free-form grading is external: export hypotheses
  (``question_id`` + ``hypothesis`` JSONL) and run LongMemEval's
  ``src/evaluation/evaluate_qa.py`` (LLM judge, ``gpt-4o-2024-08-06``).
* **Evidence -> ``must_retrieve_chunk`` pins** from ``answer_session_ids``,
  skipped for the abstention instances (``question_id`` ends with ``_abs``):
  the official retrieval metric excludes the 30 abstention questions, and
  their ``answer_session_ids`` do not mark an answer location.

The doc id carries a trailing ``__`` delimiter so a pin for
``answer_4be1b6b4_1`` can never match the chunk of ``answer_4be1b6b4_10``
(``must_retrieve_chunk`` is a substring match on ``chunk_id``).

Usage::

    python scripts/import_longmemeval.py \
        --input datasets/external/longmemeval/raw/longmemeval_oracle.json \
        --out datasets/external/longmemeval/scenarios \
        --variant oracle

    python run.py --dataset-dir datasets/external/longmemeval/scenarios \
        --scenario lme_oracle_gpt4_2655b836 --level 2 --model <id> \
        --prompt baseline_react --backend vector --top-k 5

The script is deterministic and idempotent: it validates every scenario with
``core.schemas.BenchmarkScenario`` (the schema the runner loads) before writing
anything, removes only its own artifacts (``lme_*.yaml`` + ``_transcripts/``)
and rewrites them from the input file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/import_longmemeval.py`
    sys.path.insert(0, str(REPO_ROOT))

from core.schemas import BenchmarkScenario  # noqa: E402

BENCHMARK = "longmemeval"
SCENARIO_PREFIX = "lme"
TRANSCRIPTS_DIRNAME = "_transcripts"
MANIFEST_NAME = "_manifest.json"
#: Trailing delimiter that makes the session doc id collision-safe under
#: substring pin matching (``..._1__`` never matches ``..._10__``).
EXTERNAL_SUFFIX = "__"
REQUIRED_FIELDS = (
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_dates",
    "haystack_session_ids",
    "haystack_sessions",
    "answer_session_ids",
)
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


# ── Naming ───────────────────────────────────────────────────────────────────


def _safe_token(raw: str) -> str:
    """Filesystem/YAML-safe token for scenario ids and session doc ids."""
    return _UNSAFE.sub("_", str(raw)).strip("_")


def session_doc_id(session_id: str) -> str:
    """Doc id of one haystack session (``__`` suffix is load-bearing)."""
    return f"sess_{_safe_token(session_id)}{EXTERNAL_SUFFIX}"


def session_pin_value(session_id: str) -> str:
    """``must_retrieve_chunk`` value matching the preloaded session document."""
    return f"doc_{session_doc_id(session_id)}"


def scenario_id(variant: str, question_id: str) -> str:
    """Harness scenario id: ``lme_<variant>_<question_id>``."""
    return f"{SCENARIO_PREFIX}_{_safe_token(variant)}_{_safe_token(question_id)}"


def is_abstention(question_id: str) -> bool:
    """LongMemEval marks the 30 abstention questions with a ``_abs`` suffix."""
    return str(question_id).endswith("_abs")


# ── Validation & selection ──────────────────────────────────────────────────


def validate_instance(raw: Any) -> dict[str, Any]:
    """Fail fast on an instance that cannot be mapped losslessly."""
    if not isinstance(raw, dict):
        raise ValueError(f"instance is not a JSON object: {raw!r}")
    missing = [key for key in REQUIRED_FIELDS if key not in raw]
    if missing:
        raise ValueError(
            f"instance {raw.get('question_id')!r} is missing field(s): {missing}"
        )
    session_ids = raw["haystack_session_ids"]
    if (
        len(raw["haystack_sessions"]) != len(session_ids)
        or len(raw["haystack_dates"]) != len(session_ids)
    ):
        raise ValueError(
            f"instance {raw['question_id']!r}: haystack_sessions / haystack_dates / "
            "haystack_session_ids lengths differ"
        )
    if not str(raw["question"]).strip():
        raise ValueError(f"instance {raw['question_id']!r} has a blank question")
    return raw


def select_instances(
    instances: list[dict[str, Any]],
    *,
    limit: int | None,
    stratify: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministic subset selection, stratified by ``question_type`` by default.

    Quotas are proportional to each type's share of the file (largest-remainder
    rounding), so a subsample keeps the benchmark's ability mix (temporal /
    multi-session / knowledge-update / ...). Selection is sorted by
    ``question_id`` so the output order never depends on the input order.
    """
    ordered = sorted(instances, key=lambda item: str(item["question_id"]))
    if limit is None or limit >= len(ordered):
        return ordered
    if limit <= 0:
        raise ValueError("--limit must be >= 1")
    if stratify != "question_type":
        chosen = random.Random(seed).sample(ordered, limit)
        return sorted(chosen, key=lambda item: str(item["question_id"]))

    groups: dict[str, list[dict[str, Any]]] = {}
    for item in ordered:
        groups.setdefault(str(item["question_type"]), []).append(item)
    total = len(ordered)
    quotas = {key: limit * len(items) / total for key, items in groups.items()}
    take = {key: min(len(groups[key]), int(quotas[key])) for key in groups}
    remaining = limit - sum(take.values())
    while remaining > 0:
        room = [key for key in sorted(groups) if take[key] < len(groups[key])]
        if not room:  # pragma: no cover - defensive: limit <= total guarantees room
            break
        best = max(
            room,
            key=lambda key: (
                quotas[key] - int(quotas[key]),
                len(groups[key]),
                key,
            ),
        )
        take[best] += 1
        remaining -= 1

    chosen: list[dict[str, Any]] = []
    for key in sorted(groups):
        pool = list(groups[key])
        random.Random(f"{seed}:{key}").shuffle(pool)
        chosen.extend(pool[: take[key]])
    return sorted(chosen, key=lambda item: str(item["question_id"]))


# ── Rendering ────────────────────────────────────────────────────────────────


def render_transcript(session_id: str, date: str, turns: list[dict[str, Any]]) -> str:
    """Render one haystack session as a plain-text document.

    The session date goes in the header (temporal-reasoning questions are
    answerable only if the timestamps survive into the memory text) and each
    turn keeps its role, so ``assistant`` facts stay attributable too.
    """
    lines = [f"Session: {session_id}", f"Date: {date}", ""]
    for turn in turns or []:
        role = str(turn.get("role") or "user")
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_scenario(
    instance: dict[str, Any], variant: str, *, pins: bool = True
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Map one LongMemEval instance to a scenario dict + transcript payloads.

    Returns:
        ``(scenario, transcripts)`` where ``transcripts`` is a list of
        ``(relative_path, text)`` entries (``_transcripts/<sha1>.md``) shared
        by content hash across the whole import.
    """
    question_id = str(instance["question_id"])
    question_type = str(instance["question_type"])
    abstention = is_abstention(question_id)
    session_ids = [str(s) for s in instance["haystack_session_ids"]]
    dates = [str(d) for d in instance["haystack_dates"]]
    sessions = instance["haystack_sessions"]

    documents: list[dict[str, Any]] = []
    transcripts: list[tuple[str, str]] = []
    for session_id, date, turns in zip(session_ids, dates, sessions):
        text = render_transcript(session_id, date, turns)
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        relative_path = f"{TRANSCRIPTS_DIRNAME}/{digest}.md"
        documents.append(
            {
                "doc_id": session_doc_id(session_id),
                "path": relative_path,
                "metadata": {
                    "benchmark": BENCHMARK,
                    "session_id": session_id,
                    "session_date": date,
                },
            }
        )
        transcripts.append((relative_path, text))

    answer_ids = [str(s) for s in instance.get("answer_session_ids") or []]
    known = set(session_ids)
    pinned_ids = (
        [sid for sid in answer_ids if sid in known]
        if (pins and not abstention)
        else []
    )
    assertions = [
        {"type": "must_retrieve_chunk", "value": session_pin_value(sid)}
        for sid in pinned_ids
    ]

    scenario: dict[str, Any] = {
        "id": scenario_id(variant, question_id),
        "name": f"LongMemEval {variant} - {question_type} - {question_id}",
        "description": (
            f"Imported LongMemEval ({variant}) instance {question_id}: a "
            f"{question_type} question asked after {len(session_ids)} timestamped "
            "history session(s) preloaded as documents. Graded externally with "
            "LongMemEval's evaluate_qa.py (LLM judge) on the probe response; the "
            "gold answer lives in metadata."
        ),
        "category": f"{BENCHMARK}_{question_type}",
        "metadata": {
            "source": BENCHMARK,
            "benchmark_version": "longmemeval-cleaned",
            "variant": variant,
            "question_id": question_id,
            "question_type": question_type,
            "abstention": abstention,
            "gold_answer": str(instance["answer"]),
            "question_date": str(instance["question_date"]),
            "answer_session_ids": answer_ids,
            "pinned_session_ids": pinned_ids,
            "haystack_session_count": len(session_ids),
            "session_dates": dates,
            "grading": (
                "external: export hypotheses ({question_id, hypothesis} JSONL) and "
                "run LongMemEval src/evaluation/evaluate_qa.py"
            ),
        },
        "documents": documents,
        "turns": [
            {
                "turn_number": 1,
                "role": "user",
                "content": str(instance["question"]),
                "assertions": assertions,
            }
        ],
    }
    return scenario, transcripts


# ── Writing ──────────────────────────────────────────────────────────────────


def _dump_yaml(payload: dict[str, Any]) -> str:
    """Deterministic YAML, never wrapped (questions are single long lines)."""
    return yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True, width=100_000
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(
    instances: list[dict[str, Any]],
    out_dir: Path | str,
    *,
    variant: str,
    pins: bool = True,
    selection: dict[str, Any] | None = None,
    source: Path | None = None,
) -> dict[str, Any]:
    """Validate everything first, then materialize scenarios + transcripts.

    Raises:
        ValueError: when an instance cannot be mapped or fails
            ``BenchmarkScenario`` validation. Nothing is written in that case.
    """
    out_dir = Path(out_dir)
    prepared: list[tuple[dict[str, Any], str, list[tuple[str, str]]]] = []
    for instance in instances:
        scenario, transcripts = build_scenario(instance, variant, pins=pins)
        try:
            BenchmarkScenario(**scenario)  # the schema the runner will load
        except ValidationError as exc:  # pragma: no cover - defensive
            raise ValueError(
                f"scenario {scenario['id']!r} failed BenchmarkScenario validation: {exc}"
            ) from exc
        prepared.append((scenario, _dump_yaml(scenario), transcripts))

    # Only now touch the filesystem, and only our own artifacts.
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(f"{SCENARIO_PREFIX}_*.yaml"):
        stale.unlink()
    transcripts_dir = out_dir / TRANSCRIPTS_DIRNAME
    if transcripts_dir.is_dir():
        shutil.rmtree(transcripts_dir)

    written_transcripts: set[str] = set()
    for scenario, yaml_text, transcripts in prepared:
        (out_dir / f"{scenario['id']}.yaml").write_text(
            yaml_text, encoding="utf-8", newline="\n"
        )
        for relative_path, text in transcripts:
            if relative_path in written_transcripts:
                continue
            target = out_dir / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
            written_transcripts.add(relative_path)

    entries = [
        {
            "scenario_id": scenario["id"],
            "question_id": scenario["metadata"]["question_id"],
            "question_type": scenario["metadata"]["question_type"],
            "abstention": scenario["metadata"]["abstention"],
            "sessions": scenario["metadata"]["haystack_session_count"],
            "pins": len(scenario["turns"][0]["assertions"]),
        }
        for scenario, _, _ in prepared
    ]
    manifest: dict[str, Any] = {
        "benchmark": BENCHMARK,
        "variant": variant,
        "source_file": str(source) if source is not None else None,
        "source_sha256": _file_sha256(source) if source is not None else None,
        "selection": selection or {},
        "scenario_count": len(entries),
        "transcript_count": len(written_transcripts),
        "pin_count": sum(entry["pins"] for entry in entries),
        "instances": entries,
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


# ── CLI ──────────────────────────────────────────────────────────────────────


def infer_variant(path: Path) -> str:
    """Guess the variant tag from the LongMemEval file name."""
    name = path.name.lower()
    if "oracle" in name:
        return "oracle"
    if "_s" in name:
        return "s"
    if "_m" in name:
        return "m"
    return "custom"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Import LongMemEval instances as harness scenarios (external anchor)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="LongMemEval JSON file (oracle / s_cleaned / m_cleaned)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output scenario root (pass it to run.py --dataset-dir)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant tag used in scenario ids (default: inferred from --input)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of imported instances (stratified by question_type)",
    )
    parser.add_argument(
        "--stratify",
        choices=("question_type", "none"),
        default="question_type",
        help="Stratification key used when --limit is set",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the --limit selection",
    )
    parser.add_argument(
        "--pins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Emit must_retrieve_chunk pins from answer_session_ids "
            "(always skipped for abstention instances)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path: Path = args.input
    if not input_path.is_file():
        print(f"Error: input file not found: {input_path}")
        return 2
    try:
        raw = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: could not read LongMemEval JSON {input_path}: {exc}")
        return 2
    if not isinstance(raw, list) or not raw:
        print(f"Error: {input_path} is not a non-empty JSON list of instances.")
        return 2
    try:
        instances = [validate_instance(item) for item in raw]
        selected = select_instances(
            instances, limit=args.limit, stratify=args.stratify, seed=args.seed
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return 2

    variant = args.variant or infer_variant(input_path)
    selection = {
        "total_available": len(instances),
        "limit": args.limit,
        "stratify": args.stratify,
        "seed": args.seed,
        "pins": bool(args.pins),
    }
    try:
        manifest = write_dataset(
            selected,
            args.out,
            variant=variant,
            pins=bool(args.pins),
            selection=selection,
            source=input_path,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 2

    abstention = sum(1 for entry in manifest["instances"] if entry["abstention"])
    print(
        f"Imported {manifest['scenario_count']} LongMemEval ({variant}) "
        f"instance(s) into {args.out}"
    )
    print(f"  transcripts: {manifest['transcript_count']} file(s)")
    print(f"  abstention:  {abstention}")
    print(f"  pins:        {manifest['pin_count']} must_retrieve_chunk rule(s)")
    print(f"  manifest:    {args.out / MANIFEST_NAME}")
    example = (
        manifest["instances"][0]["scenario_id"] if manifest["instances"] else "<id>"
    )
    print(
        f"  next: python run.py --dataset-dir {args.out} --scenario {example} "
        "--level 2 --model <id> --prompt baseline_react --backend vector --top-k 5"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




