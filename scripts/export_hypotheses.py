#!/usr/bin/env python3
"""Export LongMemEval hypotheses from harness ``results.json`` files.

Reads one or more ``results.json`` (a list of ``BenchmarkRunSummary`` dicts,
one per execution tuple) produced by ``run.py --dataset-dir <external root>``
and writes, per tuple, a JSONL file in the format LongMemEval's official
``evaluate_qa.py`` consumes::

    {"question_id": "gpt4_2655b836", "hypothesis": "<agent response>"}

How the mapping works:

* **scenario_id -> question_id** comes from the imported dataset's
  ``_manifest.json`` (written by ``scripts/import_longmemeval.py``). A
  scenario missing from the manifest is a hard error: mixing an internal
  scenario's answer into the external JSONL would silently corrupt grading.
* **The probe turn** is the single ``role == "user"`` entry of
  ``turn_results``. Imported scenarios carry exactly one; anything else is
  skipped and reported in the sidecar instead of being guessed.
* **Infrastructure errors count as misses.** A turn with ``status ==
  "error"`` is emitted with ``"hypothesis": ""`` (the judge will score it
  wrong), mirroring the ``retrieval_recall`` policy used everywhere else in
  the harness — an error can never improve a metric.
* Duplicate rows for the same tuple + scenario (e.g. two results files) are
  resolved by keeping the newest ``timestamp`` and reporting the conflict.

Usage::

    python scripts/export_hypotheses.py \
        --results outputs/runs/20261217_162828 \
        --dataset-dir datasets/external/longmemeval/scenarios/oracle_500
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/export_hypotheses.py`
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_NAME = "_manifest.json"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_token(raw: str) -> str:
    """Filesystem-safe token for tuple-derived file names."""
    return _SAFE.sub("_", str(raw)).strip("_")


def load_manifest(dataset_dir: Path | str) -> dict[str, dict[str, Any]]:
    """Map ``scenario_id`` to its manifest entry (question_id, type, abstention)."""
    path = Path(dataset_dir) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path} — pass the --dataset-dir of an "
            "imported LongMemEval scenario root (scripts/import_longmemeval.py)."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries: dict[str, dict[str, Any]] = {}
    for entry in payload.get("instances", []):
        scenario_id = entry.get("scenario_id") if isinstance(entry, dict) else None
        if scenario_id:
            entries[str(scenario_id)] = entry
    if not entries:
        raise ValueError(f"Manifest {path} declares no instances")
    return entries


def iter_results_files(root: Path | str) -> list[Path]:
    """Locate every ``results.json`` under a run directory or root."""
    root = Path(root)
    if root.is_file():
        return [root]
    if (root / "results.json").is_file():
        return [root / "results.json"]
    return sorted(root.rglob("results.json"))


def load_summaries(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Flatten every results.json (list or single object) into summaries."""
    summaries: list[dict[str, Any]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = [payload]
        for item in payload:
            if isinstance(item, dict):
                summaries.append(item)
    return summaries


def probe_turn(summary: dict[str, Any]) -> dict[str, Any] | None:
    """Return the single user turn of a run, or ``None`` when ambiguous."""
    turns = [
        turn
        for turn in summary.get("turn_results", [])
        if isinstance(turn, dict) and turn.get("role", "user") == "user"
    ]
    if len(turns) != 1:
        return None
    return turns[0]


def build_hypotheses(
    summaries: list[dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Group summaries into tuples and resolve one hypothesis per question.

    Returns:
        ``{(agent_level, model_id, prompt_id): bucket}`` where each bucket has
        ``rows`` (question_id -> {hypothesis, timestamp, error}), ``errors``,
        ``skipped`` and ``duplicates`` counters. Raises ``ValueError`` on
        scenarios absent from the manifest.
    """
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for summary in summaries:
        scenario_id = str(summary.get("scenario_id") or "")
        if scenario_id not in manifest:
            raise ValueError(
                f"Scenario {scenario_id!r} in results.json is not part of the "
                "imported LongMemEval manifest — refusing to export a "
                "hypothesis file that mixes datasets."
            )
        key = (
            str(summary.get("agent_level") or ""),
            str(summary.get("model_id") or ""),
            str(summary.get("prompt_id") or ""),
        )
        bucket = grouped.setdefault(
            key, {"rows": {}, "errors": 0, "skipped": 0, "duplicates": 0}
        )
        question_id = str(manifest[scenario_id].get("question_id") or "")
        if not question_id:
            raise ValueError(f"Manifest entry for {scenario_id!r} has no question_id")

        turn = probe_turn(summary)
        if turn is None:
            bucket["skipped"] += 1
            continue
        timestamp = str(summary.get("timestamp") or "")
        previous = bucket["rows"].get(question_id)
        if previous is not None:
            bucket["duplicates"] += 1
            if previous["timestamp"] >= timestamp:
                continue
        status = str(turn.get("status") or "ok")
        hypothesis = ""
        if status != "error":
            hypothesis = str(turn.get("agent_response") or "")
        bucket["rows"][question_id] = {
            "hypothesis": hypothesis,
            "timestamp": timestamp,
            "error": status == "error",
        }
    return grouped


def write_tuple_file(
    out_dir: Path,
    tuple_key: tuple[str, str, str],
    bucket: dict[str, Any],
    *,
    source_files: list[Path],
    dataset_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Write one tuple's JSONL + sidecar meta; return ``(path, meta)``."""
    agent_level, model_id, prompt_id = tuple_key
    stem = (
        f"hypotheses_{safe_token(agent_level)}__"
        f"{safe_token(model_id)}__{safe_token(prompt_id)}"
    )
    target = out_dir / f"{stem}.jsonl"
    rows = bucket["rows"]
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for question_id in sorted(rows):
            handle.write(
                json.dumps(
                    {
                        "question_id": question_id,
                        "hypothesis": rows[question_id]["hypothesis"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    meta: dict[str, Any] = {
        "tuple": {
            "agent_level": agent_level,
            "model_id": model_id,
            "prompt_id": prompt_id,
        },
        "hypotheses": len(rows),
        "error_turns_emitted_empty": sum(1 for row in rows.values() if row["error"]),
        "skipped_ambiguous_turns": bucket["skipped"],
        "duplicates_resolved": bucket["duplicates"],
        "dataset_dir": str(dataset_dir),
        "source_results": [str(path) for path in source_files],
        "file": target.name,
    }
    (out_dir / f"{stem}.meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target, meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export LongMemEval hypotheses (JSONL) from harness results.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Run directory (or root) scanned for results.json",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Imported LongMemEval scenario root (holds _manifest.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: directory of the results.json file)",
    )
    parser.add_argument(
        "--level",
        type=str,
        default=None,
        help="Only export this agent_level (e.g. level_2_episodic_rag)",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="Only export this model_id"
    )
    parser.add_argument(
        "--prompt", type=str, default=None, help="Only export this prompt_id"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.dataset_dir)
        files = iter_results_files(args.results)
        if not files:
            print(f"Error: no results.json found under {args.results}")
            return 2
        summaries = load_summaries(files)
        grouped = build_hypotheses(summaries, manifest)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"Error: {exc}")
        return 2

    if args.level:
        grouped = {key: val for key, val in grouped.items() if key[0] == args.level}
    if args.model:
        grouped = {key: val for key, val in grouped.items() if key[1] == args.model}
    if args.prompt:
        grouped = {key: val for key, val in grouped.items() if key[2] == args.prompt}
    if not grouped:
        print("Error: no tuple matched the filters / results.")
        return 2

    out_dir: Path = args.out or files[0].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[Path, dict[str, Any]]] = []
    for key in sorted(grouped):
        target, meta = write_tuple_file(
            out_dir, key, grouped[key], source_files=files, dataset_dir=args.dataset_dir
        )
        written.append((target, meta))
    for target, meta in written:
        print(
            f"{target}  ({meta['hypotheses']} hypotheses, "
            f"{meta['error_turns_emitted_empty']} error turn(s) emitted empty)"
        )
    print(
        f"Exported {len(written)} hypothesis file(s) for "
        f"{sum(meta['hypotheses'] for _, meta in written)} question(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


