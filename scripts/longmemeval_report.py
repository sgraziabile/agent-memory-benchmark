#!/usr/bin/env python3
"""LongMemEval anchor report: judge accuracy × level × ability + harness cost.

Joins three artifacts that already exist on disk:

* ``results.json`` (harness summaries: retrieval_recall, tokens, cost, latency),
* the eval log written by ``scripts/judge_longmemeval.py`` (one JSONL row per
  hypothesis with ``autoeval_label.label``),
* the imported dataset's ``_manifest.json`` (``scenario_id`` -> ``question_id``,
  ``question_type``, ``abstention``).

Rows are emitted per execution tuple ``(agent_level, model_id, prompt_id)`` ×
bucket, where a bucket is the LongMemEval ``question_type`` for normal items
and ``abstention`` for the 30 ``*_abs`` items (the fifth ability of the
benchmark, reported as its own row), plus an ``ALL`` total.

Metric semantics (kept honest, not flattering):

* ``accuracy`` is computed over **judged** items (``judged`` column shows the
  coverage; ``n - judged`` items were not judged yet).
* ``retrieval_recall`` is the harness figure: document-level evidence-session
  recall from the declared ``must_retrieve_chunk`` pins (abstention declares
  no pins, so it never enters that bucket); ``retrieval_recall_n`` counts the
  scenarios that declared at least one pin.
* ``avg_context_tokens`` is the injected-memory budget axis: it is what makes
  a ``top_k`` arm comparable to another arm (top_k is chunk-level, not
  session-level).

Usage::

    python scripts/longmemeval_report.py \
        --results outputs/runs/20261217_162828 \
        --eval-log outputs/runs/20261217_162828/hypotheses_*.jsonl.eval-results-* \
        --dataset-dir datasets/external/longmemeval/scenarios/oracle_500
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/longmemeval_report.py`
    sys.path.insert(0, str(REPO_ROOT))

MANIFEST_NAME = "_manifest.json"
ABSTENTION_BUCKET = "abstention"
ALL_BUCKET = "ALL"


def load_manifest(dataset_dir: Path | str) -> dict[str, dict[str, Any]]:
    """``scenario_id`` -> manifest entry from ``_manifest.json``."""
    path = Path(dataset_dir) / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path} — pass the --dataset-dir of an "
            "imported LongMemEval scenario root."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(entry["scenario_id"]): entry
        for entry in payload.get("instances", [])
        if isinstance(entry, dict) and entry.get("scenario_id")
    }


def load_eval_labels(paths: Iterable[Path | str]) -> tuple[dict[str, bool], set[str]]:
    """Merge judge logs into ``{question_id: label}`` + the judge model set."""
    labels: dict[str, bool] = {}
    judges: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            question_id = entry.get("question_id")
            autoeval = entry.get("autoeval_label")
            if question_id is None or not isinstance(autoeval, dict):
                continue
            if autoeval.get("model"):
                judges.add(str(autoeval["model"]))
            labels.setdefault(str(question_id), bool(autoeval.get("label")))
    return labels, judges


def load_summaries(root: Path | str) -> list[dict[str, Any]]:
    """Every summary dict from every ``results.json`` under ``root``."""
    root = Path(root)
    if root.is_file():
        files = [root]
    elif (root / "results.json").is_file():
        files = [root / "results.json"]
    else:
        files = sorted(root.rglob("results.json"))
    summaries: list[dict[str, Any]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = [payload]
        summaries.extend(item for item in payload if isinstance(item, dict))
    return summaries


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _bucket_stats(
    items: list[tuple[str, dict[str, Any]]], labels: dict[str, bool]
) -> dict[str, Any]:
    judged = [labels[question_id] for question_id, _ in items if question_id in labels]
    recalls = [
        float(summary["retrieval_recall"])
        for _, summary in items
        if summary.get("retrieval_recall") is not None
    ]
    return {
        "n": len(items),
        "judged": len(judged),
        "accuracy": (sum(1 for value in judged if value) / len(judged))
        if judged
        else None,
        "retrieval_recall": _mean(recalls),
        "retrieval_recall_n": len(recalls),
        "avg_context_tokens": _mean(
            [float(summary.get("retrieved_context_tokens") or 0) for _, summary in items]
        ),
        "avg_latency_ms": _mean(
            [float(summary.get("avg_latency_per_turn_ms") or 0) for _, summary in items]
        ),
        "total_tokens": sum(int(summary.get("total_tokens") or 0) for _, summary in items),
        "total_cost_usd": round(
            sum(float(summary.get("total_cost_usd") or 0.0) for _, summary in items), 6
        ),
        "error_turns": sum(int(summary.get("error_turns") or 0) for _, summary in items),
    }


def build_report_rows(
    summaries: list[dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
    labels: dict[str, bool],
) -> tuple[list[dict[str, Any]], int]:
    """Aggregate per tuple x bucket; returns ``(rows, unknown_scenario_rows)``."""
    grouped: dict[tuple[str, str, str], dict[str, tuple[str, dict[str, Any]]]] = {}
    unknown = 0
    for summary in summaries:
        scenario_id = str(summary.get("scenario_id") or "")
        entry = manifest.get(scenario_id)
        question_id = str((entry or {}).get("question_id") or "")
        if entry is None or not question_id:
            unknown += 1
            continue
        key = (
            str(summary.get("agent_level") or ""),
            str(summary.get("model_id") or ""),
            str(summary.get("prompt_id") or ""),
        )
        bucket = grouped.setdefault(key, {})
        timestamp = str(summary.get("timestamp") or "")
        previous = bucket.get(question_id)
        if previous is not None and str(previous[1].get("timestamp") or "") >= timestamp:
            continue
        bucket[question_id] = (scenario_id, summary)

    rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        bucket_map = grouped[key]
        per_bucket: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for question_id, (scenario_id, summary) in bucket_map.items():
            entry = manifest[scenario_id]
            name = (
                ABSTENTION_BUCKET
                if entry.get("abstention")
                else str(entry.get("question_type") or "unknown")
            )
            per_bucket.setdefault(name, []).append((question_id, summary))
        all_items = [(qid, summary) for qid, (_, summary) in bucket_map.items()]
        for name in sorted(per_bucket) + [ALL_BUCKET]:
            items = all_items if name == ALL_BUCKET else per_bucket[name]
            rows.append(
                {
                    "agent_level": key[0],
                    "model_id": key[1],
                    "prompt_id": key[2],
                    "bucket": name,
                    **_bucket_stats(items, labels),
                }
            )
    return rows, unknown


# ── Rendering / CLI ──────────────────────────────────────────────────────────

COLUMNS = [
    "agent_level",
    "model_id",
    "prompt_id",
    "bucket",
    "n",
    "judged",
    "accuracy",
    "retrieval_recall",
    "retrieval_recall_n",
    "avg_context_tokens",
    "avg_latency_ms",
    "total_tokens",
    "total_cost_usd",
    "error_turns",
]


def _fmt_number(value: float | None, digits: int = 0) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(rows: list[dict[str, Any]]) -> str:
    """Fixed-width markdown table of the report rows."""
    header = (
        "| level | model | prompt | bucket | n | judged | accuracy | "
        "retrieval_recall | ctx_tokens | latency_ms | tokens | cost_usd | errors |"
    )
    divider = (
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header, divider]
    for row in rows:
        accuracy = (
            "—" if row["accuracy"] is None else f"{row['accuracy'] * 100:.1f}%"
        )
        recall = (
            "—"
            if row["retrieval_recall"] is None
            else f"{row['retrieval_recall'] * 100:.1f}% ({row['retrieval_recall_n']})"
        )
        lines.append(
            f"| {row['agent_level']} | {row['model_id']} | {row['prompt_id']} | "
            f"{row['bucket']} | {row['n']} | {row['judged']} | {accuracy} | "
            f"{recall} | {_fmt_number(row['avg_context_tokens'])} | "
            f"{_fmt_number(row['avg_latency_ms'])} | {row['total_tokens']} | "
            f"{row['total_cost_usd']:.4f} | {row['error_turns']} |"
        )
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], path: Path | str) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in COLUMNS})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LongMemEval anchor report: judge accuracy x level x ability + "
            "harness cost."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "outputs" / "runs",
        help="Run directory or root scanned for results.json",
    )
    parser.add_argument(
        "--eval-log",
        type=Path,
        nargs="+",
        required=True,
        help="Judge eval log(s) (hypotheses*.eval-results-*)",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Imported LongMemEval scenario root (holds _manifest.json)",
    )
    parser.add_argument(
        "--csv", type=Path, default=None, help="Optional CSV output path"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.dataset_dir)
        labels, judges = load_eval_labels(args.eval_log)
        summaries = load_summaries(args.results)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}")
        return 2
    if not summaries:
        print(f"Error: no results.json found under {args.results}")
        return 2
    rows, unknown = build_report_rows(summaries, manifest, labels)
    if not rows:
        print(
            "Error: no summary matched the imported manifest — wrong --dataset-dir?"
        )
        return 2
    if unknown:
        print(f"Warning: {unknown} summary row(s) absent from the manifest ignored.")
    if judges:
        print(f"Judge model(s): {', '.join(sorted(judges))}")
    print(f"Judged question ids: {len(labels)}")
    print()
    print(render_markdown(rows))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nCSV written to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


