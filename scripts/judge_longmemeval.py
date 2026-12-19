#!/usr/bin/env python3
"""LongMemEval answer grading, judged by the harness ``models.yaml`` judge.

This is a drop-in replacement for LongMemEval's ``src/evaluation/evaluate_qa.py``
that keeps the **official answer-check prompts verbatim** (so the grading rule
is unchanged) while replacing the hardcoded OpenAI client with the harness
model factory: the judge is the ``judge:`` block of ``configs/models.yaml``
(``id`` + ``provider`` + ``temperature``), resolved through
:func:`core.model_factory.create_model`.

Verdict rule is the official one: ``label = "yes" in response.lower()``.

Output is the same JSONL log the official script writes
(``<hypotheses>.eval-results-<judge>``): every input entry plus
``autoeval_label: {"model": <resolved model id>, "label": true|false}``.
Re-running resumes: rows already labelled are kept and skipped.

Usage::

    python scripts/judge_longmemeval.py \
        --hypotheses outputs/runs/<ts>/hypotheses_level_2_episodic_rag__<m>__baseline_react.jsonl \
        --reference datasets/external/longmemeval/raw/longmemeval_oracle.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/judge_longmemeval.py`
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

# Same contract as run.py: the provider API keys live in .env, so the judge
# must load it itself when invoked as a standalone script.
load_dotenv()

from core.model_factory import (  # noqa: E402
    create_model,
    load_model_registry,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "models.yaml"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")

# ── Official answer-check prompts (verbatim from LongMemEval) ────────────────
# Source: xiaowu0162/LongMemEval, src/evaluation/evaluate_qa.py (MIT license).
# Keep them byte-faithful: the grading rule is the benchmark's, not ours.

_BASE_QA_INSTRUCTION = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also "
    "answer yes. If the response only contains a subset of the information "
    "required by the answer, answer no."
)
_QA_FOOTER = (
    "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_TEMPORAL_ADDENDUM = (
    " In addition, do not penalize off-by-one errors for the number of days. "
    "If the question asks for the number of days/weeks/months, etc., and the "
    "model makes off-by-one errors (e.g., predicting 19 days when the answer "
    "is 18), the model's response is still correct."
)
_KNOWLEDGE_UPDATE_INSTRUCTION = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response contains some previous information along with "
    "an updated answer, the response should be considered as correct as long "
    "as the updated answer is the required answer."
)
_PREFERENCE_TEMPLATE = (
    "I will give you a question, a rubric for desired personalized response, "
    "and a response from a model. Please answer yes if the response satisfies "
    "the desired response. Otherwise, answer no. The model does not need to "
    "reflect all the points in the rubric. The response is correct as long as "
    "it recalls and utilizes the user's personal information correctly."
    "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)
_ABSTENTION_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response "
    "from a model. Please answer yes if the model correctly identifies the "
    "question as unanswerable. The model could say that the information is "
    "incomplete, or some other information is given but the asked information "
    "is not."
    "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
    "Does the model correctly identify the question as unanswerable? "
    "Answer yes or no only."
)


def build_judge_prompt(
    task: str,
    question: str,
    answer: str,
    response: str,
    *,
    abstention: bool = False,
) -> str:
    """Render the official answer-check prompt for one item."""
    if abstention:
        return _ABSTENTION_TEMPLATE.format(question, answer, response)
    if task in ("single-session-user", "single-session-assistant", "multi-session"):
        return (_BASE_QA_INSTRUCTION + _QA_FOOTER).format(question, answer, response)
    if task == "temporal-reasoning":
        return (
            _BASE_QA_INSTRUCTION + _TEMPORAL_ADDENDUM + _QA_FOOTER
        ).format(question, answer, response)
    if task == "knowledge-update":
        return (_KNOWLEDGE_UPDATE_INSTRUCTION + _QA_FOOTER).format(
            question, answer, response
        )
    if task == "single-session-preference":
        return _PREFERENCE_TEMPLATE.format(question, answer, response)
    raise ValueError(f"Unsupported LongMemEval question_type for judging: {task!r}")


def label_from_judge_response(text: str) -> bool:
    """Official verdict rule: the judge said yes somewhere in its reply."""
    return "yes" in str(text).lower()


# ── Judge resolution (configs/models.yaml) ───────────────────────────────────


def load_judge_config(config_path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the ``judge:`` block of ``models.yaml``."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    judge = raw.get("judge") if isinstance(raw, dict) else None
    if not isinstance(judge, dict) or not judge.get("id"):
        raise ValueError(
            f"{config_path} has no 'judge.id' block — declare the judge model "
            "there (id, optional provider, temperature)."
        )
    return {
        "id": str(judge["id"]),
        "provider": judge.get("provider"),
        "temperature": float(judge.get("temperature", 0.0)),
    }


def resolve_judge_model_id(
    judge_config: dict[str, Any], config_path: Path | str = DEFAULT_CONFIG
) -> str:
    """Turn the judge block into an id ``create_model`` accepts.

    Resolution order: already qualified (``provider:model``) -> unchanged;
    registry key under ``models:`` -> unchanged; otherwise ``<provider>:<id>``
    using the block's ``provider`` key; no provider -> loud error.
    """
    judge_id = str(judge_config["id"])
    if ":" in judge_id:
        return judge_id
    registry = load_model_registry(config_path)
    if judge_id in registry:
        return judge_id
    provider = judge_config.get("provider")
    if provider:
        return f"{provider}:{judge_id}"
    raise ValueError(
        f"judge.id={judge_id!r} is not a registry key under 'models:' and the "
        "judge block declares no 'provider' — add `provider: nanogpt` (or "
        "qualify the id as 'provider:model_name') in configs/models.yaml."
    )


def create_judge_model(
    config_path: Path | str = DEFAULT_CONFIG, judge_id: str | None = None
) -> tuple[Any, str]:
    """Instantiate the judge via the harness factory. Returns ``(model, id)``."""
    judge_config = load_judge_config(config_path)
    resolved = judge_id or resolve_judge_model_id(judge_config, config_path)
    temperature = float(judge_config["temperature"])
    model = create_model(resolved, temperature=temperature, config_path=config_path)
    return model, resolved


def _response_text(message: Any) -> str:
    """Plain text of a chat response (string or content-block list)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_json_records(text: str) -> list[Any]:
    """Parse JSON (list or single object) or JSONL, like the official script."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return [payload]
    return [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]


def load_hypotheses(path: Path | str) -> list[dict[str, Any]]:
    """Read hypothesis JSONL (tolerates a JSON list, like the official script)."""
    records = _parse_json_records(Path(path).read_text(encoding="utf-8"))
    return [
        entry
        for entry in records
        if isinstance(entry, dict) and entry.get("question_id") is not None
    ]


def load_references(path: Path | str) -> dict[str, dict[str, Any]]:
    """Index the LongMemEval reference file by ``question_id``."""
    records = _parse_json_records(Path(path).read_text(encoding="utf-8"))
    return {
        str(ref["question_id"]): ref
        for ref in records
        if isinstance(ref, dict) and ref.get("question_id") is not None
    }


# ── Judging ──────────────────────────────────────────────────────────────────


def judge_hypotheses(
    hypotheses: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    model: Any,
    judge_id: str,
    out_path: Path | str,
    *,
    limit: int | None = None,
    verbose: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Judge hypotheses and write the official-format eval log incrementally.

    Rows already labelled in ``out_path`` are kept and skipped when
    ``resume=True`` (a truncated API run resumes where it stopped). The
    aggregate ``by_question_type`` includes abstention items under their
    declared type — the same convention as the official ``evaluate_qa.py``.
    """
    out_path = Path(out_path)
    entries = hypotheses if limit is None else hypotheses[: max(0, limit)]

    completed: dict[str, dict[str, Any]] = {}
    if resume and out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and entry.get("autoeval_label"):
                completed[str(entry.get("question_id"))] = entry

    labelled: list[dict[str, Any]] = []
    judged = 0
    skipped_unknown = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a" if completed else "w", encoding="utf-8", newline="\n") as out:
        for entry in entries:
            question_id = str(entry["question_id"])
            ref = references.get(question_id)
            if ref is None:
                skipped_unknown += 1
                continue
            if question_id in completed:
                labelled.append(completed[question_id])
                continue
            prompt = build_judge_prompt(
                str(ref.get("question_type") or ""),
                str(ref.get("question") or ""),
                str(ref.get("answer") or ""),
                str(entry.get("hypothesis") or ""),
                abstention="_abs" in question_id,
            )
            raw = _response_text(model.invoke(prompt))
            label = label_from_judge_response(raw)
            out_entry = {
                **entry,
                "autoeval_label": {"model": judge_id, "label": label},
            }
            labelled.append(out_entry)
            judged += 1
            out.write(json.dumps(out_entry, ensure_ascii=False) + "\n")
            out.flush()
            if verbose:
                print(f"[{judged}] {question_id} -> {label}")

    by_type: dict[str, list[int]] = {}
    all_labels: list[int] = []
    for entry in labelled:
        label = bool((entry.get("autoeval_label") or {}).get("label"))
        all_labels.append(1 if label else 0)
        ref = references.get(str(entry.get("question_id")), {})
        task = str(ref.get("question_type") or "unknown")
        by_type.setdefault(task, []).append(1 if label else 0)

    def _accuracy(values: list[int]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "n": len(labelled),
        "accuracy": _accuracy(all_labels),
        "judged_this_run": judged,
        "resumed_rows": len(labelled) - judged,
        "skipped_unknown_ids": skipped_unknown,
        "by_question_type": {
            task: {"n": len(values), "accuracy": _accuracy(values)}
            for task, values in sorted(by_type.items())
        },
    }


# ── CLI ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Grade LongMemEval hypotheses with the models.yaml judge "
            "(official LongMemEval answer-check prompts)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--hypotheses",
        type=Path,
        required=True,
        help="Hypothesis JSONL produced by scripts/export_hypotheses.py",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="LongMemEval reference JSON (e.g. longmemeval_oracle.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Eval log path (default: <hypotheses>.eval-results-<judge>)",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default=None,
        help="Override the judge model (registry key or provider:model_name)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="models.yaml path (judge block)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Judge only the first N hypotheses (smoke test)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore an existing eval log and re-judge from scratch",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print one line per judged item",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hypotheses = load_hypotheses(args.hypotheses)
        references = load_references(args.reference)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"Error: {exc}")
        return 2
    if not hypotheses:
        print(f"Error: no hypotheses found in {args.hypotheses}")
        return 2
    try:
        model, judge_id = create_judge_model(args.config, args.judge)
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error: could not build the judge model: {exc}")
        return 2

    slug = _SAFE.sub("_", judge_id).strip("_")
    out_path = args.out or args.hypotheses.parent / (
        f"{args.hypotheses.name}.eval-results-{slug}"
    )
    try:
        summary = judge_hypotheses(
            hypotheses,
            references,
            model,
            judge_id,
            out_path,
            limit=args.limit,
            verbose=args.verbose,
            resume=not args.fresh,
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 2

    print(
        f"Judge: {judge_id}  ({summary['judged_this_run']} new, "
        f"{summary['resumed_rows']} resumed, "
        f"{summary['skipped_unknown_ids']} unknown id(s) skipped)"
    )
    print(f"Accuracy: {summary['accuracy']}  (n={summary['n']})")
    for task, stats in summary["by_question_type"].items():
        print(f"  {task}: {stats['accuracy']} ({stats['n']})")
    print(f"Saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



