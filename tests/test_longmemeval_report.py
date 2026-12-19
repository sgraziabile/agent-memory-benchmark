"""Tests for scripts/longmemeval_report.py (judge labels x harness telemetry)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "longmemeval_report", REPO_ROOT / "scripts" / "longmemeval_report.py"
)
assert _SPEC is not None and _SPEC.loader is not None
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

MANIFEST = {
    "lme_oracle_q1": {
        "scenario_id": "lme_oracle_q1",
        "question_id": "q1",
        "question_type": "knowledge-update",
        "abstention": False,
    },
    "lme_oracle_q2": {
        "scenario_id": "lme_oracle_q2",
        "question_id": "q2",
        "question_type": "knowledge-update",
        "abstention": False,
    },
    "lme_oracle_q3_abs": {
        "scenario_id": "lme_oracle_q3_abs",
        "question_id": "q3_abs",
        "question_type": "temporal-reasoning",
        "abstention": True,
    },
}


def make_summary(
    scenario_id: str,
    *,
    level: str = "level_2_episodic_rag",
    model: str = "deepseek-v4.1-flash",
    prompt: str = "baseline_react",
    retrieval_recall: float | None = None,
    context_tokens: int = 0,
    total_tokens: int = 0,
    cost: float = 0.0,
    latency: float = 0.0,
    timestamp: str = "2026-12-19T10:00:00+00:00",
) -> dict:
    return {
        "scenario_id": scenario_id,
        "agent_level": level,
        "model_id": model,
        "prompt_id": prompt,
        "timestamp": timestamp,
        "retrieval_recall": retrieval_recall,
        "retrieved_context_tokens": context_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": cost,
        "avg_latency_per_turn_ms": latency,
        "error_turns": 0,
        "turn_results": [],
    }


def l2_summaries() -> list[dict]:
    return [
        make_summary(
            "lme_oracle_q1",
            retrieval_recall=0.5,
            context_tokens=1500,
            total_tokens=300,
            cost=0.01,
            latency=2000.0,
        ),
        make_summary(
            "lme_oracle_q2",
            retrieval_recall=1.0,
            context_tokens=1700,
            total_tokens=400,
            cost=0.02,
            latency=3000.0,
        ),
        make_summary("lme_oracle_q3_abs", retrieval_recall=None, context_tokens=100),
    ]


LABELS = {"q1": True, "q2": False, "q3_abs": True}


def rows_by_bucket(rows: list[dict]) -> dict[str, dict]:
    return {row["bucket"]: row for row in rows}


class TestAggregation:
    def test_buckets_split_by_ability_and_abstention(self):
        rows, unknown = report.build_report_rows(l2_summaries(), MANIFEST, LABELS)
        assert unknown == 0
        buckets = rows_by_bucket(rows)
        assert set(buckets) == {"knowledge-update", "abstention", "ALL"}
        kd = buckets["knowledge-update"]
        assert kd["n"] == 2
        assert kd["judged"] == 2
        assert kd["accuracy"] == 0.5
        assert kd["retrieval_recall"] == 0.75
        assert kd["retrieval_recall_n"] == 2
        assert kd["avg_context_tokens"] == 1600.0
        assert kd["total_tokens"] == 700
        assert kd["total_cost_usd"] == 0.03
        abstention = buckets["abstention"]
        assert abstention["n"] == 1
        assert abstention["judged"] == 1
        assert abstention["accuracy"] == 1.0
        assert abstention["retrieval_recall"] is None
        assert abstention["retrieval_recall_n"] == 0
        total = buckets["ALL"]
        assert total["n"] == 3
        assert total["judged"] == 3
        assert abs(total["accuracy"] - 2 / 3) < 1e-9

    def test_unjudged_items_lower_coverage_not_accuracy(self):
        rows, _ = report.build_report_rows(
            l2_summaries(), MANIFEST, {"q1": True, "q2": True}
        )
        abstention = rows_by_bucket(rows)["abstention"]
        assert abstention["n"] == 1
        assert abstention["judged"] == 0
        assert abstention["accuracy"] is None
        kd = rows_by_bucket(rows)["knowledge-update"]
        assert kd["accuracy"] == 1.0

    def test_unknown_scenarios_are_counted_not_crashed(self):
        summaries = l2_summaries() + [make_summary("not_in_manifest")]
        rows, unknown = report.build_report_rows(summaries, MANIFEST, LABELS)
        assert unknown == 1
        assert rows_by_bucket(rows)["ALL"]["n"] == 3

    def test_newest_timestamp_wins_per_question(self, tmp_path):
        summaries = [
            make_summary("lme_oracle_q1", context_tokens=100, timestamp="2026-12-19T09:00:00+00:00"),
            make_summary("lme_oracle_q1", context_tokens=900, timestamp="2026-12-19T11:00:00+00:00"),
        ]
        rows, _ = report.build_report_rows(summaries, MANIFEST, {"q1": True})
        kd = rows_by_bucket(rows)["knowledge-update"]
        assert kd["n"] == 1
        assert kd["avg_context_tokens"] == 900.0

    def test_two_levels_produce_two_groups(self):
        summaries = l2_summaries() + [
            make_summary("lme_oracle_q1", level="level_0_reactive", retrieval_recall=0.0)
        ]
        rows, _ = report.build_report_rows(summaries, MANIFEST, LABELS)
        levels = {row["agent_level"] for row in rows}
        assert levels == {"level_0_reactive", "level_2_episodic_rag"}


class TestRenderingAndCli:
    def test_markdown_table_shows_accuracy_recall_and_bucket(self):
        rows, _ = report.build_report_rows(l2_summaries(), MANIFEST, LABELS)
        table = report.render_markdown(rows)
        assert "| level_2_episodic_rag | deepseek-v4.1-flash | baseline_react | knowledge-update |" in table
        assert "50.0%" in table
        assert "75.0% (2)" in table
        assert "| abstention | 1 | 1 | 100.0% | — |" in table

    def test_csv_roundtrip(self, tmp_path):
        rows, _ = report.build_report_rows(l2_summaries(), MANIFEST, LABELS)
        target = tmp_path / "report.csv"
        report.write_csv(rows, target)
        with target.open(encoding="utf-8", newline="") as handle:
            parsed = list(csv.DictReader(handle))
        assert len(parsed) == len(rows)
        assert set(parsed[0]) == set(report.COLUMNS)
        assert parsed[0]["bucket"] == "ALL" or parsed[0]["bucket"] == "abstention"

    def test_eval_log_loader_reads_labels_and_judge(self, tmp_path):
        log = tmp_path / "hyp.eval-results-j"
        log.write_text(
            "\n".join(
                json.dumps(
                    {
                        "question_id": qid,
                        "hypothesis": "h",
                        "autoeval_label": {"model": "nanogpt:judge", "label": label},
                    }
                )
                for qid, label in (("q1", True), ("q2", False))
            ),
            encoding="utf-8",
        )
        labels, judges = report.load_eval_labels([log])
        assert labels == {"q1": True, "q2": False}
        assert judges == {"nanogpt:judge"}

    def test_main_end_to_end_writes_csv(self, tmp_path, capsys):
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        (dataset / "_manifest.json").write_text(
            json.dumps({"instances": list(MANIFEST.values())}), encoding="utf-8"
        )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps(l2_summaries()), encoding="utf-8"
        )
        log = run_dir / "hyp.jsonl.eval-results-j"
        log.write_text(
            "\n".join(
                json.dumps(
                    {
                        "question_id": qid,
                        "hypothesis": "h",
                        "autoeval_label": {"model": "nanogpt:judge", "label": label},
                    }
                )
                for qid, label in LABELS.items()
            ),
            encoding="utf-8",
        )
        csv_path = tmp_path / "out.csv"
        code = report.main(
            [
                "--results",
                str(run_dir),
                "--eval-log",
                str(log),
                "--dataset-dir",
                str(dataset),
                "--csv",
                str(csv_path),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "Judge model(s): nanogpt:judge" in out
        assert "knowledge-update" in out
        assert csv_path.is_file()

    def test_main_errors_when_no_summary_matches_manifest(self, tmp_path, capsys):
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        (dataset / "_manifest.json").write_text(
            json.dumps({"instances": list(MANIFEST.values())}), encoding="utf-8"
        )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps([make_summary("belief_revision_01")]), encoding="utf-8"
        )
        log = tmp_path / "log"
        log.write_text("", encoding="utf-8")
        code = report.main(
            [
                "--results",
                str(run_dir),
                "--eval-log",
                str(log),
                "--dataset-dir",
                str(dataset),
            ]
        )
        assert code == 2

