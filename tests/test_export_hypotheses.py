"""Tests for scripts/export_hypotheses.py (LongMemEval JSONL export)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "export_hypotheses", REPO_ROOT / "scripts" / "export_hypotheses.py"
)
assert _SPEC is not None and _SPEC.loader is not None
exporter = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(exporter)

MANIFEST_ENTRIES = [
    {
        "scenario_id": "lme_oracle_q1",
        "question_id": "q1",
        "question_type": "knowledge-update",
        "abstention": False,
    },
    {
        "scenario_id": "lme_oracle_q2_abs",
        "question_id": "q2_abs",
        "question_type": "temporal-reasoning",
        "abstention": True,
    },
]
BASE_STEM = (
    "hypotheses_level_2_episodic_rag__deepseek-v4.1-flash__baseline_react"
)


def make_manifest(tmp_path: Path, entries: list[dict] | None = None) -> Path:
    dataset = tmp_path / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "_manifest.json").write_text(
        json.dumps(
            {"benchmark": "longmemeval", "instances": entries or MANIFEST_ENTRIES}
        ),
        encoding="utf-8",
    )
    return dataset


def make_summary(
    scenario_id: str,
    *,
    level: str = "level_2_episodic_rag",
    model: str = "deepseek-v4.1-flash",
    prompt: str = "baseline_react",
    status: str = "ok",
    response: str = "an answer",
    timestamp: str = "2026-12-19T10:00:00+00:00",
    turns: list[dict] | None = None,
) -> dict:
    if turns is None:
        turns = [
            {
                "turn_number": 1,
                "role": "user",
                "user_input": "question",
                "agent_response": response,
                "status": status,
            }
        ]
    return {
        "run_id": "r",
        "scenario_id": scenario_id,
        "model_id": model,
        "prompt_id": prompt,
        "agent_level": level,
        "timestamp": timestamp,
        "turn_results": turns,
    }


def write_results(run_dir: Path, summaries: list[dict]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "results.json"
    path.write_text(json.dumps(summaries), encoding="utf-8")
    return path


def hypothesis_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def meta_for(target: Path) -> dict:
    return json.loads(
        (target.parent / f"{target.stem}.meta.json").read_text(encoding="utf-8")
    )


class TestExport:
    def test_writes_official_jsonl_and_sidecar(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(
            tmp_path / "run1",
            [
                make_summary("lme_oracle_q1", response="132 points"),
                make_summary("lme_oracle_q2_abs", response="I don't know."),
            ],
        )
        code = exporter.main(
            ["--results", str(tmp_path / "run1"), "--dataset-dir", str(dataset)]
        )
        assert code == 0
        target = tmp_path / "run1" / f"{BASE_STEM}.jsonl"
        assert hypothesis_rows(target) == [
            {"question_id": "q1", "hypothesis": "132 points"},
            {"question_id": "q2_abs", "hypothesis": "I don't know."},
        ]
        meta = meta_for(target)
        assert meta["hypotheses"] == 2
        assert meta["error_turns_emitted_empty"] == 0
        assert meta["tuple"]["agent_level"] == "level_2_episodic_rag"

    def test_error_turn_is_emitted_empty_and_counted(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(
            tmp_path / "run1",
            [make_summary("lme_oracle_q1", status="error", response="partial")],
        )
        assert (
            exporter.main(
                ["--results", str(tmp_path / "run1"), "--dataset-dir", str(dataset)]
            )
            == 0
        )
        target = tmp_path / "run1" / f"{BASE_STEM}.jsonl"
        assert hypothesis_rows(target) == [{"question_id": "q1", "hypothesis": ""}]
        assert meta_for(target)["error_turns_emitted_empty"] == 1

    def test_unknown_scenario_is_a_hard_error(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(tmp_path / "run1", [make_summary("belief_revision_01")])
        code = exporter.main(
            ["--results", str(tmp_path / "run1"), "--dataset-dir", str(dataset)]
        )
        assert code == 2
        assert not list((tmp_path / "run1").glob("hypotheses_*.jsonl"))

    def test_newest_timestamp_wins_on_duplicates(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(
            tmp_path / "run1",
            [
                make_summary(
                    "lme_oracle_q1",
                    response="old",
                    timestamp="2026-12-19T09:00:00+00:00",
                ),
                make_summary(
                    "lme_oracle_q1",
                    response="new",
                    timestamp="2026-12-19T11:00:00+00:00",
                ),
            ],
        )
        assert (
            exporter.main(
                ["--results", str(tmp_path / "run1"), "--dataset-dir", str(dataset)]
            )
            == 0
        )
        target = tmp_path / "run1" / f"{BASE_STEM}.jsonl"
        assert hypothesis_rows(target) == [{"question_id": "q1", "hypothesis": "new"}]
        assert meta_for(target)["duplicates_resolved"] == 1

    def test_tuple_gets_its_own_file_and_level_filter_applies(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(
            tmp_path / "run1",
            [
                make_summary(
                    "lme_oracle_q1", response="l0 answer", level="level_0_reactive"
                ),
                make_summary(
                    "lme_oracle_q1",
                    response="l2 answer",
                    level="level_2_episodic_rag",
                ),
            ],
        )
        assert (
            exporter.main(
                [
                    "--results",
                    str(tmp_path / "run1"),
                    "--dataset-dir",
                    str(dataset),
                    "--level",
                    "level_0_reactive",
                ]
            )
            == 0
        )
        files = sorted(p.name for p in (tmp_path / "run1").glob("hypotheses_*.jsonl"))
        assert files == [
            "hypotheses_level_0_reactive__deepseek-v4.1-flash__baseline_react.jsonl"
        ]
        rows = hypothesis_rows(tmp_path / "run1" / files[0])
        assert rows == [{"question_id": "q1", "hypothesis": "l0 answer"}]

    def test_ambiguous_turn_count_is_skipped(self, tmp_path):
        dataset = make_manifest(tmp_path)
        write_results(
            tmp_path / "run1",
            [
                make_summary(
                    "lme_oracle_q1",
                    turns=[
                        {
                            "turn_number": 1,
                            "role": "user",
                            "agent_response": "a",
                            "status": "ok",
                        },
                        {
                            "turn_number": 2,
                            "role": "user",
                            "agent_response": "b",
                            "status": "ok",
                        },
                    ],
                )
            ],
        )
        assert (
            exporter.main(
                ["--results", str(tmp_path / "run1"), "--dataset-dir", str(dataset)]
            )
            == 0
        )
        target = tmp_path / "run1" / f"{BASE_STEM}.jsonl"
        meta = meta_for(target)
        assert meta["hypotheses"] == 0
        assert meta["skipped_ambiguous_turns"] == 1

    def test_missing_manifest_is_an_error(self, tmp_path):
        write_results(tmp_path / "run1", [make_summary("lme_oracle_q1")])
        code = exporter.main(
            [
                "--results",
                str(tmp_path / "run1"),
                "--dataset-dir",
                str(tmp_path / "nope"),
            ]
        )
        assert code == 2

