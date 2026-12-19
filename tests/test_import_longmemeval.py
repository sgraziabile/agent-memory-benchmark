"""Tests for scripts/import_longmemeval.py — the external-anchor importer.

Offline: synthetic LongMemEval-shaped instances only, no network, no API.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.documents import load_document  # noqa: E402
from core.runner import BenchmarkRunner  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "import_longmemeval", REPO_ROOT / "scripts" / "import_longmemeval.py"
)
assert _SPEC is not None and _SPEC.loader is not None
importer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(importer)


def make_instance(
    question_id: str,
    question_type: str = "knowledge-update",
    *,
    session_ids: tuple[str, ...] = ("answer_aa_1", "answer_aa_2"),
    answer_ids: list[str] | None = None,
) -> dict:
    sessions = []
    dates = []
    for index, _sid in enumerate(session_ids):
        sessions.append(
            [
                {
                    "role": "user",
                    "content": f"remember fact {index}",
                    "has_answer": index == 0,
                },
                {"role": "assistant", "content": f"noted fact {index}", "has_answer": False},
            ]
        )
        dates.append(f"2023/05/0{index + 1} (Mon) 10:0{index}")
    return {
        "question_id": question_id,
        "question_type": question_type,
        "question": f"What did I tell you about fact? ({question_id})",
        "answer": "remember fact 0",
        "question_date": "2023/06/01 (Thu) 12:00",
        "haystack_dates": dates,
        "haystack_session_ids": list(session_ids),
        "haystack_sessions": sessions,
        "answer_session_ids": list(
            answer_ids if answer_ids is not None else session_ids[-1:]
        ),
    }


def write_input(tmp_path: Path, instances: list[dict]) -> Path:
    path = tmp_path / "longmemeval_oracle.json"
    path.write_text(json.dumps(instances), encoding="utf-8")
    return path


def import_instances(tmp_path: Path, instances: list[dict], *extra: str):
    source = write_input(tmp_path, instances)
    out = tmp_path / "scenarios"
    code = importer.main(["--input", str(source), "--out", str(out), *extra])
    return code, out


@pytest.fixture()
def imported(tmp_path):
    instances = [
        make_instance("q1", "knowledge-update", answer_ids=["answer_aa_2"]),
        make_instance("q2", "temporal-reasoning", session_ids=("answer_bb_1",)),
        make_instance("q3_abs", "temporal-reasoning", session_ids=("answer_cc_1",)),
    ]
    code, out = import_instances(tmp_path, instances)
    assert code == 0
    return out


class TestScenarios:
    def test_one_yaml_per_instance_with_variant_inferred_from_filename(self, imported):
        assert sorted(p.name for p in imported.glob("*.yaml")) == [
            "lme_oracle_q1.yaml",
            "lme_oracle_q2.yaml",
            "lme_oracle_q3_abs.yaml",
        ]
        manifest = json.loads(
            (imported / "_manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["variant"] == "oracle"
        assert manifest["scenario_count"] == 3

    def test_runner_loads_every_scenario(self, imported):
        scenarios = {
            s.id: s for s in BenchmarkRunner(dataset_dir=imported).load_scenarios()
        }
        assert set(scenarios) == {"lme_oracle_q1", "lme_oracle_q2", "lme_oracle_q3_abs"}
        q1 = scenarios["lme_oracle_q1"]
        assert len(q1.turns) == 1
        assert q1.turns[0].role == "user"
        assert q1.turns[0].content == "What did I tell you about fact? (q1)"
        assert len(q1.documents) == 2
        assert q1.metadata["question_id"] == "q1"
        assert q1.metadata["question_type"] == "knowledge-update"
        assert q1.metadata["gold_answer"] == "remember fact 0"
        assert q1.metadata["abstention"] is False

    def test_abstention_has_no_pins_despite_answer_session_ids(self, imported):
        raw = yaml.safe_load(
            (imported / "lme_oracle_q3_abs.yaml").read_text(encoding="utf-8")
        )
        assert raw["metadata"]["abstention"] is True
        assert raw["metadata"]["answer_session_ids"] == ["answer_cc_1"]
        assert raw["turns"][0]["assertions"] == []


class TestPinsAndTranscripts:
    def test_pins_come_from_answer_session_ids(self, imported):
        raw = yaml.safe_load((imported / "lme_oracle_q1.yaml").read_text(encoding="utf-8"))
        assert raw["turns"][0]["assertions"] == [
            {"type": "must_retrieve_chunk", "value": "doc_sess_answer_aa_2__"}
        ]
        assert raw["metadata"]["pinned_session_ids"] == ["answer_aa_2"]

    def test_pin_passes_on_its_session_chunk_and_fails_on_siblings(self, imported):
        scenario = next(
            s
            for s in BenchmarkRunner(dataset_dir=imported).load_scenarios()
            if s.id == "lme_oracle_q1"
        )
        rules = scenario.turns[0].assertions
        hit = BenchmarkRunner.evaluate_assertions(
            "", rules, retrieved_memories=[{"chunk_id": "doc_sess_answer_aa_2__"}]
        )
        assert all(detail["passed"] for detail in hit)
        miss = BenchmarkRunner.evaluate_assertions(
            "", rules, retrieved_memories=[{"chunk_id": "doc_sess_answer_aa_1__"}]
        )
        assert not any(detail["passed"] for detail in miss)

    def test_pin_is_collision_safe_for_prefix_sharing_session_ids(self, tmp_path):
        instances = [
            make_instance(
                "q9",
                session_ids=("answer_zz_1", "answer_zz_10"),
                answer_ids=["answer_zz_1"],
            )
        ]
        code, out = import_instances(tmp_path, instances)
        assert code == 0
        raw = yaml.safe_load((out / "lme_oracle_q9.yaml").read_text(encoding="utf-8"))
        assert [rule["value"] for rule in raw["turns"][0]["assertions"]] == [
            "doc_sess_answer_zz_1__"
        ]
        scenario = BenchmarkRunner(dataset_dir=out).load_scenarios()[0]
        rules = scenario.turns[0].assertions

        def passed(chunk_id: str) -> bool:
            details = BenchmarkRunner.evaluate_assertions(
                "", rules, retrieved_memories=[{"chunk_id": chunk_id}]
            )
            return all(detail["passed"] for detail in details)

        assert not passed("doc_sess_answer_zz_10__")
        assert passed("doc_sess_answer_zz_1__")
        assert passed("doc_sess_answer_zz_1___c0")

    def test_transcripts_resolve_relative_to_the_scenario_and_keep_dates(self, imported):
        scenario = next(
            s
            for s in BenchmarkRunner(dataset_dir=imported).load_scenarios()
            if s.id == "lme_oracle_q1"
        )
        spec = scenario.documents[1]
        assert spec.doc_id == "sess_answer_aa_2__"
        loaded = load_document(spec, scenario_id=scenario.id, scenario_dir=imported)
        assert "Date: 2023/05/02" in loaded.text
        assert "user: remember fact 1" in loaded.text
        assert "assistant: noted fact 1" in loaded.text


class TestCliBehaviour:
    def test_reimport_is_byte_identical_and_drops_stale_artifacts(self, tmp_path):
        instances = [
            make_instance("q1", "knowledge-update", answer_ids=["answer_aa_2"]),
            make_instance("q2", "temporal-reasoning", session_ids=("answer_bb_1",)),
        ]
        code, out = import_instances(tmp_path, instances)
        assert code == 0
        (out / "lme_oracle_stale.yaml").write_text("stale: true\n", encoding="utf-8")
        first = {
            p.relative_to(out): p.read_bytes()
            for p in out.rglob("*")
            if p.is_file() and p.name != "lme_oracle_stale.yaml"
        }
        code = importer.main(
            ["--input", str(tmp_path / "longmemeval_oracle.json"), "--out", str(out)]
        )
        assert code == 0
        assert not (out / "lme_oracle_stale.yaml").exists()
        second = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
        assert second == first

    def test_limit_is_stratified_by_question_type_and_seeded(self, tmp_path):
        instances = [
            make_instance(f"t{i}", "temporal-reasoning", session_ids=("answer_t_1",))
            for i in range(3)
        ] + [
            make_instance(f"k{i}", "knowledge-update", session_ids=("answer_k_1",))
            for i in range(2)
        ] + [
            make_instance("m0", "multi-session", session_ids=("answer_m_1",))
        ]
        source = write_input(tmp_path, instances)
        out_a = tmp_path / "a"
        out_b = tmp_path / "b"
        args = ["--limit", "4", "--seed", "7"]
        assert importer.main(["--input", str(source), "--out", str(out_a), *args]) == 0
        assert importer.main(["--input", str(source), "--out", str(out_b), *args]) == 0
        manifest_a = json.loads((out_a / "_manifest.json").read_text(encoding="utf-8"))
        manifest_b = json.loads((out_b / "_manifest.json").read_text(encoding="utf-8"))
        assert manifest_a["scenario_count"] == 4
        types = {entry["question_type"] for entry in manifest_a["instances"]}
        assert types == {"temporal-reasoning", "knowledge-update", "multi-session"}
        assert [e["scenario_id"] for e in manifest_a["instances"]] == [
            e["scenario_id"] for e in manifest_b["instances"]
        ]

    def test_no_pins_flag_emits_no_retrieval_rules(self, tmp_path):
        instances = [make_instance("q1", answer_ids=["answer_aa_2"])]
        code, out = import_instances(tmp_path, instances, "--no-pins")
        assert code == 0
        raw = yaml.safe_load((out / "lme_oracle_q1.yaml").read_text(encoding="utf-8"))
        assert raw["turns"][0]["assertions"] == []

    def test_invalid_instance_fails_without_writing(self, tmp_path):
        bad = make_instance("q1")
        del bad["answer"]
        code, out = import_instances(tmp_path, [bad])
        assert code == 2
        assert not out.exists()

    def test_cli_flag_defaults_to_none_and_accepts_a_directory(self):
        from run import build_parser

        assert build_parser().parse_args([]).dataset_dir is None
        assert (
            build_parser().parse_args(["--dataset-dir", "datasets/external/x"]).dataset_dir
            == "datasets/external/x"
        )

