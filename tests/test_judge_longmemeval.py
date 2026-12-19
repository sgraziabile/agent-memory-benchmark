"""Tests for scripts/judge_longmemeval.py — offline with a fake judge model."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "judge_longmemeval", REPO_ROOT / "scripts" / "judge_longmemeval.py"
)
assert _SPEC is not None and _SPEC.loader is not None
judge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(judge)

REFERENCES = {
    "q1": {
        "question_id": "q1",
        "question_type": "knowledge-update",
        "question": "What is my current highest score in Ticket to Ride?",
        "answer": "132 points",
    },
    "q2_abs": {
        "question_id": "q2_abs",
        "question_type": "temporal-reasoning",
        "question": "When did I attend the pottery workshop?",
        "answer": "This event never happened.",
    },
}


class FakeJudge:
    """Deterministic. ``invoke`` returns the queued replies in order."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> SimpleNamespace:
        self.prompts.append(prompt)
        reply = self.replies.pop(0) if self.replies else "yes"
        return SimpleNamespace(content=reply)


class TestPrompts:
    def test_knowledge_update_prompt_carries_the_update_rule(self):
        prompt = judge.build_judge_prompt("knowledge-update", "Q", "A", "R")
        assert "updated answer is the required answer" in prompt
        assert "Question: Q" in prompt
        assert "Correct Answer: A" in prompt
        assert "Model Response: R" in prompt

    def test_temporal_prompt_has_off_by_one_tolerance(self):
        prompt = judge.build_judge_prompt("temporal-reasoning", "Q", "A", "R")
        assert "off-by-one" in prompt

    def test_preference_prompt_uses_a_rubric(self):
        prompt = judge.build_judge_prompt(
            "single-session-preference", "Q", "RUBRIC", "R"
        )
        assert "Rubric: RUBRIC" in prompt
        assert "recalls and utilizes the user's personal information" in prompt

    def test_base_tasks_share_the_contains_answer_rule(self):
        for task in (
            "single-session-user",
            "single-session-assistant",
            "multi-session",
        ):
            prompt = judge.build_judge_prompt(task, "Q", "A", "R")
            assert "contains all the intermediate steps" in prompt

    def test_abstention_branch_wins_over_the_task(self):
        prompt = judge.build_judge_prompt(
            "knowledge-update", "Q", "A", "R", abstention=True
        )
        assert "correctly identify the question as unanswerable" in prompt
        assert "updated answer is the required answer" not in prompt

    def test_unknown_task_raises(self):
        with pytest.raises(ValueError):
            judge.build_judge_prompt("made-up", "Q", "A", "R")


class TestVerdict:
    def test_official_yes_substring_rule(self):
        assert judge.label_from_judge_response("Yes") is True
        assert judge.label_from_judge_response("yes, the answer matches") is True
        assert judge.label_from_judge_response("No") is False
        assert judge.label_from_judge_response("No — it is missing") is False


class TestJudgeRun:
    def test_writes_log_with_labels_and_resumes(self, tmp_path):
        fake = FakeJudge(["Yes", "No"])
        out = tmp_path / "hyp.jsonl.eval-results-test-judge"
        hypotheses = [
            {"question_id": "q1", "hypothesis": "132 points"},
            {"question_id": "q2_abs", "hypothesis": "It was 2023."},
        ]
        summary = judge.judge_hypotheses(
            hypotheses, REFERENCES, fake, "test-judge", out
        )
        assert summary["n"] == 2
        assert summary["accuracy"] == 0.5
        assert summary["judged_this_run"] == 2
        lines = [
            json.loads(line)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert lines[0]["autoeval_label"] == {"model": "test-judge", "label": True}
        assert lines[1]["autoeval_label"] == {"model": "test-judge", "label": False}
        assert "unanswerable" in fake.prompts[1]

        again = judge.judge_hypotheses(
            hypotheses, REFERENCES, FakeJudge([]), "test-judge", out
        )
        assert again["judged_this_run"] == 0
        assert again["resumed_rows"] == 2
        assert (
            len([l for l in out.read_text(encoding="utf-8").splitlines() if l.strip()])
            == 2
        )

    def test_unknown_ids_are_skipped_and_limit_truncates(self, tmp_path):
        fake = FakeJudge(["yes", "yes", "yes"])
        out = tmp_path / "out.log"
        hypotheses = [
            {"question_id": "q1", "hypothesis": "a"},
            {"question_id": "missing", "hypothesis": "b"},
            {"question_id": "q2_abs", "hypothesis": "c"},
        ]
        summary = judge.judge_hypotheses(
            hypotheses, REFERENCES, fake, "j", out, limit=2
        )
        assert summary["judged_this_run"] == 1
        assert summary["skipped_unknown_ids"] == 1
        assert summary["n"] == 1

    def test_fresh_ignores_an_existing_log(self, tmp_path):
        out = tmp_path / "out.log"
        hypotheses = [{"question_id": "q1", "hypothesis": "132 points"}]
        judge.judge_hypotheses(hypotheses, REFERENCES, FakeJudge(["yes"]), "j", out)
        summary = judge.judge_hypotheses(
            hypotheses, REFERENCES, FakeJudge(["no"]), "j", out, resume=False
        )
        assert summary["judged_this_run"] == 1
        lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 1
        assert lines[0]["autoeval_label"]["label"] is False

    def test_hypotheses_loader_tolerates_a_json_list(self, tmp_path):
        path = tmp_path / "hyp.json"
        path.write_text(
            json.dumps([{"question_id": "q1", "hypothesis": "x"}]), encoding="utf-8"
        )
        assert judge.load_hypotheses(path) == [
            {"question_id": "q1", "hypothesis": "x"}
        ]


class TestConfigResolution:
    def test_repo_judge_block_resolves_to_a_registry_model(self):
        config = judge.load_judge_config()
        assert config["id"] == "minimax-m3"
        assert config["temperature"] == 0.0
        # minimax-m3 is a registry key under `models:`, so it resolves to
        # itself (the provider key is only needed for upstream-name ids).
        assert judge.resolve_judge_model_id(config) == "minimax-m3"

    def test_registry_key_judge_id_is_kept(self, tmp_path):
        config_path = tmp_path / "models.yaml"
        config_path.write_text(
            "models:\n  judge-model:\n    provider: nanogpt\n    model_name: x/y\n"
            "judge:\n  id: judge-model\n  temperature: 0\n",
            encoding="utf-8",
        )
        config = judge.load_judge_config(config_path)
        assert judge.resolve_judge_model_id(config, config_path) == "judge-model"

    def test_upstream_name_uses_the_provider_key(self, tmp_path):
        config_path = tmp_path / "models.yaml"
        config_path.write_text(
            "models: {}\njudge:\n  id: vendor/model\n  provider: nanogpt\n"
            "  temperature: 0\n",
            encoding="utf-8",
        )
        config = judge.load_judge_config(config_path)
        assert (
            judge.resolve_judge_model_id(config, config_path)
            == "nanogpt:vendor/model"
        )

    def test_unqualified_id_without_provider_fails_loudly(self, tmp_path):
        config_path = tmp_path / "models.yaml"
        config_path.write_text(
            "models: {}\njudge:\n  id: vendor/model\n  temperature: 0\n",
            encoding="utf-8",
        )
        config = judge.load_judge_config(config_path)
        with pytest.raises(ValueError, match="provider"):
            judge.resolve_judge_model_id(config, config_path)

    def test_missing_judge_block_fails(self, tmp_path):
        config_path = tmp_path / "models.yaml"
        config_path.write_text("models: {}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="judge"):
            judge.load_judge_config(config_path)

