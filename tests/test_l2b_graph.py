"""Offline tests for Level 2b: the agentic (bounded tool-loop) RAG graph.

Covers ``TODOs/l2b-sequencing-plan.md`` §3 (build order) and the telemetry
contract's L2b channels. No network, no models: a **scripted chat model**
replays ``AIMessage``s with or without ``tool_calls``, and a **scripted
backend** returns one page of episodes per call.

What is pinned here:

* the loop terminates and the cap is recorded (``tool_call_cap_hit``);
* "no call" is a state (``retrieval_skipped``), not an error — class F0;
* each call's block reaches the model as a ``ToolMessage`` while only the final
  answer is checkpointed (tool messages are ephemeral);
* the union (deduped by ``chunk_id``) feeds the assertion match set, and the
  gross token channel keeps duplicates so re-query cost stays visible;
* ``exclude_session_id`` and ``top_k`` are honoured, and a model-requested ``k``
  is clamped instead of inflating the window;
* the runner scores an L2b turn end-to-end (F0/F1/F4).
"""

from __future__ import annotations

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from agents import AGENT_REGISTRY, resolve_level_ids
from agents.level_2_episodic_rag.backends.base import (
    AppendTelemetry,
    EpisodicMemoryBackend,
    EpisodeRecord,
    RetrievalTelemetry,
    RetrievedEpisode,
)
from agents.level_2b_agentic_rag.graph import (
    DEFAULT_MAX_TOOL_CALLS,
    Level2bAgenticRAGAgent,
    _BUDGET_EXHAUSTED_MESSAGE,
    _EMPTY_RETRIEVAL_MESSAGE,
)
from core.runner import BenchmarkRunner
from core.schemas import AssertionRule, BenchmarkScenario, ConversationTurn


# ── Test doubles ────────────────────────────────────────────────────────────


def episode(
    chunk_id: str,
    content: str | None = None,
    *,
    session: str = "doc",
    turn: int = 0,
    source: str = "document",
    score: float = 1.0,
    rank: int = 1,
) -> RetrievedEpisode:
    """One retrieved episode with the fields the backend contract requires."""
    text = content if content is not None else f"content of {chunk_id}"
    return RetrievedEpisode(
        chunk_id=chunk_id,
        session_id=session,
        turn_number=turn,
        source=source,
        content=text,
        score=score,
        rank=rank,
        char_count=len(text),
        estimated_tokens=max(1, len(text) // 4),
    )


class ScriptedBackend(EpisodicMemoryBackend):
    """Returns one scripted page per ``retrieve`` and records every call."""

    def __init__(self, pages: list[list[RetrievedEpisode]] | None = None):
        self.pages = list(pages or [])
        self.retrieve_calls: list[dict] = []
        self.appended: list[EpisodeRecord] = []

    def append(self, records: list[EpisodeRecord]) -> AppendTelemetry:
        self.appended.extend(records)
        return AppendTelemetry(chunk_ids=[record.chunk_id for record in records])

    def retrieve(
        self,
        query: str,
        top_k: int,
        *,
        exclude_session_id: str | None = None,
    ) -> RetrievalTelemetry:
        self.retrieve_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "exclude_session_id": exclude_session_id,
            }
        )
        page = self.pages.pop(0) if self.pages else []
        return RetrievalTelemetry(episodes=page[:top_k])

    def reset(self) -> None:  # pragma: no cover - interface completeness
        self.pages.clear()
        self.retrieve_calls.clear()
        self.appended.clear()

    def export_snapshot(self, dest_dir, run_metadata):  # pragma: no cover
        return dest_dir


class ScriptedToolModel(BaseChatModel):
    """Replays scripted ``AIMessage``s and records every payload it was shown."""

    script: list[dict] = Field(default_factory=list)
    payloads: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tool_names: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-l2b"

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 - signature match
        self.bound_tool_names.append(
            [getattr(candidate, "name", str(candidate)) for candidate in tools]
        )
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop=None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> ChatResult:
        self.payloads.append(list(messages))
        spec = self.script.pop(0) if self.script else {"content": "done"}
        message = AIMessage(
            content=spec.get("content", ""),
            tool_calls=spec.get("tool_calls", []),
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def call(query: str, *, k: int | None = None, call_id: str = "call_1") -> dict:
    """One ``tool_calls`` entry as a provider would emit it."""
    args: dict = {"query": query}
    if k is not None:
        args["k"] = k
    return {"name": "retrieve_documents", "args": args, "id": call_id}


@pytest.fixture
def install_model(monkeypatch):
    """Patch ``create_model`` with a scripted model and return it."""

    def _install(script: list[dict]) -> ScriptedToolModel:
        model = ScriptedToolModel(script=list(script))
        monkeypatch.setattr(
            "agents.level_2b_agentic_rag.graph.create_model",
            lambda *_args, **_kwargs: model,
        )
        return model

    return _install


def run_turn(
    backend,
    *,
    human: str = "question",
    top_k: int = 5,
    cap: int = DEFAULT_MAX_TOOL_CALLS,
    session: str = "s1",
    thread: str = "t1",
    prompt: str = "You are a test agent.",
    memory_backend: object = ...,
) -> dict:
    """Invoke one turn of a freshly built L2b graph."""
    backend_value = backend if memory_backend is ... else memory_backend
    configurable = {
        "model_id": "fake-model",
        "system_prompt": prompt,
        "thread_id": thread,
        "session_id": session,
        "top_k": top_k,
        "max_tool_calls": cap,
    }
    if backend_value is not None:
        configurable["memory_backend"] = backend_value
    graph = Level2bAgenticRAGAgent().build_graph()
    return graph.invoke(
        {"messages": [HumanMessage(content=human)]},
        config={"configurable": configurable},
    )


def final_text(result: dict) -> str:
    """The last ``AIMessage`` content (what the runner will score)."""
    return str(
        next(
            message.content
            for message in reversed(result["messages"])
            if isinstance(message, AIMessage)
        )
    )


def tool_messages(messages: list[BaseMessage]) -> list[ToolMessage]:
    return [message for message in messages if isinstance(message, ToolMessage)]


def scenario_with_pins(*values: str, query_must_contain=None) -> BenchmarkScenario:
    """One probe turn pinning ``values`` and asserting the reply ``OK``."""
    rules = [AssertionRule(type="must_contain", value="OK")]
    rules += [
        AssertionRule(
            type="must_retrieve_chunk",
            value=value,
            query_must_contain=query_must_contain or [],
        )
        for value in values
    ]
    return BenchmarkScenario(
        id="l2b_graph_probe",
        name="L2b graph probe",
        description="Synthetic scenario for the L2b graph tests.",
        category="unit_test",
        turns=[
            ConversationTurn(
                turn_number=1,
                role="user",
                content="what is the figure",
                session_id="s1",
                assertions=rules,
            )
        ],
    )


# ── The bounded loop ────────────────────────────────────────────────────────


class TestLoop:
    def test_no_tool_call_is_a_state_not_an_error(self, install_model):
        install_model([{"content": "I don't know"}])

        result = run_turn(ScriptedBackend())

        assert result["retrieval_call_count"] == 0
        assert result["retrieval_calls"] == []
        assert result["retrieval_skipped"] is True
        assert result["tool_call_cap_hit"] is False
        assert result["retrieved_memories"] == []
        assert final_text(result) == "I don't know"

    def test_tool_result_reaches_the_model_as_a_tool_message(self, install_model):
        model = install_model(
            [
                {"tool_calls": [call("needle in the registry")]},
                {"content": "OK: QMV-T3R8-4402"},
            ]
        )

        result = run_turn(ScriptedBackend([[episode("doc_registry_c0")]]))

        blocks = [str(m.content) for m in tool_messages(model.payloads[1])]
        assert any("content of doc_registry_c0" in block for block in blocks)
        assert result["retrieval_call_count"] == 1
        assert result["retrieval_skipped"] is False

    def test_only_the_final_answer_is_checkpointed(self, install_model):
        install_model(
            [
                {"tool_calls": [call("q1")]},
                {"content": "OK"},
            ]
        )

        result = run_turn(ScriptedBackend([[episode("doc_a_c0")]]))

        # Ephemeral tool messages: the checkpointer must never replay document
        # chunks into the next turn's context.
        assert tool_messages(result["messages"]) == []
        assert final_text(result) == "OK"

    def test_union_dedups_by_chunk_id_but_calls_do_not_collapse(self, install_model):
        install_model(
            [
                {"tool_calls": [call("first", call_id="c1")]},
                {"tool_calls": [call("second", call_id="c2")]},
                {"content": "OK"},
            ]
        )
        backend = ScriptedBackend(
            [
                [episode("doc_a_c0"), episode("doc_b_c0")],
                [episode("doc_b_c0"), episode("doc_c_c0")],
            ]
        )

        result = run_turn(backend)

        assert [ep["chunk_id"] for ep in result["retrieved_memories"]] == [
            "doc_a_c0",
            "doc_b_c0",
            "doc_c_c0",
        ]
        # The union is deduped; the per-call record is not.
        assert result["retrieval_call_count"] == 2
        assert result["retrieval_calls"][1]["chunk_ids"] == ["doc_b_c0", "doc_c_c0"]

    def test_cap_stops_the_loop_and_is_flagged(self, install_model):
        install_model(
            [
                {"tool_calls": [call("q1", call_id="c1")]},
                {"tool_calls": [call("q2", call_id="c2")]},
                {"tool_calls": [call("q3", call_id="c3")]},
                {"tool_calls": [call("q4", call_id="c4")]},
                {"content": "OK"},
            ]
        )
        backend = ScriptedBackend([[episode("doc_a_c0")]] * 4)

        result = run_turn(backend, cap=3)

        assert result["retrieval_call_count"] == 3
        assert len(backend.retrieve_calls) == 3
        assert result["tool_call_cap_hit"] is True
        assert final_text(result) == "OK"

    def test_budget_exhausted_message_is_shown_to_the_model(self, install_model):
        model = install_model(
            [
                {"tool_calls": [call("q1", call_id="c1")]},
                {"tool_calls": [call("q2", call_id="c2")]},
                {"content": "OK"},
            ]
        )

        run_turn(ScriptedBackend([[episode("doc_a_c0")]] * 2), cap=1)

        shown = [str(m.content) for m in tool_messages(model.payloads[-1])]
        assert any(_BUDGET_EXHAUSTED_MESSAGE in block for block in shown)

    def test_model_requested_k_is_clamped_to_top_k(self, install_model):
        install_model([{"tool_calls": [call("q", k=50)]}, {"content": "OK"}])
        backend = ScriptedBackend(
            [[episode("doc_a_c0"), episode("doc_b_c0"), episode("doc_c_c0")]]
        )

        result = run_turn(backend, top_k=2)

        assert backend.retrieve_calls[0]["top_k"] == 2
        assert result["retrieval_calls"][0]["k"] == 2
        assert len(result["retrieval_calls"][0]["chunk_ids"]) == 2

    def test_exclude_session_is_forwarded_to_the_tool(self, install_model):
        install_model([{"tool_calls": [call("q")]}, {"content": "OK"}])
        backend = ScriptedBackend([[episode("doc_a_c0")]])

        run_turn(backend, session="s2")

        assert backend.retrieve_calls[0]["exclude_session_id"] == "s2"

    def test_empty_retrieval_is_recorded_not_swallowed(self, install_model):
        model = install_model([{"tool_calls": [call("q")]}, {"content": "OK"}])

        result = run_turn(ScriptedBackend([[]]))

        entry = result["retrieval_calls"][0]
        assert entry["chunk_ids"] == []
        assert entry["context_tokens"] == 0
        shown = [str(m.content) for m in tool_messages(model.payloads[-1])]
        assert any(_EMPTY_RETRIEVAL_MESSAGE in block for block in shown)

    def test_blank_query_is_recorded_without_hitting_the_backend(self, install_model):
        install_model([{"tool_calls": [call("   ")]}, {"content": "OK"}])
        backend = ScriptedBackend([[episode("doc_a_c0")]])

        result = run_turn(backend)

        assert backend.retrieve_calls == []
        assert result["retrieval_call_count"] == 1
        assert result["retrieval_calls"][0]["chunk_ids"] == []

    def test_gross_tokens_keep_duplicates(self, install_model):
        install_model(
            [
                {"tool_calls": [call("q1", call_id="c1")]},
                {"tool_calls": [call("q2", call_id="c2")]},
                {"content": "OK"},
            ]
        )
        page = [episode("doc_a_c0", content="x" * 200)]
        backend = ScriptedBackend([page, page])

        result = run_turn(backend)

        gross = sum(entry["context_tokens"] for entry in result["retrieval_calls"])
        assert result["retrieval_context_tokens_gross"] == gross
        # Re-querying costs tokens even when the union dedups them away.
        assert (
            result["retrieval_context_tokens_gross"]
            > result["retrieved_context_tokens"]
        )

    def test_tool_schema_is_bound(self, install_model):
        model = install_model([{"content": "OK"}])

        run_turn(ScriptedBackend())

        assert model.bound_tool_names == [["retrieve_documents"]]

    def test_missing_backend_answers_with_zeroed_telemetry(self, install_model):
        install_model([{"content": "OK"}])

        result = run_turn(None)

        assert result["retrieval_call_count"] == 0
        assert result["retrieval_skipped"] is True
        assert result["retrieved_memories"] == []
        assert final_text(result) == "OK"


# ── End-to-end through the runner ───────────────────────────────────────────


class TestRunnerIntegration:
    @staticmethod
    def _run(scenario, backend, *, max_tool_calls: int = 3):
        return BenchmarkRunner().run_single(
            scenario,
            "baseline_react",
            "You are a test agent.",
            "fake-model",
            Level2bAgenticRAGAgent().build_graph(),
            "level_2b_agentic_rag",
            memory_backend=backend,
            memory_backend_config={"top_k": 5},
            max_tool_calls=max_tool_calls,
        )

    def test_two_hops_satisfy_two_pins_as_one_probe(self, install_model):
        install_model(
            [
                {"tool_calls": [call("west-aisle cooling loop", call_id="c1")]},
                {"tool_calls": [call("NBL-420", call_id="c2")]},
                {"content": "OK: QMV-T3R8-4402"},
            ]
        )
        backend = ScriptedBackend(
            [
                [episode("doc_asset_registry_01_c0")],
                [episode("doc_calibration_register_02_c1")],
            ]
        )

        summary = self._run(
            scenario_with_pins(
                "doc_asset_registry_01_c0", "doc_calibration_register_02_c1"
            ),
            backend,
        )

        assert summary.retrieval_recall == 1.0
        assert summary.retrieval_assertions_passed == 2
        assert summary.total_tool_calls == 2
        assert summary.calls_per_probe == 2.0
        assert summary.failure_class_counts == {"F4": 1}
        assert summary.max_tool_calls == 3
        assert summary.turn_results[0].failure_class == "F4"

    def test_no_call_is_classified_f0(self, install_model):
        install_model([{"content": "no idea"}])

        summary = self._run(scenario_with_pins("doc_a_c0"), ScriptedBackend())

        assert summary.turn_results[0].failure_class == "F0"
        assert summary.retrieval_recall == 0.0
        assert summary.tool_call_cap_hits == 0

    def test_query_without_the_declared_token_is_f1(self, install_model):
        install_model(
            [
                {"tool_calls": [call("pressure code")]},
                {"content": "no idea"},
            ]
        )

        summary = self._run(
            scenario_with_pins("doc_a_c0", query_must_contain=["NBL-420"]),
            ScriptedBackend([[episode("doc_noise_c0")]]),
        )

        assert summary.turn_results[0].failure_class == "F1"

    def test_cap_hit_is_reported_per_run(self, install_model):
        install_model(
            [
                {"tool_calls": [call("q1", call_id="c1")]},
                {"tool_calls": [call("q2", call_id="c2")]},
                {"content": "OK"},
            ]
        )

        summary = self._run(
            scenario_with_pins("doc_a_c0"),
            ScriptedBackend([[episode("doc_a_c0")]] * 2),
            max_tool_calls=1,
        )

        assert summary.tool_call_cap_hits == 1
        assert summary.turn_results[0].tool_call_cap_hit is True
        assert summary.max_tool_calls == 1

    def test_the_turn_is_appended_like_l2a(self, install_model):
        install_model([{"content": "OK"}])
        backend = ScriptedBackend()

        run_turn(backend)

        assert [record.chunk_id for record in backend.appended] == ["ep_s1_t1"]
        assert "User: question" in backend.appended[0].content
        assert "Assistant: OK" in backend.appended[0].content


# ── Registration ────────────────────────────────────────────────────────────


class TestRegistration:
    def test_alias_resolves_to_l2b(self):
        assert resolve_level_ids("2b") == ["level_2b_agentic_rag"]

    def test_bare_2_still_resolves_to_l2a_only(self):
        assert resolve_level_ids("2") == ["level_2_episodic_rag"]

    def test_registry_entry_and_flags(self):
        cls = AGENT_REGISTRY["level_2b_agentic_rag"]

        assert cls is Level2bAgenticRAGAgent
        assert cls.requires_memory_backend is True
        assert cls.supports_tool_calls is True




