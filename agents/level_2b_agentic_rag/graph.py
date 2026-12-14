"""agents.level_2b_agentic_rag.graph — Level 2b: Agentic Naive-RAG Agent.

Implements **Level 2b** as a bounded retrieval loop over the *same* append-only
episodic store L2a uses::

    START ──► agent_turn_node ──► append_node ──► END

``agent_turn_node`` holds the loop internally (``TODOs/l2b-telemetry-contract-todo.md``
§"Decisión de grafo adoptada")::

    model(+tools) ──► tool_call? ──yes──► backend.retrieve ──► ToolMessage ──┐
         ▲                                                                     │
         └─────────────────────────────────────────────────────────────────────┘
                              └──no──► final answer (the only new message)

Design decisions (``TODOs/l2b-sequencing-plan.md`` §3):

- **The tool is declared to the model, executed here.** ``retrieve_documents``
  reaches the model through ``bind_tools``, but the call itself runs inside the
  node: it needs ``config["configurable"]`` (backend, ``session_id`` for
  ``exclude_session_id``, ``top_k``, ``max_tool_calls``) and it must emit one
  telemetry entry per call. A ``ToolNode`` would hide both.
- **Every call returns the content-only block** (``_format_memory_block``,
  imported from L2 so the text the model sees is byte-identical to L2a) as a
  ``ToolMessage``. The union across calls feeds the assertion match set and the
  token accounting — it is never injected a second time.
- **Tool messages are ephemeral.** Only the final ``AIMessage`` is returned in
  ``messages``: checkpointing intermediate ``ToolMessage``s would replay
  document chunks into the next turn's context and break the byte-stable prefix
  L2a relies on (``_MEMORY_SEPARATOR`` rationale in the L2 module).
- **``max_tool_calls`` is a hard cap** (default 3). Hitting it is a recorded
  state (``tool_call_cap_hit``), not an error: the unanswered calls get a
  budget-exhausted tool message and the model is asked to answer with what it
  has, without tools bound.
- **No calls is a valid answer** (``retrieval_skipped``) — failure class F0,
  observable instead of inferred.

Model, backend, ``top_k`` and the cap all arrive through ``configurable`` —
Zero Hardcoding, exactly like L2a.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.base import BaseBenchmarkAgent
from agents.level_2_episodic_rag.backends.base import estimate_tokens
from agents.level_2_episodic_rag.graph import (
    DEFAULT_TOP_K,
    _format_memory_block,
    _message_text,
    append_node,
)
from core.metrics import union_retrieved_episodes
from core.model_factory import create_model
from core.schemas import L2AgentState

logger = logging.getLogger(__name__)

#: Hard per-turn cap when ``configurable["max_tool_calls"]`` is absent. The CLI
#: default is the same 3 (``run.py --max-tool-calls``); the runner only forwards
#: it for levels with ``supports_tool_calls = True``.
DEFAULT_MAX_TOOL_CALLS = 3

#: Tool result shown to the model when a search matched nothing. A call that
#: returns no chunks is still recorded in ``retrieval_calls`` (``chunk_ids: []``)
#: — "retrieved nothing" must be representable, not swallowed.
_EMPTY_RETRIEVAL_MESSAGE = "(no stored memories matched this query)"

#: Tool result shown for calls discarded by the cap. The model needs *some*
#: answer for every tool-call id it emitted (providers reject an unanswered
#: call), and the text doubles as the instruction to stop searching.
_BUDGET_EXHAUSTED_MESSAGE = (
    "Retrieval budget exhausted — answer using the information already retrieved."
)


# ── Tool schema ──────────────────────────────────────────────────────────────


@tool
def retrieve_documents(query: str, k: int = DEFAULT_TOP_K) -> str:
    """Search stored documents and earlier conversation sessions.

    Use this before answering whenever the answer may live outside the current
    conversation. The search is literal and narrow: include the exact
    identifiers you already know (asset codes, names, dates).

    Args:
        query: Self-contained search text. Do not use pronouns or references
            such as "it" or "that document" — name what you are looking for.
        k: Maximum number of chunks to return (default 5). Clamped to the
            run's ``--top-k``.
    """
    # Execution happens in ``agent_turn_node``, which owns the backend and the
    # telemetry. Reaching this body means somebody invoked the tool directly —
    # fail loudly rather than reporting an empty retrieval as a real result.
    raise RuntimeError(
        "retrieve_documents is executed by agent_turn_node; "
        "it must never run outside the graph"
    )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _zeroed_retrieval() -> dict[str, Any]:
    """Full per-turn telemetry block for turns that cannot retrieve anything.

    Same shape as L2's ``_zeroed_retrieval`` plus the L2b channels, so
    ``_read_l2_telemetry`` sees a homogeneous record (absent vs. zero must never
    be two different code paths downstream).
    """
    return {
        "retrieved_memories": [],
        "retrieved_context_chars": 0,
        "retrieved_context_tokens": 0,
        "retrieval_latency_ms": 0.0,
        "embedding_latency_ms": 0.0,
        "embedding_tokens": 0,
        "embedding_cache_hits": 0,
        "embedding_cache_misses": 0,
        "retrieval_calls": [],
        "retrieval_call_count": 0,
        "retrieval_skipped": True,
        "tool_call_cap_hit": False,
        "retrieval_context_tokens_gross": 0,
    }


def _tool_call_args(spec: dict[str, Any]) -> dict[str, Any]:
    """Return a tool call's arguments, tolerating malformed model output."""
    args = spec.get("args")
    return args if isinstance(args, dict) else {}


def _execute_retrieval(
    backend: Any,
    spec: dict[str, Any],
    *,
    call_index: int,
    session_id: str,
    top_k: int,
) -> tuple[dict[str, Any], str]:
    """Run one retrieval tool call and build its telemetry entry + model block.

    ``exclude_session_id`` is applied exactly as L2a's ``retrieve_node`` does:
    the active session's own chat episodes are already in-context via the
    checkpointer, and ``source="document"`` chunks are never excluded.

    A blank query is **recorded, not executed**: it becomes a call with
    ``chunk_ids: []`` and zero latency, which is what lets the taxonomy report
    F1/F2 instead of silently hiding a wasted iteration.

    Args:
        backend: ``EpisodicMemoryBackend`` injected through ``configurable``.
        spec: One ``AIMessage.tool_calls`` entry (``{name, args, id}``).
        call_index: 1-based position of this call within the turn.
        session_id: Session whose chat episodes must be excluded.
        top_k: The run's ``--top-k``; a larger ``k`` from the model is clamped.

    Returns:
        ``(call_entry, block)`` — the telemetry dict and the content-only block
        that becomes the ``ToolMessage`` shown to the model.
    """
    args = _tool_call_args(spec)
    query = str(args.get("query") or "").strip()
    requested_k = args.get("k")
    try:
        requested_k = int(requested_k) if requested_k is not None else top_k
    except (TypeError, ValueError):
        requested_k = top_k
    k_used = max(1, min(requested_k, top_k))

    entry: dict[str, Any] = {
        "call_index": call_index,
        "tool": "retrieve_documents",
        "query": query,
        "k": k_used,
        "chunk_ids": [],
        "episodes": [],
        "top_score": None,
        "context_chars": 0,
        "context_tokens": 0,
        "latency_ms": 0.0,
        "embedding_latency_ms": 0.0,
        "embedding_tokens": 0,
    }

    if not query:
        logger.warning(
            "L2b call %d: empty query — recorded without hitting the backend",
            call_index,
        )
        return entry, _EMPTY_RETRIEVAL_MESSAGE

    telemetry = backend.retrieve(query, k_used, exclude_session_id=session_id)
    episodes = [episode.model_dump() for episode in telemetry.episodes]
    block = _format_memory_block(episodes)

    entry.update(
        {
            "chunk_ids": [str(ep.get("chunk_id")) for ep in episodes],
            "episodes": episodes,
            "top_score": max(
                (float(ep.get("score") or 0.0) for ep in episodes), default=None
            ),
            "context_chars": len(block),
            "context_tokens": estimate_tokens(block) if block else 0,
            "latency_ms": telemetry.retrieval_latency_ms,
            "embedding_latency_ms": telemetry.embedding_latency_ms,
            "embedding_tokens": telemetry.embedding_tokens,
        }
    )

    logger.debug(
        "L2b call %d: query=%r k=%d -> %d chunk(s), block=%d chars",
        call_index,
        query[:60],
        k_used,
        len(episodes),
        len(block),
    )
    return entry, (block or _EMPTY_RETRIEVAL_MESSAGE)


# ── Graph Nodes ──────────────────────────────────────────────────────────────


def agent_turn_node(state: L2AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Run one bounded retrieval loop and answer, emitting full per-turn telemetry.

    The loop is a plain ``while`` inside a single node — no graph cycle, no
    reducer. That is deliberate (``l2b-telemetry-contract-todo.md`` §"Decisión de
    grafo adoptada"): every telemetry channel is a per-turn **overwrite**
    channel, so returning the complete lists once avoids the checkpointer
    double-counting that a cycle with ``operator.add`` would introduce.

    Termination is guaranteed: each iteration either consumes the cap (and then
    answers without tools) or executes at least one call, so the number of
    iterations is bounded by ``max_tool_calls`` plus one.

    Args:
        state: Graph state; ``messages`` holds the checkpointed history plus the
            latest human turn.
        config: Runtime configuration. Read from ``configurable``:
            ``model_id``, ``system_prompt``, ``model_kwargs``, ``session_id``,
            ``top_k``, ``max_tool_calls`` and ``memory_backend`` (Zero Hardcoding).

    Returns:
        A state update with the final ``AIMessage`` as the **only** new message
        (tool messages stay ephemeral) plus the L2a channels and the L2b ones:
        ``retrieval_calls``, ``retrieval_call_count``, ``retrieval_skipped``,
        ``tool_call_cap_hit``, ``retrieval_context_tokens_gross``.
    """
    configurable = config.get("configurable", {})
    backend = configurable.get("memory_backend")
    model_id = configurable["model_id"]
    system_prompt = configurable.get(
        "system_prompt", "You are a helpful assistant."
    )
    model_kwargs: dict[str, Any] = configurable.get("model_kwargs", {})
    session_id = configurable.get("session_id", "default")
    top_k = int(configurable.get("top_k", DEFAULT_TOP_K))
    max_tool_calls = max(
        1, int(configurable.get("max_tool_calls", DEFAULT_MAX_TOOL_CALLS))
    )

    messages = list(state["messages"])
    if not messages:
        logger.warning("L2b agent_turn_node: empty message list — nothing to answer")
        return {"messages": []}

    # Same layout as L2's model_node: system prompt, then the checkpointed
    # thread (byte-stable prefix), with the latest human turn last.
    payload = [SystemMessage(content=system_prompt), *messages]

    model = create_model(model_id, **model_kwargs)

    if backend is None:
        # No store: documents cannot exist, so the honest answer is a plain
        # completion with zeroed retrieval telemetry (L0 behaviour), exactly as
        # L2 does when its backend is missing.
        logger.warning(
            "L2b agent_turn_node: no memory_backend in configurable — "
            "retrieval unavailable (telemetry zeroed)"
        )
        return {"messages": [model.invoke(payload)], **_zeroed_retrieval()}

    try:
        tool_model = model.bind_tools([retrieve_documents])
    except (NotImplementedError, AttributeError):
        # A provider without tool support must not crash the run: it degrades to
        # "never retrieved", which the taxonomy reports as F0, and the warning
        # says why the whole arm is F0 instead of leaving it to guesswork.
        logger.warning(
            "L2b: model %s does not support tool binding — every probe will be "
            "classified F0 (no retrieval attempted)",
            model_id,
        )
        tool_model = model

    calls: list[dict[str, Any]] = []
    cap_hit = False
    embedding_latency_ms = 0.0
    embedding_tokens = 0

    response = tool_model.invoke(payload)
    while True:
        tool_calls = list(getattr(response, "tool_calls", None) or [])
        if not tool_calls:
            break

        payload.append(response)
        for spec in tool_calls:
            call_id = str(spec.get("id") or f"call_{len(calls) + 1}")
            if len(calls) >= max_tool_calls:
                # Discarded, but the call id must still be answered or the next
                # provider request is rejected for an unanswered tool call.
                cap_hit = True
                payload.append(
                    ToolMessage(
                        content=_BUDGET_EXHAUSTED_MESSAGE, tool_call_id=call_id
                    )
                )
                continue

            started = time.perf_counter()
            entry, block = _execute_retrieval(
                backend,
                spec,
                call_index=len(calls) + 1,
                session_id=session_id,
                top_k=top_k,
            )
            entry["tool_latency_ms"] = round(
                (time.perf_counter() - started) * 1000.0, 3
            )
            calls.append(entry)
            embedding_latency_ms += float(entry["embedding_latency_ms"])
            embedding_tokens += int(entry["embedding_tokens"])
            payload.append(ToolMessage(content=block, tool_call_id=call_id))

        # Once the cap is reached the model answers with what it already has:
        # the un-bound model cannot ask for another search.
        response = (model if cap_hit else tool_model).invoke(payload)
        if cap_hit:
            break

    if getattr(response, "tool_calls", None):
        # A model that keeps asking after the cap would leave an unanswered tool
        # call in the thread, which providers reject on the following turn.
        response = AIMessage(
            content=_message_text(response) or _BUDGET_EXHAUSTED_MESSAGE
        )

    union = union_retrieved_episodes([], calls)
    union_block = _format_memory_block(union)
    gross_tokens = sum(int(call.get("context_tokens") or 0) for call in calls)

    logger.debug(
        "L2b turn: %d call(s) (cap=%d, hit=%s), %d unique chunk(s), "
        "gross=%d tokens, union=%d tokens",
        len(calls),
        max_tool_calls,
        cap_hit,
        len(union),
        gross_tokens,
        estimate_tokens(union_block) if union_block else 0,
    )

    return {
        "messages": [response],
        # ── L2b channels (TODOs/l2b-telemetry-contract-todo.md §2.1) ──────────
        "retrieval_calls": calls,
        "retrieval_call_count": len(calls),
        "retrieval_skipped": not calls,
        "tool_call_cap_hit": cap_hit,
        "retrieval_context_tokens_gross": gross_tokens,
        # ── L2a channels: the union is what the pins are scored against, and
        # what "the context the agent had" means for comparability with L2a ───
        "retrieved_memories": union,
        "retrieved_context_chars": len(union_block),
        "retrieved_context_tokens": (
            estimate_tokens(union_block) if union_block else 0
        ),
        "retrieval_latency_ms": sum(
            float(call.get("latency_ms") or 0.0) for call in calls
        ),
        "embedding_latency_ms": embedding_latency_ms,
        "embedding_tokens": embedding_tokens,
        # Retrieval never touches the ingestion cache (queries are never
        # cached); reset so append_node accumulates only this turn's counters.
        "embedding_cache_hits": 0,
        "embedding_cache_misses": 0,
    }


# ── Agent Class ──────────────────────────────────────────────────────────────


class Level2bAgenticRAGAgent(BaseBenchmarkAgent):
    """Level 2b: agentic Naive-RAG over the L2a append-only episodic store.

    Same two memory tiers as L2a (``MemorySaver`` intra-session + cross-thread
    episodic backend) and the same content-only memory block. The single
    difference is the variable under study: retrieval becomes a **decision**,
    taken by the model through a bounded tool loop, instead of one fixed
    ``retrieve(query, top_k)`` per turn.

    The comparison the benchmark needs is therefore paired and clean: L2a-5,
    L2a-15 (budget-matched one-shot) and L2b-3x5 differ in *how* the same
    corpus is queried, not in what the store contains or how a chunk is
    rendered.

    Flags:
        requires_memory_backend: ``True`` — the loop queries the injected
            ``EpisodicMemoryBackend`` exactly like L2a (the CLI builds the
            embedder for levels that set this).
        supports_tool_calls: ``True`` — the runner forwards
            ``--max-tool-calls`` into ``configurable`` only for levels with
            this flag, so L0/L1/L2a keep a byte-identical configurable.
    """

    requires_memory_backend = True
    supports_tool_calls = True

    @property
    def level(self) -> str:
        return "level_2b_agentic_rag"

    def build_graph(self, tools: list[Any] | None = None) -> Any:
        """Build and compile the Level 2b agentic-RAG graph.

        Topology: ``agent_turn → append``. The retrieval loop lives inside
        ``agent_turn_node``, so the graph has no cycle and no reducer.

        Args:
            tools: Ignored (warning logged if non-empty). The retrieval tool is
                built here and bound in the node, because its execution needs
                the run's ``configurable`` (backend, session, top_k, cap).

        Returns:
            A compiled ``StateGraph`` with a ``MemorySaver`` checkpointer whose
            long-term store is supplied at runtime through
            ``configurable["memory_backend"]``.
        """
        if tools:
            logger.warning(
                "Level 2b binds its own retrieve_documents tool inside the "
                "turn node — ignoring %d provided tool(s)",
                len(tools),
            )

        builder = StateGraph(L2AgentState)

        builder.add_node("agent_turn", agent_turn_node)
        builder.add_node("append", append_node)

        builder.add_edge(START, "agent_turn")
        builder.add_edge("agent_turn", "append")
        builder.add_edge("append", END)

        compiled = builder.compile(checkpointer=MemorySaver())

        logger.info(
            "Level 2b agentic-RAG graph compiled (bounded tool loop in "
            "agent_turn, MemorySaver checkpointer)"
        )
        return compiled





