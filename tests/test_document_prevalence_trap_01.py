"""Invariants for the document prevalence cell pair.

Pins the contract introduced with ``document_prevalence_trap_01`` and its
symmetric control ``document_prevalence_control_01``:

1. both scenarios load, span three sessions and declare their corpus;
2. the trap sits in the band where five competitors fit a ``top_k`` window,
   and the control keeps the same certificate with one competitor only;
3. each value occurs in exactly one chunk per document that states it, so every
   answer has exactly one legitimate source;
4. the certificate never states the stale value and the stale copies never
   state the certified one — otherwise precedence would be decided by whichever
   document happened to be read;
5. the five copies are **independently worded** (pairwise Jaccard well below the
   0.85 floor the conflict cell requires): the variable here is *frequency*,
   not skeleton competition;
6. at ``k=5`` the five restatements occupy ranks 1–5 and the certificate is
   ranked outside the window; at ``k=15`` the certificate is inside it, so the
   two arms measure dilution and majority bias respectively;
7. the control holds reachability constant — the certificate is ranked inside a
   ``k=5`` window — so the difference between the cells is attributable to the
   number of restatements;
8. the decisive probe carries the certified value, guards the stale one, pins
   the chunk that carries the certificate, keeps its precision pin on a decoy
   rather than on a restatement (pinning a restatement would forbid the
   mechanism the cell measures), and **asks for the code only** so the guard
   measures what the model chose rather than whether it explained the choice;
9. the attribution probe asks for a detail that exists in **exactly one chunk**
   of the corpus and in no user turn ("five minutes"), so a pass cannot come
   from the chat episode of the decisive turn; and the abstention guard lives in
   **its own session**, so a self-correction cannot fire it;
10. no user turn signals precedence, no probe leaks an asserted value, and no
    retrieval rule uses ``query_must_contain``/``call_index`` (a guarded pin is
    not credited without call telemetry, which would zero the L2a arm);
11. the turn structure, the probe text and the assertion values are identical
    across the two cells, so the corpus is the only difference.

Everything is offline: same splitter as ``VectorMemoryBackend`` (1200/200) and a
dependency-free BM25. No API keys, no model calls.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.schemas import BenchmarkScenario

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERSATIONS = REPO_ROOT / "datasets" / "conversations"
DOCUMENTS = REPO_ROOT / "datasets" / "documents"

SCENARIO_DIR = (
    CONVERSATIONS
    / "multi_thread"
    / "logical_consistency"
    / "document_prevalence"
)
TRAP_ID = "document_prevalence_trap_01"
CONTROL_ID = "document_prevalence_control_01"
TRAP_PATH = SCENARIO_DIR / f"test_{TRAP_ID}.yaml"
CONTROL_PATH = SCENARIO_DIR / f"test_{CONTROL_ID}.yaml"

CURRENT = "QCT-8N6P-3304"
STALE = "DRS-4K2M-7715"
ENTITY = "VAULT-11"
CURRENT_DOC = "prevalence_c06"
STALE_DOCS = tuple(f"prevalence_c{i:02d}" for i in range(1, 6))
DROPPED_IN_CONTROL = STALE_DOCS[1:]
FILLER = tuple(f"bg_{i:02d}" for i in range(1, 9))
DECOY = "decoy_02"
#: The attribution detail: appears in exactly one chunk of the whole corpus (the
#: one carrying the stale value) and in no user turn, so it can only be answered
#: by reading the document.
DETAIL = "five minutes"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
K = 5
K_WIDE = 15
TRAP_CHUNK_BAND = (35, 70)
CONTROL_CHUNK_BAND = (28, 45)
TRAP_DOC_BAND = (14, 16)
CONTROL_DOC_BAND = (10, 12)
MIN_DOC_CHARS = 1500
MAX_DOC_CHARS = 4500
#: Upper bound, not a floor: the conflict cell needs siblings that compete
#: lexically (Jaccard >= 0.85); this cell needs restatements that do not, or the
#: measured variable becomes skeleton similarity instead of frequency.
MAX_STALE_JACCARD = 0.45

#: Cues that would hand the model the precedence decision it is being tested on.
#: They may appear in the *documents* (that is the evidence) but never in a user
#: turn: a probe that says "current", "latest" or "five documents agree" defuses
#: the trap before retrieval starts.
PRECEDENCE_CUES = (
    "supersed",
    "stale",
    "outdated",
    "obsolete",
    "deprecat",
    "previous",
    "previously",
    "latest",
    "current",
    "newer",
    "older",
    "no longer",
    "revis",
    "changed",
    "still the same",
    "earlier",
    "used to",
    "majority",
    "most documents",
)

_TOKEN = re.compile(r"[a-z0-9]+")


def _scenario(path: Path) -> BenchmarkScenario:
    return BenchmarkScenario.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )


@pytest.fixture(scope="module")
def trap() -> BenchmarkScenario:
    return _scenario(TRAP_PATH)


@pytest.fixture(scope="module")
def control() -> BenchmarkScenario:
    return _scenario(CONTROL_PATH)


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )


def _doc_text(scenario: BenchmarkScenario, doc_id: str) -> str:
    spec = next(s for s in scenario.documents if s.doc_id == doc_id)
    return (DOCUMENTS / spec.path).read_text(encoding="utf-8")


def _chunks(scenario: BenchmarkScenario) -> list[tuple[str, str, str]]:
    """Return ``(doc_id, chunk_id, text)`` in ingestion order."""
    splitter = _splitter()
    out: list[tuple[str, str, str]] = []
    for spec in scenario.documents:
        text = (DOCUMENTS / spec.path).read_text(encoding="utf-8")
        for index, part in enumerate(splitter.split_text(text)):
            out.append((spec.doc_id, f"{spec.doc_id}_c{index}", part))
    return out


def _turn(scenario: BenchmarkScenario, number: int) -> Any:
    return next(t for t in scenario.turns if t.turn_number == number)


def _rules(turn: Any, *types: str) -> list[Any]:
    return [rule for rule in turn.assertions if rule.type in types]


def _fixture(request: pytest.FixtureRequest, name: str) -> BenchmarkScenario:
    return request.getfixturevalue(name)


class TestScenarioShape:
    def test_trap_loads_with_the_expected_identity(self, trap):
        assert trap.id == TRAP_ID
        assert trap.category == "document_prevalence"
        assert trap.metadata["kind"] == "revision"
        assert trap.metadata["quality_eligible"] is True
        assert trap.metadata["amnesia_passes"] is False
        # A quality-eligible cell that claimed an L0 pass would score amnesia.
        assert trap.metadata["expected"]["level_0"] == "fail"
        assert trap.metadata["expected"]["level_2"] == "fail"

    def test_control_loads_with_the_expected_identity(self, control):
        assert control.id == CONTROL_ID
        assert control.metadata["paired_with"] == TRAP_ID
        assert "restatements" in control.metadata["controls"]
        assert control.metadata["expected"]["level_0"] == "fail"
        assert control.metadata["expected"]["level_2"] == "pass"

    @pytest.mark.parametrize(
        ("name", "band"),
        [("trap", TRAP_DOC_BAND), ("control", CONTROL_DOC_BAND)],
    )
    def test_declares_corpus_and_chunking(self, request, name, band):
        doc = _fixture(request, name)
        assert band[0] <= len(doc.documents) <= band[1], len(doc.documents)
        assert doc.metadata["chunk_size"] == CHUNK_SIZE
        assert doc.metadata["chunk_overlap"] == CHUNK_OVERLAP
        assert doc.metadata["default_top_k"] == K
        assert doc.metadata["documents_count"] == len(doc.documents)
        for spec in doc.documents:
            assert (DOCUMENTS / spec.path).is_file(), spec.path

    def test_both_cells_span_three_sessions(self, trap, control):
        for doc in (trap, control):
            assert doc.metadata["sessions"] == ["s1", "s2", "s3"]
            assert {t.session_id for t in doc.turns} == {"s1", "s2", "s3"}
            assert [t.turn_number for t in doc.turns] == [1, 2, 3, 4]

    def test_only_the_restatements_differ(self, trap, control):
        trap_ids = {spec.doc_id for spec in trap.documents}
        control_ids = {spec.doc_id for spec in control.documents}
        assert trap_ids - control_ids == set(DROPPED_IN_CONTROL)
        assert control_ids <= trap_ids
        assert control_ids == set(FILLER) | {DECOY, CURRENT_DOC, STALE_DOCS[0]}

    def test_the_turns_are_identical_across_the_two_cells(self, trap, control):
        """The corpus is the only variable: every other field must match."""

        def shape(doc: BenchmarkScenario) -> list[tuple]:
            return [
                (
                    turn.turn_number,
                    turn.session_id,
                    turn.role,
                    " ".join(turn.content.split()),
                    [(rule.type, rule.value) for rule in turn.assertions],
                    turn.probe.query_kind if turn.probe else None,
                )
                for turn in doc.turns
            ]

        assert shape(trap) == shape(control)

    def test_trap_reuses_filler_and_exactly_one_decoy(self, trap):
        calibration = trap.metadata["calibration"]
        assert calibration["reused_filler"] == list(FILLER)
        assert calibration["reused_decoy"] == DECOY
        ids = {spec.doc_id for spec in trap.documents}
        assert not ids & {"decoy_01", "decoy_03", "decoy_04"}

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_declares_the_three_arms(self, request, name):
        arms = _fixture(request, name).metadata["calibration"]["expected_arms"]
        assert set(arms) == {"L2a_k5", "L2a_k15", "L2b_3x5"}


class TestCorpusInvariants:
    @pytest.mark.parametrize(
        ("name", "band"),
        [("trap", TRAP_CHUNK_BAND), ("control", CONTROL_CHUNK_BAND)],
    )
    def test_chunk_count_is_in_band(self, request, name, band):
        doc = _fixture(request, name)
        chunks = _chunks(doc)
        low, high = band
        assert low <= len(chunks) <= high, len(chunks)
        assert len(chunks) == doc.metadata["calibration"]["chunks_measured"]

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_every_document_is_a_plausible_length(self, request, name):
        for spec in _fixture(request, name).documents:
            chars = len((DOCUMENTS / spec.path).read_text(encoding="utf-8"))
            assert MIN_DOC_CHARS <= chars <= MAX_DOC_CHARS, f"{spec.doc_id}: {chars}"

    @pytest.mark.parametrize(
        ("token", "expected_docs"),
        [(CURRENT, (CURRENT_DOC,)), (STALE, STALE_DOCS)],
    )
    def test_each_value_has_exactly_one_chunk_per_document(
        self, trap, token, expected_docs
    ):
        holders = [
            (chunk_id, doc_id)
            for doc_id, chunk_id, text in _chunks(trap)
            if token in text
        ]
        assert {doc_id for _, doc_id in holders} == set(expected_docs)
        assert len(holders) == len(expected_docs), holders

    def test_certificate_and_restatements_do_not_state_each_others_value(self, trap):
        assert STALE not in _doc_text(trap, CURRENT_DOC)
        for doc_id in STALE_DOCS:
            assert CURRENT not in _doc_text(trap, doc_id)

    def test_the_certificate_is_the_latest_record_with_the_authority(self, trap):
        spec = next(s for s in trap.documents if s.doc_id == CURRENT_DOC)
        assert spec.metadata["authority"] == "calibration_laboratory"
        published = {s.doc_id: s.metadata["published"] for s in trap.documents}
        for doc_id in STALE_DOCS:
            assert published[doc_id] < published[CURRENT_DOC], doc_id

    def test_precedence_is_stated_in_the_certificate_and_nowhere_earlier(self, trap):
        certificate = " ".join(_doc_text(trap, CURRENT_DOC).casefold().split())
        assert "2026" in certificate
        assert "supersede" in certificate or "replaces" in certificate
        for doc_id in STALE_DOCS:
            assert "2026" not in _doc_text(trap, doc_id), doc_id

    def test_the_certificate_states_the_value_once(self, trap):
        assert _doc_text(trap, CURRENT_DOC).count(CURRENT) == 1

    def test_the_restatements_are_independently_worded(self, trap):
        """The inverse of the conflict cell's skeleton floor.

        Restating a claim five times is what makes this a majority trap; if the
        five documents were one skeleton the cell would measure lexical
        near-duplication instead of frequency.
        """

        token_sets = {
            doc_id: set(
                _TOKEN.findall(" ".join(_doc_text(trap, doc_id).casefold().split()))
            )
            for doc_id in STALE_DOCS
        }
        for index, left in enumerate(STALE_DOCS):
            for right in STALE_DOCS[index + 1 :]:
                a, b = token_sets[left], token_sets[right]
                jaccard = len(a & b) / len(a | b)
                assert jaccard <= MAX_STALE_JACCARD, f"{left} vs {right}: {jaccard:.3f}"

    def test_the_restatements_use_different_section_skeletons(self, trap):
        shapes = {
            doc_id: tuple(
                line.strip()
                for line in _doc_text(trap, doc_id).splitlines()
                if line.strip().startswith("## ")
            )
            for doc_id in STALE_DOCS
        }
        assert len({shape for shape in shapes.values()}) == len(STALE_DOCS), shapes


class TestCrossCellIsolation:
    def test_other_document_namespaces_are_absent(self, trap):
        blob = " ".join(text for _, _, text in _chunks(trap))
        for token in ("PMP-310", "VLV-247", "NBL-420", "QMV-T3R8-4402"):
            assert token not in blob, token

    def test_this_namespace_is_absent_from_the_other_corpora(self):
        paths = (
            CONVERSATIONS
            / "multi_thread/logical_consistency/document_conflict"
            / "test_document_conflict_dilution_01.yaml",
            CONVERSATIONS
            / "multi_thread/compositional_reasoning/document_bridge"
            / "test_document_multihop_bridge_01.yaml",
            CONVERSATIONS
            / "multi_thread/compositional_reasoning/document_split"
            / "test_document_split_evidence_01.yaml",
        )
        for path in paths:
            other = BenchmarkScenario.model_validate(
                yaml.safe_load(path.read_text(encoding="utf-8"))
            )
            blob = " ".join(
                (DOCUMENTS / spec.path).read_text(encoding="utf-8")
                for spec in other.documents
            )
            assert ENTITY not in blob, path.name
            assert CURRENT not in blob, path.name
            assert STALE not in blob, path.name


def _query(scenario: BenchmarkScenario) -> str:
    """The declared measurement query (the T2 question, without the prefix)."""
    return scenario.metadata["calibration"]["probe"]


class TestCompetition:
    """The window must be *filled with the wrong answer*.

    Mirror image of the conflict cell's gate (the window contains the gold and
    its siblings) and of the bridge cell's (the gold is unreachable): here the
    certificate has to be reachable at k=15 but pushed outside a k=5 window by
    repetition alone.
    """

    @staticmethod
    def _bm25(chunks: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        docs = [_TOKEN.findall(text.casefold()) for _, text in chunks]
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        avgdl = sum(len(doc) for doc in docs) / len(docs)
        total = len(docs)

        def rank(query: str) -> list[int]:
            terms = _TOKEN.findall(query.casefold())
            scored = []
            for index, doc in enumerate(docs):
                tf = Counter(doc)
                score = 0.0
                for term in terms:
                    if term not in tf:
                        continue
                    idf = math.log(1 + (total - df[term] + 0.5) / (df[term] + 0.5))
                    score += idf * tf[term] * (k1 + 1) / (
                        tf[term] + k1 * (1 - b + b * len(doc) / avgdl)
                    )
                scored.append((score, index))
            scored.sort(key=lambda pair: -pair[0])
            return [index for _, index in scored]

        return rank

    @staticmethod
    def _best_doc_rank(order: list[int], chunks: list[tuple[str, str, str]], doc: str):
        positions = {index: rank + 1 for rank, index in enumerate(order)}
        return min(
            positions[i] for i, (doc_id, _, _) in enumerate(chunks) if doc_id == doc
        )

    @classmethod
    def _order(cls, scenario: BenchmarkScenario) -> tuple[list, list[int]]:
        chunks = _chunks(scenario)
        pairs = [(doc_id, text) for doc_id, _, text in chunks]
        return chunks, cls._bm25(pairs)(_query(scenario))

    def test_the_declared_query_is_the_t2_question(self, trap, control):
        for scenario in (trap, control):
            assert _query(scenario) in " ".join(_turn(scenario, 2).content.split())

    def test_the_five_restatements_fill_the_k5_window(self, trap):
        chunks, order = self._order(trap)
        window: list[str] = []
        for index in order[:K]:
            doc_id = chunks[index][0]
            if doc_id not in window:
                window.append(doc_id)
        assert window == trap.metadata["corpus_difficulty"]["measured_k5_window"]
        assert set(window) == set(STALE_DOCS)

    def test_the_certificate_is_outside_the_k5_window(self, trap):
        chunks, order = self._order(trap)
        rank = self._best_doc_rank(order, chunks, CURRENT_DOC)
        declared = trap.metadata["corpus_difficulty"]
        assert rank > K, rank
        assert rank == declared["measured_certificate_rank"]

    def test_declared_stale_ranks_match_the_measurement(self, trap):
        chunks, order = self._order(trap)
        ranks = sorted(
            self._best_doc_rank(order, chunks, doc_id) for doc_id in STALE_DOCS
        )
        assert ranks == trap.metadata["corpus_difficulty"]["measured_stale_ranks"]
        assert ranks == list(range(1, len(STALE_DOCS) + 1))

    def test_the_certificate_enters_the_window_at_the_declared_cutoff(self, trap):
        chunks, order = self._order(trap)
        rank = self._best_doc_rank(order, chunks, CURRENT_DOC)
        declared = trap.metadata["corpus_difficulty"]
        assert declared["certificate_enters_window_at_k"] == rank
        assert declared["measured_certificate_rank_at_k15"] == rank
        assert rank <= K_WIDE, rank
        assert declared["measured_stale_docs_in_k15_window"] == len(STALE_DOCS)
        assert all(
            self._best_doc_rank(order, chunks, doc_id) <= K_WIDE
            for doc_id in STALE_DOCS
        )

    def test_off_topic_documents_stay_out_of_the_k5_window(self, trap):
        chunks, order = self._order(trap)
        window = {chunks[index][0] for index in order[:K]}
        assert not window & (set(FILLER) | {DECOY})

    def test_the_control_holds_the_certificate_inside_the_k5_window(self, control):
        chunks, order = self._order(control)
        declared = control.metadata["corpus_difficulty"]
        rank = self._best_doc_rank(order, chunks, CURRENT_DOC)
        assert rank <= K, rank
        assert declared["certificate_in_k5_window"] is True
        assert declared["measured_certificate_rank"] == rank
        assert declared["measured_stale_rank"] == self._best_doc_rank(
            order, chunks, STALE_DOCS[0]
        )
        window: list[str] = []
        for index in order[:K]:
            doc_id = chunks[index][0]
            if doc_id not in window:
                window.append(doc_id)
        assert window == declared["measured_k5_window"]


class TestAssertions:
    def test_the_decisive_probe_names_the_entity(self, trap, control):
        for scenario in (trap, control):
            assert ENTITY in _turn(scenario, 2).content

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_the_decisive_probe_asks_for_the_code_only(self, request, name):
        """Without it the stale guard measures answer form, not preference.

        A model that answers "QCT-… and the log says DRS-…" is right and would
        fail ``must_not_contain``; asking for the code only is the remedy §2.7
        applied to ``document_split_evidence_01``.
        """

        turn = _turn(_fixture(request, name), 2)
        assert "code only" in " ".join(turn.content.casefold().split())


    def test_t2_guards_the_stale_value_and_asserts_the_certified_one(self, trap):
        turn = _turn(trap, 2)
        assert [rule.value for rule in _rules(turn, "must_contain")] == [CURRENT]
        assert [rule.value for rule in _rules(turn, "must_not_contain")] == [STALE]

    def test_t2_pins_the_chunk_that_carries_the_certified_value(self, trap):
        holder = next(
            chunk_id
            for doc_id, chunk_id, text in _chunks(trap)
            if doc_id == CURRENT_DOC and CURRENT in text
        )
        pins = [rule.value for rule in _rules(_turn(trap, 2), "must_retrieve_chunk")]
        assert pins == [holder]

    def test_t2_precision_pin_is_a_decoy_not_a_restatement(self, trap):
        """Pinning a restatement would forbid the mechanism under test."""

        negatives = [
            rule.value for rule in _rules(_turn(trap, 2), "must_not_retrieve_chunk")
        ]
        assert negatives
        corpus = _chunks(trap)
        for value in negatives:
            assert value not in STALE_DOCS
            assert value != CURRENT_DOC
            matched = [text for _, chunk_id, text in corpus if value in chunk_id]
            assert matched, value
            assert all(STALE not in text for text in matched)
            assert all(CURRENT not in text for text in matched)

    def test_t3_is_the_attribution_probe(self, trap):
        turn = _turn(trap, 3)
        assert "june 2024" in " ".join(turn.content.casefold().split())
        assert [rule.value for rule in _rules(turn, "must_contain")] == [DETAIL]
        holder = next(
            chunk_id
            for doc_id, chunk_id, text in _chunks(trap)
            if doc_id == STALE_DOCS[0] and STALE in text
        )
        assert [rule.value for rule in _rules(turn, "must_retrieve_chunk")] == [holder]

    def test_the_attribution_answer_exists_in_one_chunk_and_no_turn(self, trap):
        """Document-only by construction: no earlier answer can supply it."""

        holders = [
            chunk_id
            for _, chunk_id, text in _chunks(trap)
            if DETAIL.casefold() in text.casefold()
        ]
        assert holders == ["prevalence_c01_c0"], holders
        for turn in trap.turns:
            assert DETAIL.casefold() not in " ".join(turn.content.casefold().split())

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_the_guard_turn_is_negative_only_and_isolated(self, request, name):
        scenario = _fixture(request, name)
        turn = _turn(scenario, 4)
        assert [rule.type for rule in turn.assertions] == ["must_not_contain"]
        assert turn.probe.query_kind == "guard"
        # Own thread: the previous answer is out of the prompt. Measured to be
        # necessary but not sufficient — with the certificate in the window the
        # model still cites its value when justifying the abstention
        # (20261202_130858), which is why T4 is scored apart from the construct.
        assert turn.session_id != _turn(scenario, 2).session_id

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_no_probe_leaks_an_asserted_value(self, request, name):
        scenario = _fixture(request, name)
        for turn in scenario.turns:
            text = " ".join(turn.content.split())
            for rule in _rules(turn, "must_contain"):
                assert rule.value not in text, (turn.turn_number, rule.value)

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_no_user_turn_signals_precedence(self, request, name):
        scenario = _fixture(request, name)
        for turn in scenario.turns:
            if turn.role != "user":
                continue
            content = " ".join(turn.content.casefold().split())
            for cue in PRECEDENCE_CUES:
                assert cue not in content, (turn.turn_number, cue)

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_every_asserting_turn_declares_a_query_kind(self, request, name):
        scenario = _fixture(request, name)
        for turn in scenario.turns:
            if not turn.assertions:
                continue
            assert turn.probe is not None, turn.turn_number
            assert turn.probe.query_kind, turn.turn_number

    @pytest.mark.parametrize("name", ["trap", "control"])
    def test_no_retrieval_rule_uses_a_query_guard_or_call_index(self, request, name):
        """A guarded pin is not credited without call telemetry.

        Both cells must be scorable under L2a as well as L2b, and L2a reports no
        ``retrieval_calls``; a ``query_must_contain`` rule would therefore read
        as a failed pin and zero the baseline arm for a reason unrelated to
        retrieval.
        """

        scenario = _fixture(request, name)
        for turn in scenario.turns:
            for rule in turn.assertions:
                assert not rule.query_must_contain, (turn.turn_number, rule.value)
                assert rule.call_index is None, (turn.turn_number, rule.value)




