"""Tests for scripts/prewarm_embed_cache.py — offline fake embedder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.embedding_cache import wrap_with_cache  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "prewarm_embed_cache", REPO_ROOT / "scripts" / "prewarm_embed_cache.py"
)
assert _SPEC is not None and _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

DIMS = 8


def _write_transcripts(root: Path, texts: list[str]) -> Path:
    transcripts = root / "_transcripts"
    transcripts.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(texts):
        (transcripts / f"{index:02d}.md").write_text(text, encoding="utf-8")
    return transcripts


def _wrapped(tmp_path: Path, embedding_id: str = "fake-embed"):
    return wrap_with_cache(
        DeterministicFakeEmbedding(size=DIMS),
        cache_dir=tmp_path / "cache",
        embedding_id=embedding_id,
        model_id="ollama/fake",
        dims=DIMS,
    )


class TestCollectChunks:
    def test_short_transcript_is_one_chunk_and_long_is_split(self, tmp_path):
        short = "Session: s\nDate: d\n\nuser: hi\n"
        long = "Session: s\nDate: d\n\n" + "\n\n".join(
            f"user: line {i} " + "x" * 80 for i in range(60)
        )
        transcripts = _write_transcripts(tmp_path, [short, long])
        chunks = script.collect_chunks(
            transcripts, chunk_size=1200, chunk_overlap=200
        )
        assert short in chunks
        assert len(chunks) > 2
        assert all(len(chunk) <= 1200 for chunk in chunks)

    def test_duplicate_texts_are_deduped(self, tmp_path):
        transcripts = _write_transcripts(tmp_path, ["same text", "same text"])
        chunks = script.collect_chunks(
            transcripts, chunk_size=100, chunk_overlap=10
        )
        assert chunks == ["same text"]

    def test_overlap_ge_chunk_size_raises(self, tmp_path):
        transcripts = _write_transcripts(tmp_path, ["text"])
        with pytest.raises(ValueError):
            script.collect_chunks(transcripts, chunk_size=100, chunk_overlap=100)


class TestPrewarm:
    def test_fills_cache_and_second_pass_is_all_hits(self, tmp_path):
        embeddings = _wrapped(tmp_path)
        chunks = ["a" * 50, "b" * 50, "c" * 50]
        first = script.prewarm(chunks, embeddings, batch_size=2)
        assert first["embedded"] == 3
        assert first["cached"] == 0
        assert embeddings.cache.count() == 3
        second = script.prewarm(chunks, embeddings, batch_size=2)
        assert second["embedded"] == 0
        assert second["cached"] == 3
        embeddings.cache.close()

    def test_limit_caps_the_work(self, tmp_path):
        embeddings = _wrapped(tmp_path)
        stats = script.prewarm(
            ["a", "b", "c", "d"], embeddings, batch_size=2, limit=2
        )
        assert stats["chunks"] == 2
        assert stats["embedded"] == 2
        assert embeddings.cache.count() == 2
        embeddings.cache.close()


class TestMain:
    def test_main_warms_the_same_cache_file_the_runner_reads(
        self, tmp_path, monkeypatch
    ):
        dataset = tmp_path / "dataset"
        transcripts = _write_transcripts(dataset, ["Session: s\nDate: d\n\nuser: hi\n"])
        assert transcripts.is_dir()
        cache_dir = tmp_path / "embed_cache"

        def fake_create_embeddings(embedding_model, config_path=None, cache_dir=None):
            return wrap_with_cache(
                DeterministicFakeEmbedding(size=DIMS),
                cache_dir=cache_dir,
                embedding_id=embedding_model,
                model_id="ollama/fake",
                dims=DIMS,
            )

        monkeypatch.setattr(script, "create_embeddings", fake_create_embeddings)
        code = script.main(
            [
                "--dataset-dir",
                str(dataset),
                "--embed-cache",
                str(cache_dir),
                "--embedding-model",
                "fake-embed",
            ]
        )
        assert code == 0
        assert (cache_dir / "fake-embed.sqlite").is_file()

        code_again = script.main(
            [
                "--dataset-dir",
                str(dataset),
                "--embed-cache",
                str(cache_dir),
                "--embedding-model",
                "fake-embed",
            ]
        )
        assert code_again == 0

    def test_missing_transcripts_dir_is_an_error(self, tmp_path):
        code = script.main(
            [
                "--dataset-dir",
                str(tmp_path / "nope"),
                "--embed-cache",
                str(tmp_path / "cache"),
            ]
        )
        assert code == 2
