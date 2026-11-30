"""Tests for embeddings (Epic 3).

These load the real model (a few seconds; ~90 MB download on the very first run).
Run with:  uv run pytest tests/test_embeddings.py -v
"""

import numpy as np
import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"


@pytest.fixture(scope="module")
def section_chunks():
    from src.chunking import heading_aware_chunks
    from src.ingestion import extract_structured

    return heading_aware_chunks(extract_structured(DEMO_PDF), DEMO_PDF)


# ---------------------------------------------------------------------------
# Epic 3, Task 1: embedding function with a local model
# ---------------------------------------------------------------------------


@pytest.mark.e3task1
def test_model_is_loaded_once_and_reused():
    from src.embeddings import get_model

    assert get_model() is get_model()


@pytest.mark.e3task1
def test_model_dimension_and_limit_match_constants():
    from src.embeddings import EMBEDDING_DIM, get_model, max_tokens

    assert get_model().get_embedding_dimension() == EMBEDDING_DIM
    assert max_tokens() == 256


@pytest.mark.e3task1
def test_embed_texts_shape_and_dtype():
    from src.embeddings import EMBEDDING_DIM, embed_texts

    v = embed_texts(["one", "two", "three"])
    assert v.shape == (3, EMBEDDING_DIM)
    assert v.dtype == np.float32


@pytest.mark.e3task1
def test_empty_input_gives_empty_matrix_without_loading_anything():
    from src.embeddings import EMBEDDING_DIM, embed_texts

    v = embed_texts([])
    assert v.shape == (0, EMBEDDING_DIM)


@pytest.mark.e3task1
def test_vectors_are_unit_length():
    """Normalised, so cosine similarity == dot product in Epic 4."""
    from src.embeddings import embed_texts

    v = embed_texts(["short", "a much longer sentence about notification delivery"])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


@pytest.mark.e3task1
def test_similar_meaning_scores_higher_than_unrelated():
    from src.embeddings import embed_texts

    q, related, unrelated = embed_texts([
        "How are notifications delivered to users?",
        "Notifications are sent to end users by email, SMS, or push.",
        "The recipe needs two cups of flour and an egg.",
    ])
    assert q @ related > q @ unrelated + 0.2


@pytest.mark.e3task1
def test_count_tokens_includes_special_tokens():
    from src.embeddings import count_tokens

    assert count_tokens("") == 2  # [CLS] and [SEP] only
    assert count_tokens("hello") == 3


@pytest.mark.e3task1
def test_overlong_text_logs_truncation_warning(caplog):
    from src.embeddings import embed_texts

    embed_texts(["notification " * 400])
    assert any("only the first 256" in r.getMessage() for r in caplog.records)


@pytest.mark.e3task1
def test_demo_chunks_fit_the_model_by_real_token_count(section_chunks):
    """Replaces Epic 2's 3-chars-per-token estimate with the real tokenizer."""
    from src.chunking import embedding_text
    from src.embeddings import count_tokens, max_tokens

    worst = max(count_tokens(embedding_text(c)) for c in section_chunks)
    assert worst <= max_tokens(), f"longest chunk is {worst} tokens"


@pytest.mark.e3task1
def test_demo_chunks_embed_without_truncation_warnings(section_chunks, caplog):
    from src.chunking import embedding_text
    from src.embeddings import embed_texts

    v = embed_texts([embedding_text(c) for c in section_chunks])
    assert v.shape[0] == len(section_chunks) == 22
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


# ---------------------------------------------------------------------------
# Epic 3, Task 2: embed chunks and store vectors with metadata
# ---------------------------------------------------------------------------


def _chunk(i, text=None):
    from src.chunking import make_chunk

    return make_chunk("x.pdf", i, text or f"chunk {i}", [1], ["S"])


def _unit_vectors(n, dim=384, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.e3task2
def test_new_store_is_empty_with_the_model_dimension():
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    assert len(s) == 0 and s.vectors.shape == (0, 384)


@pytest.mark.e3task2
def test_add_keeps_chunks_and_rows_aligned_across_calls():
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    v = _unit_vectors(5)
    s.add([_chunk(0), _chunk(1)], v[:2])
    s.add([_chunk(2), _chunk(3), _chunk(4)], v[2:])
    assert len(s) == 5 and s.vectors.shape == (5, 384)
    assert [c["chunk_id"] for c in s.chunks] == [_chunk(i)["chunk_id"] for i in range(5)]
    assert np.array_equal(s.vectors, v)


@pytest.mark.e3task2
@pytest.mark.parametrize("chunks,vectors,msg", [
    ([_chunk(0)], np.zeros((1, 10), np.float32), "shape"),          # wrong dimension
    ([_chunk(0)], np.zeros(384, np.float32), "shape"),               # 1-D, not a matrix
    ([_chunk(0), _chunk(1)], _unit_vectors(1), "chunks but"),        # count mismatch
    ([_chunk(0)], np.full((1, 384), np.nan, np.float32), "NaN"),     # broken vector
    ([_chunk(0), _chunk(0)], _unit_vectors(2), "duplicate"),         # same id twice
])
def test_invalid_add_raises_and_leaves_store_unchanged(chunks, vectors, msg):
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    s.add([_chunk(9)], _unit_vectors(1))
    with pytest.raises(ValueError, match=msg):
        s.add(chunks, vectors)
    assert len(s) == 1 and s.vectors.shape == (1, 384)


@pytest.mark.e3task2
def test_adding_an_id_already_in_the_store_is_rejected():
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    s.add([_chunk(0)], _unit_vectors(1))
    with pytest.raises(ValueError, match="duplicate"):
        s.add([_chunk(0)], _unit_vectors(1, seed=1))


@pytest.mark.e3task2
def test_search_is_implemented_since_epic_4():
    """Was a NotImplementedError stub in Epic 3; detailed tests in test_retrieval.py."""
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    v = _unit_vectors(2)
    s.add([_chunk(0), _chunk(1)], v)
    assert s.search(v[1], k=1)[0]["chunk"]["chunk_id"] == _chunk(1)["chunk_id"]


@pytest.mark.e3task2
def test_save_load_round_trip_is_exact(tmp_path):
    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    s.add([_chunk(0, "NotifyHub — ünïcode"), _chunk(1)], _unit_vectors(2))
    s.save(tmp_path, "doc", meta={"model": "m", "fingerprint": "abc"})

    loaded, meta = NumpyVectorStore.load(tmp_path, "doc")
    assert loaded.chunks == s.chunks
    assert np.array_equal(loaded.vectors, s.vectors) and loaded.vectors.dtype == np.float32
    assert meta == {"model": "m", "fingerprint": "abc", "dim": 384, "count": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["doc.chunks.json", "doc.vectors.npy"]


@pytest.mark.e3task2
def test_load_missing_returns_none(tmp_path):
    from src.vector_store import NumpyVectorStore

    assert NumpyVectorStore.load(tmp_path, "nope") is None


@pytest.mark.e3task2
@pytest.mark.parametrize("damage", ["bad_json", "bad_npy", "row_mismatch", "count_mismatch"])
def test_load_rejects_damaged_or_misaligned_files(tmp_path, damage):
    import json

    from src.vector_store import NumpyVectorStore

    s = NumpyVectorStore()
    s.add([_chunk(0), _chunk(1)], _unit_vectors(2))
    s.save(tmp_path, "doc")
    chunks_file, vectors_file = tmp_path / "doc.chunks.json", tmp_path / "doc.vectors.npy"

    if damage == "bad_json":
        chunks_file.write_text("{oops", encoding="utf-8")
    elif damage == "bad_npy":
        vectors_file.write_bytes(b"not numpy")
    elif damage == "row_mismatch":  # vectors file from a different save
        np.save(vectors_file, _unit_vectors(3))
    else:  # meta count disagrees with what's there
        data = json.loads(chunks_file.read_text(encoding="utf-8"))
        data["meta"]["count"] = 99
        chunks_file.write_text(json.dumps(data), encoding="utf-8")

    assert NumpyVectorStore.load(tmp_path, "doc") is None


# -- build_index: pipeline + caching (fake embedder: fast, and counts calls) --


@pytest.fixture
def fake_embed(monkeypatch):
    import src.indexing as indexing

    calls = []

    def embed(texts):
        calls.append(list(texts))
        # deterministic per text, unit length, right shape
        return np.stack([_unit_vectors(1, seed=abs(hash(t)) % 2**32)[0] for t in texts])

    monkeypatch.setattr(indexing, "embed_texts", embed)
    return calls


@pytest.mark.e3task2
def test_build_index_embeds_every_chunk_with_its_heading_header(fake_embed, tmp_path):
    from src.chunking import embedding_text
    from src.indexing import build_index

    store = build_index(DEMO_PDF, cache_dir=tmp_path)
    assert len(store) == 22 and store.vectors.shape == (22, 384)
    (texts,) = fake_embed
    assert texts == [embedding_text(c) for c in store.chunks]
    sending = next(t for t in texts if "POST /notifications" in t)  # by content, not position
    assert sending.startswith("4. Functional Requirements > 4.1 Notification Sending\n\n")


@pytest.mark.e3task2
def test_build_index_reuses_saved_index(fake_embed, tmp_path):
    from src.indexing import build_index

    first = build_index(DEMO_PDF, cache_dir=tmp_path)
    second = build_index(DEMO_PDF, cache_dir=tmp_path)
    assert len(fake_embed) == 1, "re-embedded although nothing changed"
    assert second.chunks == first.chunks and np.array_equal(second.vectors, first.vectors)


@pytest.mark.e3task2
def test_changing_chunk_settings_rebuilds_index(fake_embed, tmp_path):
    from src.chunking import fixed_size_chunks
    from src.indexing import build_index

    build_index(DEMO_PDF, cache_dir=tmp_path)
    assert len(build_index(DEMO_PDF, cache_dir=tmp_path, chunker=fixed_size_chunks)) == 9
    build_index(DEMO_PDF, cache_dir=tmp_path, chunker=fixed_size_chunks, chunk_size=300, overlap=50)
    assert len(fake_embed) == 3


@pytest.mark.e3task2
def test_changing_the_model_rebuilds_index(fake_embed, tmp_path, monkeypatch):
    import src.indexing as indexing

    indexing.build_index(DEMO_PDF, cache_dir=tmp_path)
    monkeypatch.setattr(indexing, "MODEL_NAME", "some/other-model")
    indexing.build_index(DEMO_PDF, cache_dir=tmp_path)
    assert len(fake_embed) == 2


@pytest.mark.e3task2
def test_saved_meta_records_how_the_index_was_built(fake_embed, tmp_path):
    from src.embeddings import MODEL_NAME
    from src.indexing import build_index
    from src.vector_store import NumpyVectorStore

    build_index(DEMO_PDF, cache_dir=tmp_path)
    _, meta = NumpyVectorStore.load(tmp_path, "demo_prd")
    assert meta["model"] == MODEL_NAME
    assert meta["chunker"] == "heading_aware_chunks"
    assert (meta["chunk_size"], meta["overlap"], meta["count"], meta["dim"]) == (600, 100, 22, 384)
    assert len(meta["fingerprint"]) == 64


@pytest.mark.e3task2
def test_fingerprint_covers_text_and_metadata():
    from src.indexing import index_fingerprint

    a, b = _chunk(0, "same"), _chunk(0, "same")
    b["pages"] = [2]  # same embedded text, different citation metadata
    assert index_fingerprint(["t"], [a]) == index_fingerprint(["t"], [_chunk(0, "same")])
    assert index_fingerprint(["t"], [a]) != index_fingerprint(["t"], [b])
    assert index_fingerprint(["t"], [a]) != index_fingerprint(["u"], [a])


@pytest.mark.e3task2
def test_real_index_round_trip_with_the_real_model(tmp_path):
    """End to end with real embeddings: saved vectors reload identically."""
    from src.embeddings import embed_texts
    from src.indexing import build_index

    store = build_index(DEMO_PDF, cache_dir=tmp_path)
    reloaded = build_index(DEMO_PDF, cache_dir=tmp_path)
    assert np.array_equal(store.vectors, reloaded.vectors)
    assert np.allclose(np.linalg.norm(store.vectors, axis=1), 1.0, atol=1e-5)
    # row i really is chunk i: re-embedding chunk 5 reproduces row 5
    from src.chunking import embedding_text

    assert np.allclose(embed_texts([embedding_text(store.chunks[5])])[0], store.vectors[5], atol=1e-5)


# ---------------------------------------------------------------------------
# Epic 3, Task 3: embed a single query with the same function
# ---------------------------------------------------------------------------

QUERY = "What happens when a notification fails to send?"


@pytest.mark.e3task3
def test_embed_query_returns_one_unit_vector():
    from src.embeddings import EMBEDDING_DIM, embed_query

    q = embed_query(QUERY)
    assert q.shape == (EMBEDDING_DIM,) and q.dtype == np.float32
    assert abs(np.linalg.norm(q) - 1.0) < 1e-5


@pytest.mark.e3task3
def test_embed_query_matches_embed_texts_exactly():
    """Same path as chunks: no prefix, no different normalisation."""
    from src.embeddings import embed_query, embed_texts

    assert np.array_equal(embed_query(QUERY), embed_texts([QUERY])[0])


@pytest.mark.e3task3
def test_query_surrounding_whitespace_is_ignored():
    from src.embeddings import embed_query

    assert np.array_equal(embed_query(f"  {QUERY}\n"), embed_query(QUERY))


@pytest.mark.e3task3
@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(bad):
    from src.embeddings import embed_query

    with pytest.raises(ValueError, match="empty"):
        embed_query(bad)


@pytest.mark.e3task3
def test_query_vector_fits_the_stored_index(tmp_path):
    from src.embeddings import embed_query
    from src.indexing import build_index

    store = build_index(DEMO_PDF, cache_dir=tmp_path)
    scores = store.vectors @ embed_query(QUERY)  # (22, 384) @ (384,) -> 22 scores
    assert scores.shape == (len(store),)
    assert np.all((scores >= -1.0001) & (scores <= 1.0001))  # cosine range


# ---------------------------------------------------------------------------
# Epic 3, Task 4: sanity checks
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("index"))


@pytest.mark.e3task4
def test_identical_text_gives_identical_vector():
    from src.embeddings import embed_texts

    a, b = embed_texts([QUERY]), embed_texts([QUERY])
    assert np.array_equal(a, b)  # deterministic: bit-for-bit


@pytest.mark.e3task4
def test_batching_does_not_change_vectors_meaningfully():
    """Padding in a batch shifts float rounding (~1e-7) but not the meaning."""
    from src.embeddings import embed_texts

    alone = embed_texts([QUERY])[0]
    batched = embed_texts([QUERY, "a much longer sentence " * 10])[0]
    assert np.allclose(alone, batched, atol=1e-5)


@pytest.mark.e3task4
def test_different_texts_give_different_vectors():
    from src.embeddings import embed_texts

    a, b = embed_texts(["retry failed notifications", "create a template"])
    assert not np.allclose(a, b, atol=1e-3)


@pytest.mark.e3task4
def test_vector_has_spread_not_a_degenerate_constant():
    """Catches a broken model/pipeline returning zeros or one repeated value."""
    from src.embeddings import embed_query

    q = embed_query(QUERY)
    assert np.count_nonzero(q) > 300 and q.std() > 0.01


@pytest.mark.e3task4
def test_paraphrase_scores_higher_than_unrelated():
    from src.embeddings import embed_query

    q = embed_query("How many times is a failed notification retried?")
    para = embed_query("What is the retry limit for notifications that fail?")
    unrelated = embed_query("Which roles can manage templates?")
    assert q @ para > q @ unrelated


@pytest.mark.e3task4
def test_every_chunk_retrieves_itself(demo_index):
    """Self-retrieval: embedding a chunk's own text as a query must score
    highest against that chunk's row. Proves the query path matches the
    indexing path AND that row i really is chunk i in the stored index."""
    from src.chunking import embedding_text
    from src.embeddings import embed_query

    for i, chunk in enumerate(demo_index.chunks):
        scores = demo_index.vectors @ embed_query(embedding_text(chunk))
        assert scores.argmax() == i, f"{chunk['chunk_id']} best match was row {scores.argmax()}"
        assert scores[i] > 0.999


@pytest.mark.e3task4
def test_demo_failure_question_finds_delivery_tracking(demo_index):
    """A preview of Epic 4: the right section ranks first on a real question."""
    from src.embeddings import embed_query

    scores = demo_index.vectors @ embed_query(QUERY)
    assert demo_index.chunks[scores.argmax()]["heading_path"][-1] == "4.4 Delivery Tracking"
