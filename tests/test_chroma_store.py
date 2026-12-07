"""Tests for the ChromaDB vector store (Epic 4 stretch).

The key property: ChromaVectorStore is a drop-in for NumpyVectorStore - same
validation, same ranking, same scores, same chunks back out.
Run with:  uv run pytest tests/test_chroma_store.py -v
"""

import numpy as np
import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"


def _chunk(i, text=None, path=("S",), pages=(1,)):
    from src.chunking import make_chunk

    return make_chunk("x.pdf", i, text or f"chunk {i}", list(pages), list(path))


def _unit_vectors(n, dim=384, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def client(tmp_path):
    from src.chroma_store import open_client

    return open_client(tmp_path / "chroma")


@pytest.fixture
def make_store(client):
    """Fresh collection per call: make_store(dim=3)."""
    from src.chroma_store import ChromaVectorStore

    counter = iter(range(1000))

    def make(dim=384):
        return ChromaVectorStore.create(client, f"test_{next(counter):03d}", dim=dim)

    return make


def _pair(chunks, vectors, dim=384, make_store=None):
    """The same data loaded into both stores."""
    from src.vector_store import NumpyVectorStore

    n = NumpyVectorStore(dim=dim)
    n.add(chunks, vectors)
    c = make_store(dim)
    c.add(chunks, vectors)
    return n, c


# ---------------------------------------------------------------------------
# Record mapping: Chunk <-> Chroma metadata
# ---------------------------------------------------------------------------


@pytest.mark.e4task4
@pytest.mark.parametrize("path,pages", [(["5. Data", "5.1 User"], [3]), ([], [1]), (["A"], [3, 4])])
def test_chunk_survives_the_metadata_round_trip(path, pages):
    from src.chroma_store import chunk_from_record, chunk_to_metadata

    c = _chunk(7, "text — ünïcode", path, pages)
    meta = chunk_to_metadata(c, position=7)
    assert chunk_from_record(c["chunk_id"], c["text"], meta) == c


@pytest.mark.e4task4
def test_empty_heading_path_is_stored_as_a_missing_key():
    """Chroma rejects empty list values, so [] must not be sent."""
    from src.chroma_store import chunk_to_metadata

    assert "heading_path" not in chunk_to_metadata(_chunk(0, path=[]), 0)


# ---------------------------------------------------------------------------
# Store behaviour
# ---------------------------------------------------------------------------


@pytest.mark.e4task4
def test_collection_uses_cosine_not_the_default_l2(make_store):
    s = make_store(dim=3)
    assert s.collection.configuration["hnsw"]["space"] == "cosine"


@pytest.mark.e4task4
def test_add_then_len_and_chunks_come_back_intact(make_store):
    s = make_store()
    chunks = [_chunk(0, path=[]), _chunk(1, path=["A", "B"], pages=[2, 3])]
    s.add(chunks, _unit_vectors(2))
    assert len(s) == 2
    got = {r["chunk"]["chunk_id"]: r["chunk"] for r in s.search(_unit_vectors(1, seed=5)[0], k=2)}
    assert got == {c["chunk_id"]: c for c in chunks}


@pytest.mark.e4task4
def test_ranking_and_scores_match_numpy(make_store):
    chunks = [_chunk(i) for i in range(30)]
    n, c = _pair(chunks, _unit_vectors(30), make_store=make_store)
    for seed in range(5):
        q = _unit_vectors(1, seed=100 + seed)[0]
        rn, rc = n.search(q, k=5), c.search(q, k=5)
        assert [r["chunk"]["chunk_id"] for r in rc] == [r["chunk"]["chunk_id"] for r in rn]
        assert np.allclose([r["score"] for r in rc], [r["score"] for r in rn], atol=1e-5)


@pytest.mark.e4task4
def test_scores_are_similarities_not_distances(make_store):
    """Chroma returns distance (0 = identical); we must hand back 1 - distance."""
    s = make_store(dim=3)
    s.add([_chunk(0), _chunk(1)], np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
    best, other = s.search(np.array([1.0, 0, 0]), k=2)
    assert best["score"] == pytest.approx(1.0, abs=1e-5)
    assert other["score"] == pytest.approx(0.0, abs=1e-5)


@pytest.mark.e4task4
def test_unnormalised_vectors_rank_by_direction(make_store):
    """Same trap as the numpy test: a long vector 45 degrees off must lose."""
    s = make_store(dim=3)
    s.add([_chunk(0, "long, 45 degrees off"), _chunk(1, "short, nearly aligned")],
          np.array([[10, 10, 0], [1, 0.1, 0]], dtype=np.float32))
    assert s.search(np.array([1.0, 0, 0]), k=1)[0]["chunk"]["text"] == "short, nearly aligned"


@pytest.mark.e4task4
def test_ties_are_broken_by_document_order(make_store):
    s = make_store(dim=3)
    s.add([_chunk(i) for i in range(4)],
          np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32))
    ids = [r["chunk"]["chunk_id"] for r in s.search(np.array([1.0, 0, 0]), k=3)]
    assert [int(i.split(":")[1]) for i in ids] == [0, 2, 3]


@pytest.mark.e4task4
def test_k_larger_than_collection_and_empty_collection(make_store):
    s = make_store(dim=3)
    assert s.search(np.array([1.0, 0, 0]), k=3) == []
    s.add([_chunk(0)], np.array([[1, 0, 0]], dtype=np.float32))
    assert len(s.search(np.array([1.0, 0, 0]), k=10)) == 1


@pytest.mark.e4task4
@pytest.mark.parametrize("chunks,vectors,msg", [
    ([_chunk(0)], np.zeros((1, 10), np.float32), "shape"),
    ([_chunk(0), _chunk(1)], _unit_vectors(1), "chunks but"),
    ([_chunk(0)], np.full((1, 384), np.nan, np.float32), "NaN"),
    ([_chunk(0), _chunk(0)], _unit_vectors(2), "duplicate"),
    ([_chunk(9)], _unit_vectors(1), "duplicate"),  # already in the collection
])
def test_invalid_add_is_rejected_like_numpy_and_changes_nothing(make_store, chunks, vectors, msg):
    s = make_store()
    s.add([_chunk(9)], _unit_vectors(1))
    with pytest.raises(ValueError, match=msg):
        s.add(chunks, vectors)
    assert len(s) == 1


@pytest.mark.e4task4
@pytest.mark.parametrize("k", [0, -1, 2.5, True])
def test_invalid_k_is_rejected(make_store, k):
    s = make_store(dim=3)
    with pytest.raises(ValueError, match="k must be"):
        s.search(np.array([1.0, 0, 0]), k=k)


@pytest.mark.e4task4
def test_data_persists_across_clients(tmp_path):
    """The point of a database: close it, reopen it, the data is still there."""
    from src.chroma_store import ChromaVectorStore, open_client

    path = tmp_path / "db"
    v = _unit_vectors(3)
    s = ChromaVectorStore.create(open_client(path), "persist")
    s.add([_chunk(i) for i in range(3)], v)
    del s

    reopened = ChromaVectorStore(open_client(path).get_collection("persist"))
    assert len(reopened) == 3
    assert reopened.search(v[2], k=1)[0]["chunk"]["chunk_id"] == _chunk(2)["chunk_id"]


# ---------------------------------------------------------------------------
# build_chroma_index + parity with numpy on the demo PRD
# ---------------------------------------------------------------------------


@pytest.mark.e4task4
@pytest.mark.parametrize("stem,expected", [
    ("demo_prd", "demo_prd"), ("My PRD (v2)!", "My_PRD_v2"), ("a", "a00"), ("!!!", "doc"),
])
def test_collection_name_is_valid_for_chroma(stem, expected):
    from src.indexing import collection_name

    assert collection_name(stem) == expected


@pytest.fixture(scope="module")
def indexes(tmp_path_factory):
    from src.indexing import build_chroma_index, build_index

    cache = tmp_path_factory.mktemp("cache")
    return build_index(DEMO_PDF, cache_dir=cache), build_chroma_index(DEMO_PDF, cache_dir=cache), cache


@pytest.mark.e4task4
def test_chroma_index_holds_the_same_chunks_and_fingerprint(indexes):
    numpy_store, chroma_store, _ = indexes
    assert len(chroma_store) == len(numpy_store) == 22
    assert len(chroma_store.metadata["fingerprint"]) == 64


@pytest.mark.e4task4
def test_chroma_index_is_reused_when_fresh_and_rebuilt_when_stale(indexes):
    from src.chunking import fixed_size_chunks
    from src.indexing import build_chroma_index

    _, first, cache = indexes
    again = build_chroma_index(DEMO_PDF, cache_dir=cache)
    assert again.collection.id == first.collection.id  # same collection, not rebuilt

    other = build_chroma_index(DEMO_PDF, cache_dir=cache, chunker=fixed_size_chunks)
    assert other.collection.id != first.collection.id and len(other) == 9
    back = build_chroma_index(DEMO_PDF, cache_dir=cache)  # restore for other tests
    assert len(back) == 22


@pytest.mark.e4task4
def test_eval_set_gives_identical_results_on_both_stores(indexes):
    """The swap is verified by the eval set, not by eye."""
    from src.evaluation import DEMO_CASES, evaluate, mrr

    numpy_store, _, cache = indexes
    from src.indexing import build_chroma_index

    chroma_store = build_chroma_index(DEMO_PDF, cache_dir=cache)
    rn, rc = evaluate(numpy_store, DEMO_CASES), evaluate(chroma_store, DEMO_CASES)
    assert [r.rank for r in rc] == [r.rank for r in rn]
    assert np.allclose([r.top_score for r in rc], [r.top_score for r in rn], atol=1e-5)
    assert mrr(rc) == mrr(rn)


@pytest.mark.e4task4
def test_main_ask_with_chroma_store(tmp_path, monkeypatch, capsys):
    import main
    from src.indexing import build_chroma_index

    monkeypatch.setitem(main.STORES, "chroma", lambda pdf, **kw: build_chroma_index(pdf, cache_dir=tmp_path, **kw))
    monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, "--store", "chroma", "--ask", "Is personal data protected?", "--k", "1", "--retrieval-only"])
    main.main()
    out = capsys.readouterr().out
    assert "  1. 0.495  6. Non-Functional Requirements" in out
