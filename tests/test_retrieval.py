"""Tests for similarity and retrieval (Epic 4).

Run with:  uv run pytest tests/test_retrieval.py -v
"""

import numpy as np
import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"


# ---------------------------------------------------------------------------
# Epic 4, Task 1: cosine similarity with numpy
# ---------------------------------------------------------------------------


@pytest.mark.e4task1
@pytest.mark.parametrize("a,b,expected", [
    ([1, 0], [1, 0], 1.0),            # same direction
    ([1, 0], [0, 1], 0.0),            # perpendicular: unrelated
    ([1, 0], [-1, 0], -1.0),          # opposite
    ([1, 0], [1, 1], 2 ** -0.5),      # 45 degrees: cos 45 = 0.7071
    ([1, 2, 3], [2, 4, 6], 1.0),      # same direction, different length
])
def test_cosine_known_values(a, b, expected):
    from src.similarity import cosine_similarity

    assert cosine_similarity(np.array(a), np.array(b)) == pytest.approx(expected, abs=1e-6)


@pytest.mark.e4task1
def test_cosine_ignores_length_only_direction_counts():
    from src.similarity import cosine_similarity

    a, b = np.array([0.3, -1.2, 2.0]), np.array([1.0, 0.5, -0.2])
    assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(7 * a, 0.01 * b), abs=1e-6)


@pytest.mark.e4task1
def test_cosine_equals_dot_product_for_unit_vectors():
    """The shortcut our normalised embeddings allow."""
    from src.similarity import cosine_similarity

    rng = np.random.default_rng(0)
    q = rng.normal(size=384)
    m = rng.normal(size=(10, 384))
    q, m = q / np.linalg.norm(q), m / np.linalg.norm(m, axis=1, keepdims=True)
    assert np.allclose(cosine_similarity(q, m), m @ q, atol=1e-5)


@pytest.mark.e4task1
def test_cosine_output_shapes_follow_inputs():
    from src.similarity import cosine_similarity

    rng = np.random.default_rng(1)
    v, q, m = rng.normal(size=8), rng.normal(size=(3, 8)), rng.normal(size=(5, 8))
    assert isinstance(cosine_similarity(v, v), float)
    assert cosine_similarity(v, m).shape == (5,)
    assert cosine_similarity(q, m).shape == (3, 5)
    assert cosine_similarity(m, v).shape == (5,)


@pytest.mark.e4task1
def test_cosine_matrix_matches_pairwise_scalar_results():
    from src.similarity import cosine_similarity

    rng = np.random.default_rng(2)
    q, m = rng.normal(size=(3, 6)), rng.normal(size=(4, 6))
    full = cosine_similarity(q, m)
    for i in range(3):
        for j in range(4):
            assert full[i, j] == pytest.approx(cosine_similarity(q[i], m[j]), abs=1e-6)


@pytest.mark.e4task1
def test_zero_vector_scores_zero_not_nan():
    from src.similarity import cosine_similarity

    assert cosine_similarity(np.zeros(4), np.array([1.0, 2, 3, 4])) == 0.0
    scores = cosine_similarity(np.array([1.0, 0, 0, 0]), np.array([[0.0, 0, 0, 0], [1, 0, 0, 0]]))
    assert not np.isnan(scores).any() and list(scores) == [0.0, 1.0]


@pytest.mark.e4task1
def test_cosine_stays_within_minus_one_and_one():
    from src.similarity import cosine_similarity

    rng = np.random.default_rng(3)
    m = rng.normal(size=(50, 384)).astype(np.float32)
    s = cosine_similarity(m, m)
    assert s.min() >= -1.0 and s.max() <= 1.0
    assert np.allclose(np.diag(s), 1.0, atol=1e-5)


@pytest.mark.e4task1
def test_dimension_mismatch_is_rejected():
    from src.similarity import cosine_similarity

    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity(np.ones(3), np.ones((2, 4)))


# ---------------------------------------------------------------------------
# Epic 4, Task 2: top-k retrieval
# ---------------------------------------------------------------------------


def _store(vectors, texts=None):
    """A tiny store with hand-made 3-D vectors, so expected rankings are obvious."""
    from src.chunking import make_chunk
    from src.vector_store import NumpyVectorStore

    vectors = np.asarray(vectors, dtype=np.float32)
    texts = texts or [f"chunk {i}" for i in range(len(vectors))]
    s = NumpyVectorStore(dim=vectors.shape[1])
    s.add([make_chunk("x.pdf", i, t, [1], ["S"]) for i, t in enumerate(texts)], vectors)
    return s


@pytest.mark.e4task2
def test_search_returns_best_first_with_cosine_scores():
    s = _store([[0, 1, 0], [1, 0, 0], [1, 1, 0]], ["north", "east", "north-east"])
    results = s.search(np.array([1.0, 0, 0]), k=3)
    assert [r["chunk"]["text"] for r in results] == ["east", "north-east", "north"]
    assert [round(r["score"], 4) for r in results] == [1.0, 0.7071, 0.0]
    assert all(isinstance(r["score"], float) for r in results)


@pytest.mark.e4task2
def test_search_returns_only_k_results():
    s = _store(np.eye(3))
    assert len(s.search(np.array([1.0, 0, 0]), k=2)) == 2


@pytest.mark.e4task2
def test_k_larger_than_store_returns_everything():
    s = _store(np.eye(3))
    assert len(s.search(np.array([1.0, 0, 0]), k=10)) == 3


@pytest.mark.e4task2
def test_empty_store_returns_no_results():
    from src.vector_store import NumpyVectorStore

    assert NumpyVectorStore(dim=3).search(np.array([1.0, 0, 0]), k=3) == []


@pytest.mark.e4task2
@pytest.mark.parametrize("k", [0, -1, 2.5, "3"])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="k must be"):
        _store(np.eye(3)).search(np.array([1.0, 0, 0]), k=k)


@pytest.mark.e4task2
def test_wrong_query_shape_is_rejected():
    s = _store(np.eye(3))
    with pytest.raises(ValueError, match="query must have shape"):
        s.search(np.array([1.0, 0]), k=1)
    with pytest.raises(ValueError, match="query must have shape"):
        s.search(np.ones((1, 3)), k=1)


@pytest.mark.e4task2
def test_ties_are_broken_by_document_order():
    s = _store([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]])
    ids = [r["chunk"]["chunk_id"] for r in s.search(np.array([1.0, 0, 0]), k=3)]
    assert [int(i.split(":")[1]) for i in ids] == [0, 2, 3]


@pytest.mark.e4task2
def test_ranking_uses_cosine_not_raw_dot_product():
    """A LONG vector pointing the wrong way wins on dot product, loses on cosine.
    This is the case the full formula protects against."""
    s = _store([[10, 10, 0], [1, 0.1, 0]], ["long, 45 degrees off", "short, nearly aligned"])
    q = np.array([1.0, 0, 0])
    assert (s.vectors @ q).argmax() == 0  # dot product picks the long one
    assert s.search(q, k=1)[0]["chunk"]["text"] == "short, nearly aligned"


@pytest.mark.e4task2
def test_search_does_not_modify_the_store():
    s = _store([[1, 2, 3], [3, 2, 1]])  # un-normalised on purpose
    before = s.vectors.copy()
    s.search(np.array([1.0, 1, 1]), k=2)
    assert np.array_equal(s.vectors, before)


# -- with the real model and the demo PRD --------------------------------------


@pytest.fixture(scope="module")
def demo_index(tmp_path_factory):
    from src.indexing import build_index

    return build_index(DEMO_PDF, cache_dir=tmp_path_factory.mktemp("index"))


def _top_sections(index, question, k=4):
    from src.retrieval import retrieve

    return [r["chunk"]["heading_path"][-1] for r in retrieve(index, question, k)]


@pytest.mark.e4task2
def test_retrieve_default_k_and_order(demo_index):
    from src.retrieval import DEFAULT_K, retrieve

    results = retrieve(demo_index, "What happens when a notification fails to send?")
    assert len(results) == DEFAULT_K
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.e4task2
@pytest.mark.parametrize("question,expected_first", [
    ("What happens when a notification fails to send?", "4.4 Delivery Tracking"),
    ("Which fields does a template have?", "5.3 Template"),
    ("What data is stored about a user?", "5.1 User"),
    ("What is the peak load requirement?", "6. Non-Functional Requirements"),
])
def test_demo_questions_rank_the_right_section_first(demo_index, question, expected_first):
    assert _top_sections(demo_index, question)[0] == expected_first


@pytest.mark.e4task2
def test_role_question_gets_the_permissions_table_in_top_k(demo_index):
    """The table answers it most directly; it ranks 2nd, so k must be > 1."""
    assert "3.1 Role Permissions" in _top_sections(demo_index, "Who can manage templates?")


@pytest.mark.e4task2
def test_retrieve_rejects_empty_question(demo_index):
    from src.retrieval import retrieve

    with pytest.raises(ValueError, match="empty"):
        retrieve(demo_index, "   ")


# -- main.py --ask --------------------------------------------------------------


def _ranks(out):
    """Rank numbers at the start of result lines ("  2. 0.427  ...")."""
    import re

    return [int(n) for n in re.findall(r"^  (\d+)\. -?\d\.\d{3}  ", out, re.M)]


@pytest.fixture
def run_main(tmp_path, monkeypatch, capsys):
    """Run main.main() with argv, indexing into a temp dir; returns (stdout, stderr)."""
    import main
    from src.indexing import build_index

    monkeypatch.setattr(main, "build_index", lambda pdf, **kw: build_index(pdf, cache_dir=tmp_path, **kw))

    def run(*argv):
        # These test retrieval output; since Epic 5 plain --ask calls the LLM.
        monkeypatch.setattr("sys.argv", ["main.py", DEMO_PDF, *argv, "--retrieval-only"])
        main.main()
        out = capsys.readouterr()
        return out.out, out.err

    return run


@pytest.mark.e4task2
def test_main_ask_prints_ranked_results(run_main):
    out, _ = run_main("--ask", "Who can manage templates?")
    assert out.startswith("Q: Who can manage templates?")
    assert _ranks(out) == [1, 2, 3, 4]
    assert "3. User Roles > 3.1 Role Permissions  [p1, demo_prd:" in out


@pytest.mark.e4task2
def test_main_ask_is_repeatable_and_respects_k(run_main):
    out, _ = run_main("--ask", "Q one about templates", "--ask", "Q two about users", "--k", "2")
    assert out.count("Q: ") == 2
    assert _ranks(out) == [1, 2, 1, 2]


@pytest.mark.e4task2
def test_main_ask_full_prints_whole_table(run_main):
    out, _ = run_main("--ask", "Which fields does a template have?", "--k", "1", "--full")
    assert "| version | Integer | Version number of this template |" in out


@pytest.mark.e4task2
@pytest.mark.parametrize("argv,msg", [
    (("--ask", "q", "--k", "0"), "--k must be at least 1"),
    (("--ask", "   "), "non-empty question"),
    (("--ask", "q", "--chunk-size", "100", "--overlap", "200"), "overlap must be in"),
])
def test_main_ask_bad_input_is_a_usage_error(run_main, capsys, argv, msg):
    with pytest.raises(SystemExit) as exc:
        run_main(*argv)
    assert exc.value.code == 2
    assert msg in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Epic 4, Task 3: retrieval evaluation set (regression guard)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def eval_results(demo_index):
    from src.evaluation import DEMO_CASES, evaluate

    return evaluate(demo_index, DEMO_CASES)


@pytest.mark.e4task3
@pytest.mark.parametrize("i", range(16))
def test_eval_case_reaches_required_rank(eval_results, i):
    r = eval_results[i]
    assert r.passed, f"{r.case.question!r}: answer at rank {r.rank}, need <= {r.case.max_rank}"


@pytest.mark.e4task3
def test_eval_set_size_matches_parametrize(eval_results):
    assert len(eval_results) == 16


@pytest.mark.e4task3
def test_eval_aggregate_quality(eval_results):
    from src.evaluation import hit_at, mrr

    assert hit_at(eval_results, 4) == 1.0
    assert mrr(eval_results) >= 0.9


@pytest.mark.e4task3
def test_metrics_on_hand_made_results():
    from src.evaluation import CaseResult, EvalCase, hit_at, mrr

    c = EvalCase("q", ("x",))
    rs = [CaseResult(c, 1, 0.5), CaseResult(c, 2, 0.4), CaseResult(c, None, 0.1), CaseResult(c, 4, 0.3)]
    assert hit_at(rs, 1) == 0.25 and hit_at(rs, 4) == 0.75
    assert mrr(rs) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
