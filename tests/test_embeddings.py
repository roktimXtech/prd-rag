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
    assert v.shape[0] == len(section_chunks) == 16
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
