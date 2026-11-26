"""Tests for the JSON block cache (Epic 1, Task 8).

Run with:  uv run pytest tests/test_cache.py -v
"""

import json

import pytest

DEMO_PDF = "./data/raw/demo_prd.pdf"

FAKE_BLOCKS = [
    {"text": "1. Overview", "type": "heading", "page": 1},
    {"text": "NotifyHub — a service", "type": "body", "page": 1},
]


@pytest.fixture
def fake_extract(monkeypatch):
    """Replace the real extractor with a counter, so we can see when it runs."""
    import src.cache as cache

    calls = []

    def extract(path):
        calls.append(path)
        return FAKE_BLOCKS

    monkeypatch.setattr(cache, "extract_structured", extract)
    return calls


@pytest.fixture
def pdf(tmp_path):
    """Any bytes will do: with the fake extractor, only the hash matters."""
    path = tmp_path / "spec.pdf"
    path.write_bytes(b"%PDF-1.4 version one")
    return path


@pytest.mark.task8
def test_file_sha256_is_stable_and_content_sensitive(tmp_path):
    from src.cache import file_sha256

    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    assert file_sha256(a) == file_sha256(b)
    assert len(file_sha256(a)) == 64
    b.write_bytes(b"same!")
    assert file_sha256(a) != file_sha256(b)


@pytest.mark.task8
def test_cache_path_uses_the_pdf_name(tmp_path):
    from src.cache import cache_path_for

    assert cache_path_for("data/raw/demo_prd.pdf", tmp_path) == tmp_path / "demo_prd.json"


@pytest.mark.task8
def test_first_call_extracts_and_writes_cache(fake_extract, pdf, tmp_path):
    from src.cache import CACHE_VERSION, file_sha256, load_or_extract

    cache_dir = tmp_path / "processed" / "nested"  # does not exist yet
    assert load_or_extract(pdf, cache_dir) == FAKE_BLOCKS
    assert len(fake_extract) == 1

    saved = json.loads((cache_dir / "spec.json").read_text(encoding="utf-8"))
    assert saved["sha256"] == file_sha256(pdf)
    assert saved["cache_version"] == CACHE_VERSION
    assert saved["blocks"] == FAKE_BLOCKS


@pytest.mark.task8
def test_second_call_is_served_from_cache(fake_extract, pdf, tmp_path):
    from src.cache import load_or_extract

    load_or_extract(pdf, tmp_path)
    assert load_or_extract(pdf, tmp_path) == FAKE_BLOCKS
    assert len(fake_extract) == 1, "extractor ran again on an unchanged PDF"


@pytest.mark.task8
def test_changed_pdf_content_invalidates_cache(fake_extract, pdf, tmp_path):
    from src.cache import load_or_extract

    load_or_extract(pdf, tmp_path)
    pdf.write_bytes(b"%PDF-1.4 version two")
    load_or_extract(pdf, tmp_path)
    assert len(fake_extract) == 2


@pytest.mark.task8
def test_touching_the_file_without_changing_it_keeps_cache(fake_extract, pdf, tmp_path):
    """Why a hash and not mtime: re-saving or copying a file shouldn't force a rebuild."""
    import os

    from src.cache import load_or_extract

    load_or_extract(pdf, tmp_path)
    os.utime(pdf, (0, 10**9))  # change modification time only
    load_or_extract(pdf, tmp_path)
    assert len(fake_extract) == 1


@pytest.mark.task8
def test_cache_version_bump_invalidates_cache(fake_extract, pdf, tmp_path, monkeypatch):
    import src.cache as cache

    cache.load_or_extract(pdf, tmp_path)
    monkeypatch.setattr(cache, "CACHE_VERSION", cache.CACHE_VERSION + 1)
    cache.load_or_extract(pdf, tmp_path)
    assert len(fake_extract) == 2


@pytest.mark.task8
@pytest.mark.parametrize("contents", ["{not json", '["a list"]', '{"sha256": "x"}', ""])
def test_corrupt_cache_is_rebuilt_with_a_warning(fake_extract, pdf, tmp_path, caplog, contents):
    from src.cache import load_or_extract

    (tmp_path / "spec.json").write_text(contents, encoding="utf-8")
    assert load_or_extract(pdf, tmp_path) == FAKE_BLOCKS
    assert len(fake_extract) == 1
    assert any(r.levelname == "WARNING" for r in caplog.records)
    # ...and the broken file was replaced with a good one.
    assert json.loads((tmp_path / "spec.json").read_text(encoding="utf-8"))["blocks"] == FAKE_BLOCKS


@pytest.mark.task8
def test_no_temp_file_is_left_behind(fake_extract, pdf, tmp_path):
    from src.cache import load_or_extract

    load_or_extract(pdf, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spec.json", "spec.pdf"]


@pytest.mark.task8
def test_non_ascii_text_is_stored_readably(fake_extract, pdf, tmp_path):
    from src.cache import load_or_extract

    load_or_extract(pdf, tmp_path)
    assert "NotifyHub — a service" in (tmp_path / "spec.json").read_text(encoding="utf-8")


@pytest.mark.task8
def test_real_demo_round_trip_matches_fresh_extraction(tmp_path):
    """The JSON round trip must not lose or change anything (incl. table rows)."""
    from src.cache import load_or_extract
    from src.ingestion import extract_structured

    fresh = extract_structured(DEMO_PDF)
    assert load_or_extract(DEMO_PDF, tmp_path) == fresh  # miss: extracted
    assert load_or_extract(DEMO_PDF, tmp_path) == fresh  # hit: read from JSON
