"""Shared test helpers. pytest loads this file automatically."""

import pytest


def word(text, top, x0=72.0, size=10.0, bold=False):
    """A word dict shaped like pdfplumber's extract_words() output."""
    return {
        "text": text,
        "size": size,
        "fontname": "Helvetica-Bold" if bold else "Helvetica",
        "x0": x0,
        "x1": x0 + 5.0 * len(text),
        "top": top,
        "bottom": top + size,
    }


class FakeTable:
    def __init__(self, rows, bbox):
        self._rows = rows
        self.bbox = bbox

    def extract(self):
        return self._rows


class FakePage:
    height = 792.0

    def __init__(self, page_number, words=(), tables=()):
        self.page_number = page_number
        self._words = list(words)
        self._tables = list(tables)

    def extract_words(self, **kwargs):
        return self._words

    def find_tables(self):
        return self._tables


class FakePDF:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def fake_pdf(monkeypatch):
    """Make pdfplumber.open() return a hand-built document.

    Usage:  fake_pdf([FakePage(1, words=[word("hi", 100)]), FakePage(2)])
    The patch is undone automatically when the test ends.
    """
    import src.ingestion as ingestion

    def install(pages):
        monkeypatch.setattr(ingestion.pdfplumber, "open", lambda _path: FakePDF(pages))

    return install
