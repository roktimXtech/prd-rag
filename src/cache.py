"""Disk cache for extracted document blocks.

Parsing a PDF is the slowest part of ingestion and its output only changes
when the PDF (or the extraction code) changes, so we save the blocks as JSON
and reuse them until one of those two things changes.
"""

import hashlib
import json
import logging
import os
from pathlib import Path

from src.ingestion import DocumentBlock, extract_structured

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("data/processed")

# The content hash catches a changed PDF, but NOT changed extraction code:
# fix a heading bug and the PDF's hash is the same, so the old (buggy) blocks
# would keep being served. Bump this whenever ingestion output changes.
CACHE_VERSION = 3  # 2: heading blocks gained "level"; 3: bullet items are separate blocks


def file_sha256(path: str | Path) -> str:
    """Fingerprint of the file's bytes. Same bytes -> same hash, any edit -> new hash."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # Read in 1 MB pieces so a large PDF doesn't have to fit in memory at once.
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def cache_path_for(pdf_path: str | Path, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    """data/raw/demo_prd.pdf -> data/processed/demo_prd.json"""
    return Path(cache_dir) / f"{Path(pdf_path).stem}.json"


def load_or_extract(
    pdf_path: str | Path, cache_dir: str | Path = DEFAULT_CACHE_DIR
) -> list[DocumentBlock]:
    """Return the PDF's blocks from cache if still valid, otherwise extract and cache them."""
    cache_file = cache_path_for(pdf_path, cache_dir)
    sha = file_sha256(pdf_path)

    cached = _read_cache(cache_file)
    if cached is not None:
        if cached.get("sha256") == sha and cached.get("cache_version") == CACHE_VERSION:
            logger.info("Cache hit for %s", pdf_path)
            return cached["blocks"]
        logger.info("Cache stale for %s (PDF or extractor changed); re-extracting", pdf_path)

    blocks = extract_structured(str(pdf_path))
    _write_cache(cache_file, {
        "source": str(pdf_path),
        "sha256": sha,
        "cache_version": CACHE_VERSION,
        "blocks": blocks,
    })
    logger.info("Cached %d blocks to %s", len(blocks), cache_file)
    return blocks


def _read_cache(cache_file: Path) -> dict | None:
    """The cache's contents, or None if it's missing or unreadable.

    A corrupt cache is never fatal: it's only a copy of data we can rebuild.
    """
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        logger.warning("Ignoring unreadable cache %s: %s", cache_file, e)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("blocks"), list):
        logger.warning("Ignoring malformed cache %s", cache_file)
        return None
    return data


def _write_cache(cache_file: Path, data: dict) -> None:
    """Write atomically: to a temp file first, then rename over the real one.

    If the process dies mid-write, the old cache (or no cache) is left intact
    instead of a half-written JSON file. os.replace is atomic on one filesystem.
    """
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        # ensure_ascii=False keeps "—" readable instead of "—".
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, cache_file)
