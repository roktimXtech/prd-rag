"""Indexing: PDF -> blocks -> chunks -> embeddings -> vector store, cached on disk.

Embedding is the slow step (model load + encoding), so the finished store is
saved next to the block cache and reused until something that would change
the vectors changes.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import Callable

from src.cache import DEFAULT_CACHE_DIR, load_or_extract
from src.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, Chunk, embedding_text, heading_aware_chunks
from src.embeddings import MODEL_NAME, embed_texts
from src.vector_store import NumpyVectorStore

logger = logging.getLogger(__name__)

Chunker = Callable[..., list[Chunk]]


def build_index(
    pdf_path: str | Path,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    chunker: Chunker = heading_aware_chunks,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> NumpyVectorStore:
    """Return a vector store for the PDF, reusing the saved one if still valid.

    Chunking is cheap (blocks come from the JSON cache), so we always re-chunk
    and compare a fingerprint of what WOULD be embedded with the one saved
    alongside the vectors. Only on a mismatch do we pay for embedding.
    """
    blocks = load_or_extract(pdf_path, cache_dir)
    chunks = chunker(blocks, str(pdf_path), chunk_size, overlap)
    texts = [embedding_text(c) for c in chunks]
    fingerprint = index_fingerprint(texts, chunks)
    name = Path(pdf_path).stem

    loaded = NumpyVectorStore.load(cache_dir, name)
    if loaded is not None:
        store, meta = loaded
        if meta.get("fingerprint") == fingerprint:
            logger.info("Index cache hit for %s (%d chunks)", pdf_path, len(store))
            return store
        logger.info("Index stale for %s; re-embedding", pdf_path)

    store = NumpyVectorStore()
    store.add(chunks, embed_texts(texts))
    store.save(cache_dir, name, meta={
        "source": str(pdf_path),
        "model": MODEL_NAME,
        "chunker": getattr(chunker, "__name__", str(chunker)),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "fingerprint": fingerprint,
    })
    logger.info("Embedded and saved %d chunks for %s", len(store), pdf_path)
    return store


def index_fingerprint(texts: list[str], chunks: list[Chunk]) -> str:
    """Hash of everything the saved vectors depend on.

    - The model name: a different model gives different (incompatible) vectors.
    - The exact text embedded per chunk (heading path + content), so a changed
      chunker, chunk size or heading fix all invalidate the index.
    - The chunk metadata, so stored citations (pages, ids) can't go stale even
      when the embedded text is identical.
    The PDF itself is covered indirectly: a changed PDF changes the chunks.
    """
    h = hashlib.sha256(MODEL_NAME.encode("utf-8"))
    for text, chunk in zip(texts, chunks, strict=True):
        h.update(b"\x00" + text.encode("utf-8"))
        h.update(b"\x01" + repr(sorted(chunk.items())).encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# ChromaDB index (Epic 4 stretch): same chunks and vectors, in a vector DB
# ---------------------------------------------------------------------------


def build_chroma_index(
    pdf_path: str | Path,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    chroma_dir: str | Path | None = None,
    chunker: Chunker = heading_aware_chunks,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
):
    """Return a ChromaVectorStore for the PDF, rebuilt only when stale.

    The vectors come from build_index() (cached numpy embeddings), so:
      - nothing is embedded twice, and
      - both stores hold IDENTICAL vectors, so any difference in retrieval is
        down to the store itself - exactly what the evaluation set checks.
    Freshness uses the same fingerprint as the numpy index, kept in the
    collection's own metadata.
    """
    from src.chroma_store import ChromaVectorStore, open_client  # chromadb is heavy: import on use

    source = build_index(pdf_path, cache_dir, chunker, chunk_size, overlap)
    fingerprint = index_fingerprint([embedding_text(c) for c in source.chunks], source.chunks)
    name = collection_name(Path(pdf_path).stem)
    client = open_client(chroma_dir or Path(cache_dir) / "chroma")

    if name in [c.name for c in client.list_collections()]:
        existing = ChromaVectorStore(client.get_collection(name))
        if existing.metadata.get("fingerprint") == fingerprint and len(existing) == len(source):
            logger.info("Chroma collection %r up to date (%d chunks)", name, len(existing))
            return existing
        logger.info("Chroma collection %r stale; rebuilding", name)
        client.delete_collection(name)

    store = ChromaVectorStore.create(client, name, metadata={
        "source": str(pdf_path),
        "model": MODEL_NAME,
        "fingerprint": fingerprint,
    })
    store.add(source.chunks, source.vectors)
    logger.info("Built Chroma collection %r with %d chunks", name, len(store))
    return store


def collection_name(stem: str) -> str:
    """A valid Chroma collection name from a file stem.

    Chroma allows 3-512 chars of [a-zA-Z0-9._-], starting and ending with a
    letter or digit. "demo_prd" passes unchanged; "My PRD (v2)!" -> "My_PRD_v2".
    """
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-")[:512]
    return name.ljust(3, "0") if name else "doc"
