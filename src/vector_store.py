"""A minimal vector store: chunks + their vectors, kept row-aligned.

Row i of `vectors` is the embedding of `chunks[i]`. That alignment is the
whole contract - every method below exists to keep it true.

On disk it is two files side by side:
    <name>.vectors.npy   float32 matrix, shape (n_chunks, dim)
    <name>.chunks.json   {"meta": {...}, "chunks": [...]} in the same row order

Any store that satisfies the VectorStore protocol below can be swapped in:
ChromaVectorStore (src/chroma_store.py) does exactly that.
"""

import json
import os
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np

from src.chunking import Chunk
from src.embeddings import EMBEDDING_DIM
from src.similarity import cosine_similarity


class SearchResult(TypedDict):
    chunk: Chunk
    score: float  # cosine similarity: higher = more similar


class VectorStore(Protocol):
    """What retrieval needs from any store. NumpyVectorStore and
    ChromaVectorStore both match it, so retrieve(), evaluation and the CLI
    work with either without knowing which one they got."""

    dim: int

    def __len__(self) -> int: ...
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]: ...
    def all_chunks(self) -> list[Chunk]: ...  # every chunk, in document order


def check_add(chunks: list[Chunk], vectors: np.ndarray, dim: int, existing_ids: set[str]) -> np.ndarray:
    """Validate an add() before ANY store changes; returns vectors as float32.

    Shared by every store so they all reject the same bad input. A half-applied
    add would silently misalign chunks and vectors: every later search would
    return the wrong chunk's text for a vector.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise ValueError(f"vectors must have shape (n, {dim}), got {vectors.shape}")
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    if not np.isfinite(vectors).all():
        raise ValueError("vectors contain NaN or infinity")
    new_ids = [c["chunk_id"] for c in chunks]
    if len(set(new_ids)) != len(new_ids) or existing_ids & set(new_ids):
        raise ValueError("duplicate chunk_id")
    return vectors


def check_query(query_vector: np.ndarray, k: int, dim: int) -> np.ndarray:
    """Validate a search(); returns the query as float32."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    query_vector = np.asarray(query_vector, dtype=np.float32)
    if query_vector.shape != (dim,):
        raise ValueError(f"query must have shape ({dim},), got {query_vector.shape}")
    return query_vector


class NumpyVectorStore:
    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.vectors = np.empty((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Append chunks and their vectors (row i of `vectors` belongs to chunks[i]).

        Validated up front (check_add), so a bad call changes nothing.
        """
        vectors = check_add(chunks, vectors, self.dim, {c["chunk_id"] for c in self.chunks})
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]:
        """The k chunks most similar to the query, best first.

        Brute-force (exact) search: score the query against EVERY stored
        vector, then keep the k highest. One matrix multiply - instant for
        thousands of chunks, fine up to ~100k. Vector databases (Chroma etc.)
        use approximate indexes to skip most vectors at millions-scale.

        Ties are broken by document order (stable sort), so results are
        deterministic. A full sort is O(n log n); np.argpartition would find
        the top k in O(n), but at this scale clarity wins.
        """
        query_vector = check_query(query_vector, k, self.dim)
        if len(self) == 0:
            return []

        scores = cosine_similarity(query_vector, self.vectors)  # (n,)
        best = np.argsort(-scores, kind="stable")[:k]           # row indices, best first
        return [SearchResult(chunk=self.chunks[i], score=float(scores[i])) for i in best]

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk in document (insertion) order."""
        return list(self.chunks)

    # -- persistence --------------------------------------------------------

    def save(self, directory: str | Path, name: str, meta: dict | None = None) -> None:
        """Write <name>.vectors.npy and <name>.chunks.json into directory.

        Each file is written atomically (temp file + rename). The two together
        aren't atomic, so the JSON (written last) records the row count and
        load() rejects a pair that doesn't match.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vectors_path, chunks_path = _paths(directory, name)

        tmp = vectors_path.with_name(vectors_path.name + ".tmp")
        with open(tmp, "wb") as f:  # file handle: np.save(path) would append ".npy"
            np.save(f, self.vectors)
        os.replace(tmp, vectors_path)

        payload = {
            "meta": {**(meta or {}), "dim": self.dim, "count": len(self)},
            "chunks": self.chunks,
        }
        tmp = chunks_path.with_name(chunks_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, chunks_path)

    @classmethod
    def load(cls, directory: str | Path, name: str) -> tuple["NumpyVectorStore", dict] | None:
        """Load a saved store and its meta, or None if missing or inconsistent.

        Like the block cache, a broken index is never fatal: it can be rebuilt.
        """
        vectors_path, chunks_path = _paths(Path(directory), name)
        if not (vectors_path.exists() and chunks_path.exists()):
            return None
        try:
            # allow_pickle=False: a .npy file can't run code when loaded.
            vectors = np.load(vectors_path, allow_pickle=False)
            with open(chunks_path, encoding="utf-8") as f:
                payload = json.load(f)
            meta, chunks = payload["meta"], payload["chunks"]
            store = cls(dim=meta["dim"])
            store.add(chunks, vectors)
        except (OSError, ValueError, KeyError, TypeError):
            # ValueError also covers json.JSONDecodeError and add()'s checks
            return None
        if meta.get("count") != len(store):
            return None
        return store, meta


def _paths(directory: Path, name: str) -> tuple[Path, Path]:
    return directory / f"{name}.vectors.npy", directory / f"{name}.chunks.json"
