"""ChromaDB-backed vector store, a drop-in for NumpyVectorStore.

What a vector database adds over our .npy + JSON files:
  - one place for vectors, text and metadata (no row alignment to maintain:
    each record is looked up by its id)
  - persistence managed for us (SQLite for records + an HNSW index on disk)
  - incremental add/delete without rewriting everything
  - an approximate nearest-neighbour index (HNSW) that stays fast at millions
    of vectors by NOT comparing against every one

Chroma vocabulary -> ours:
  client      a handle on one database directory   (PersistentClient(path))
  collection  a named set of records (like a table) -> one per PDF here
  record      id + embedding + document + metadata -> one chunk
  query       nearest neighbours of a query vector -> search()

Gotchas checked on chromadb 1.5.9 (see the Epic 4 notes):
  1. The default metric is squared L2, not cosine -> we set "space": "cosine".
  2. Chroma returns a DISTANCE (cosine distance = 1 - cosine similarity), so
     smaller = better. We convert back so score keeps meaning "higher = better".
  3. Empty lists are rejected as metadata values -> an empty heading_path is
     stored by leaving the key out.
  4. Ties don't come back in insertion order -> we store each chunk's position
     and break ties on it, matching NumpyVectorStore.
  5. Telemetry is on by default -> switched off.
"""

from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings

from src.chunking import Chunk
from src.embeddings import EMBEDDING_DIM
from src.vector_store import SearchResult, check_add, check_query

COSINE = {"hnsw": {"space": "cosine"}}


def open_client(path: str | Path) -> chromadb.ClientAPI:
    """A client for the database stored in `path` (created if missing)."""
    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False),
    )


class ChromaVectorStore:
    """Chunks + vectors in one Chroma collection, behind add()/search()."""

    def __init__(self, collection: chromadb.Collection, dim: int = EMBEDDING_DIM):
        self.collection = collection
        self.dim = dim

    @classmethod
    def create(
        cls,
        client: chromadb.ClientAPI,
        name: str,
        dim: int = EMBEDDING_DIM,
        metadata: dict | None = None,
    ) -> "ChromaVectorStore":
        """A NEW, empty collection using cosine distance. Fails if `name` exists."""
        collection = client.create_collection(name, configuration=COSINE, metadata=metadata)
        return cls(collection, dim)

    def __len__(self) -> int:
        return self.collection.count()

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Insert chunks with OUR vectors (Chroma never embeds anything itself).

        Passing embeddings explicitly guarantees documents and queries come
        from the same model; letting Chroma embed the documents with its own
        default model would put them in a different vector space than our
        queries.
        """
        new_ids = [c["chunk_id"] for c in chunks]
        # Look each id up once: Chroma's get() itself raises on a duplicated id,
        # which would pre-empt check_add's consistent "duplicate chunk_id" error.
        unique_ids = list(dict.fromkeys(new_ids))
        already = set(self.collection.get(ids=unique_ids, include=[])["ids"]) if unique_ids else set()
        vectors = check_add(chunks, vectors, self.dim, already)
        if not chunks:
            return
        start = len(self)
        self.collection.add(
            ids=new_ids,
            embeddings=vectors,
            documents=[c["text"] for c in chunks],
            metadatas=[chunk_to_metadata(c, start + i) for i, c in enumerate(chunks)],
        )

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[SearchResult]:
        """Top-k by cosine similarity, best first, ties in document order."""
        query_vector = check_query(query_vector, k, self.dim)
        n = len(self)
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, n),
            include=["documents", "metadatas", "distances"],
        )
        hits = [
            (1.0 - dist, meta["position"], chunk_from_record(cid, doc, meta))
            for cid, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
        # Chroma already ranks by distance; re-sort only to pin down tie order.
        hits.sort(key=lambda h: (-round(h[0], 6), h[1]))
        return [SearchResult(chunk=chunk, score=float(score)) for score, _, chunk in hits]

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk in document order (Chroma's get() order isn't guaranteed)."""
        res = self.collection.get(include=["documents", "metadatas"])
        records = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda r: r[2]["position"])
        return [chunk_from_record(cid, doc, meta) for cid, doc, meta in records]

    @property
    def metadata(self) -> dict:
        """Collection-level metadata (we keep the index fingerprint here)."""
        return self.collection.metadata or {}


# -- Chunk <-> Chroma record ---------------------------------------------------


def chunk_to_metadata(chunk: Chunk, position: int) -> dict:
    """Everything except id and text (those are Chroma's id and document).

    position records document order, used to break ties deterministically.
    """
    meta = {
        "kind": chunk["kind"],
        "source": chunk["source"],
        "pages": chunk["pages"],
        "position": position,
    }
    if chunk["heading_path"]:  # Chroma rejects empty lists: absent key = []
        meta["heading_path"] = chunk["heading_path"]
    return meta


def chunk_from_record(chunk_id: str, document: str, meta: dict) -> Chunk:
    """Rebuild the exact Chunk dict we stored."""
    return Chunk(
        chunk_id=chunk_id,
        text=document,
        kind=meta["kind"],
        source=meta["source"],
        pages=list(meta["pages"]),
        heading_path=list(meta.get("heading_path", [])),
    )
