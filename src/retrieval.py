"""Retrieval: question text -> the k most relevant chunks.

This is the "R" in RAG. Epic 5 pastes these chunks into the LLM prompt, so
the LLM answers from the PRD instead of from its general training.
"""

from src.embeddings import embed_query
from src.vector_store import NumpyVectorStore, SearchResult

DEFAULT_K = 4  # 4 of the demo's 16 chunks: room for the answer + neighbours


def retrieve(store: NumpyVectorStore, question: str, k: int = DEFAULT_K) -> list[SearchResult]:
    """Embed the question (same model as the chunks) and return the top-k chunks."""
    return store.search(embed_query(question), k)
