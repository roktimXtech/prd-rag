"""Retrieval: question text -> the k most relevant chunks.

This is the "R" in RAG. Epic 5 pastes these chunks into the LLM prompt, so
the LLM answers from the PRD instead of from its general training.
"""

from src.embeddings import embed_query
from src.vector_store import SearchResult, VectorStore

# Every answer in the Epic 4 eval landed in the top 2; 4 leaves room for
# questions that need 2-3 sections, and for longer documents.
DEFAULT_K = 4


def retrieve(store: VectorStore, question: str, k: int = DEFAULT_K) -> list[SearchResult]:
    """Embed the question (same model as the chunks) and return the top-k chunks."""
    return store.search(embed_query(question), k)
