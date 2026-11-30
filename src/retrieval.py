"""Retrieval: question text -> the k most relevant chunks.

This is the "R" in RAG. Epic 5 pastes these chunks into the LLM prompt, so
the LLM answers from the PRD instead of from its general training.
"""

from src.embeddings import embed_query
from src.vector_store import SearchResult, VectorStore

# Every answer in the Epic 4 eval landed in the top 2; 4 leaves room for
# questions that need 2-3 sections, and for longer documents.
# k=6 was measured (Epic 5, rental PRD added): retrieval hit@k rose 77% -> 91%
# on the rental set, but ANSWERS did not improve there and got worse on the
# demo set (13/14 -> 12/14): extra chunks distract the 7B model more than they
# help it. Re-measure before changing (python -m src.evaluation answers --k N).
DEFAULT_K = 4


def retrieve(store: VectorStore, question: str, k: int = DEFAULT_K) -> list[SearchResult]:
    """Embed the question (same model as the chunks) and return the top-k chunks."""
    return store.search(embed_query(question), k)
