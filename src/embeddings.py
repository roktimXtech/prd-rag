"""Embeddings: turn text into vectors whose geometry reflects meaning.

An embedding model maps a piece of text to a fixed-length list of numbers
(here 384). Texts with similar meaning land close together, so "how are
notifications sent?" ends up near the chunk about POST /notifications even
though they share few words. Retrieval (Epic 4) is then just "find the chunk
vectors closest to the query vector".
"""

import logging
from functools import lru_cache

import numpy as np

logger = logging.getLogger(__name__)

# Small (~90 MB), fast on CPU, good general-purpose English quality: a common
# default for local RAG. Inputs longer than 256 tokens are silently truncated,
# which is why chunks are sized to stay under that (see chunking.DEFAULT_CHUNK_SIZE).
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_model():
    """Load the model once per process and reuse it.

    Loading takes seconds (and downloads ~90 MB on first ever use, cached in
    ~/.cache/huggingface); encoding is milliseconds. lru_cache makes every
    later call return the same loaded instance.
    The import lives here so `import src.embeddings` stays fast and doesn't
    pull in PyTorch until embeddings are actually needed.
    """
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", MODEL_NAME)
    return SentenceTransformer(MODEL_NAME)


def max_tokens() -> int:
    """Longest input (in tokens) the model reads before truncating."""
    return get_model().max_seq_length


def count_tokens(text: str) -> int:
    """Exact token count as the model sees it, including [CLS]/[SEP] markers."""
    return len(get_model().tokenizer(text)["input_ids"])


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed many texts at once -> float32 array of shape (len(texts), 384).

    Vectors are L2-normalised (length 1). For unit vectors, cosine similarity
    is just the dot product, so retrieval can be a single matrix multiply.
    Batching lets the model process several texts per forward pass, which is
    much faster than one call per text.
    """
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_model()
    for i, text in enumerate(texts):
        n = count_tokens(text)
        if n > model.max_seq_length:
            # Not an error, but anything past the limit is invisible to retrieval.
            logger.warning(
                "Text %d is %d tokens; only the first %d are embedded (starts: %r)",
                i, n, model.max_seq_length, text[:60],
            )

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32, copy=False)


def embed_query(text: str) -> np.ndarray:
    """Embed one user question -> float32 vector of shape (384,).

    Deliberately just embed_texts([text])[0]: a query must go through exactly
    the same model and normalisation as the chunks, or similarity scores mean
    nothing (vectors from different models/settings live in different spaces).

    Unlike chunks, the query gets NO heading header: the header is context we
    know about a chunk; a question has none, and inventing one would bias it.
    The match still works because the header lives in the *chunk* vectors.
    """
    if not text or not text.strip():
        raise ValueError("query is empty")
    return embed_texts([text.strip()])[0]
