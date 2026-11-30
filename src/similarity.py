"""Cosine similarity: how closely two vectors point in the same direction.

    cos(a, b) = (a · b) / (|a| * |b|)

  - a · b   (dot product) = sum of a[i] * b[i]; large when the vectors agree.
  - |a|, |b| (lengths)    divide out magnitude, so only DIRECTION counts.

Result is in [-1, 1]:  1 = same direction (same meaning),
                       0 = unrelated (perpendicular),
                      -1 = opposite.

Why direction, not distance? An embedding's length mostly reflects things
like text length or word frequency, not meaning. Two texts about retries
should match whether one is a sentence or a paragraph.

Shortcut: our embeddings are already normalised to length 1, so |a| = |b| = 1
and cosine == plain dot product. We still compute the full formula: it costs
almost nothing at this scale, and it keeps search correct if vectors ever
arrive un-normalised (a different model, or a different store).
"""

import numpy as np

# Below this length a vector is treated as all-zero (no direction at all).
_ZERO_NORM = 1e-12


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float | np.ndarray:
    """Cosine similarity between vectors, or between every pair of rows.

        a (d,)   vs b (d,)    -> float
        a (d,)   vs b (n, d)  -> (n,)    one query vs every stored chunk
        a (m, d) vs b (n, d)  -> (m, n)  many queries vs every chunk

    A zero vector has no direction, so its similarity to anything is 0
    (instead of the NaN that dividing by zero would give).
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"dimension mismatch: {a.shape} vs {b.shape}")

    a2, b2 = np.atleast_2d(a), np.atleast_2d(b)
    # Normalise each row to length 1 (zero rows stay zero).
    a2 = a2 / np.maximum(np.linalg.norm(a2, axis=1, keepdims=True), _ZERO_NORM)
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), _ZERO_NORM)

    # Every row of a against every row of b in one matrix multiply.
    # Clip: float rounding can give 1.0000001, which isn't a valid cosine.
    scores = np.clip(a2 @ b2.T, -1.0, 1.0)

    # Hand back the shape that matches the inputs.
    if a.ndim == 1 and b.ndim == 1:
        return float(scores[0, 0])
    if a.ndim == 1:
        return scores[0]
    if b.ndim == 1:
        return scores[:, 0]
    return scores
