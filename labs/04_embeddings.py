"""Lab 04 - Embeddings: meaning as numbers.

    uv run python labs/04_embeddings.py      (no LLM needed)

You'll see: a sentence becomes a list of 384 numbers; texts with similar meaning
get similar numbers; how "similar" is measured (cosine similarity, done by hand);
and where the small embedding model gets meaning wrong.
"""

import numpy as np

import _common as c

from src.embeddings import EMBEDDING_DIM, MODEL_NAME, embed_texts
from src.similarity import cosine_similarity

SENTENCES = [
    "How many times is a failed notification retried?",                       # a question
    "Failed notifications are retried up to 3 times with exponential backoff.",  # its answer
    "What is the retry limit for messages that fail?",                         # paraphrase of the question
    "Admins create templates with a name, channel type and body.",              # same document, other topic
    "The recipe needs two cups of flour and an egg.",                           # unrelated
]


def main() -> None:
    c.parser(__doc__, pdf=False).parse_args()
    c.title(f"Lab 04: embeddings   (model: {MODEL_NAME})")

    # 1 ------------------------------------------------------------------
    c.step(1, "A sentence becomes a list of numbers",
           "An EMBEDDING model reads a text and outputs a fixed-length list of numbers (a VECTOR) "
           "- here 384 of them. You can't read meaning off a single number; meaning lives in "
           "the whole pattern.")
    vectors = embed_texts(SENTENCES)
    c.show(f"{len(SENTENCES)} sentences -> array of shape {vectors.shape} (one row of {EMBEDDING_DIM} numbers each)")
    c.show(f"first 8 numbers of sentence 1: {[round(float(x), 3) for x in vectors[0][:8]]}")
    c.show(f"length (norm) of each vector: {[round(float(x), 4) for x in np.linalg.norm(vectors, axis=1)]}")
    c.note("Every vector has length 1: the project normalises them, so only their DIRECTION "
           "matters. Think of each sentence as an arrow pointing somewhere in 384-D space.")

    # 2 ------------------------------------------------------------------
    c.step(2, "Measuring similarity: cosine, by hand",
           "Two arrows pointing the same way = similar meaning. COSINE SIMILARITY measures that: "
           "multiply the vectors element by element and add up (the dot product), then divide by "
           "their lengths. 1 = same direction, 0 = unrelated, -1 = opposite.")
    a, b = vectors[0], vectors[1]
    dot = float(np.sum(a * b))
    by_hand = dot / (np.linalg.norm(a) * np.linalg.norm(b))
    c.show(f"dot product        = sum(a[i] * b[i])        = {dot:.4f}")
    c.show(f"cosine by hand     = dot / (|a| * |b|)        = {by_hand:.4f}")
    c.show(f"project's function = cosine_similarity(a, b)  = {cosine_similarity(a, b):.4f}")
    c.note("Because both lengths are 1, cosine equals the plain dot product here. That's why the "
           "project normalises vectors: comparing a question to every chunk becomes one fast "
           "matrix multiplication (Lab 05).")

    # 3 ------------------------------------------------------------------
    c.step(3, "Who is close to whom",
           "Every sentence against every other. Read row 1: the question is closest to its "
           "paraphrase and its answer, further from the other topic, furthest from the recipe.")
    grid = cosine_similarity(vectors, vectors)
    print("        " + "".join(f"   S{j + 1}  " for j in range(len(SENTENCES))))
    for i, row in enumerate(grid):
        print(f"    S{i + 1}  " + "".join(f"{v:7.3f} " for v in row) + f"  {SENTENCES[i][:42]}")
    c.note("Scores are relative, not percentages: 0.6 can be a strong match for this model. "
           "Ranking matters more than the raw number.")

    # 4 ------------------------------------------------------------------
    c.step(4, "Where it gets meaning wrong: different words, same thing",
           "This small model leans on shared words. Pairs that MEAN the same but share few words "
           "can score surprisingly low. These pairs caused real failures in this project.")
    pairs = [
        ("Is there an in-app inbox?", "The in-app notification center UI is out of scope."),
        ("Can real estate agents list properties?", "Brokers are not supported; the platform is broker-free."),
        ("How does the platform make money?", "The platform charges a success-based brokerage fee."),
        ("Can a landlord also be a tenant?", "The same person can hold owner and tenant roles."),
        ("How many times is a failed notification retried?", "Failed notifications are retried up to 3 times."),
    ]
    pv = embed_texts([t for pair in pairs for t in pair])
    for i, (q, d) in enumerate(pairs):
        score = cosine_similarity(pv[2 * i], pv[2 * i + 1])
        c.show(f"{score:6.3f}   {q}\n            vs {d}")
    c.note("The last pair shares words ('retried', 'failed notification') and scores highest. "
           "Synonyms like inbox/notification center or agents/brokers are weaker - that's why "
           "wording your question like the document helps (Labs 05-06).")

    c.title("Next: Lab 05 - using these vectors to find the right chunks (retrieval)")


if __name__ == "__main__":
    main()
