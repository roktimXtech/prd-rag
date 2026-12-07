"""Lab 05 - Retrieval: finding the right chunks for a question.

    uv run python labs/05_retrieval.py [path/to.pdf]      (no LLM needed)

You'll see: the index (every chunk's vector, stored together); that search is just
"score the question against every chunk and keep the best k"; why a high score
doesn't prove the answer is there; and how chunk boundaries change what's found.
"""

import time

import numpy as np

import _common as c

from src.embeddings import embed_query, embed_texts
from src.evaluation import EVAL_SETS
from src.indexing import build_index
from src.retrieval import retrieve

GENERIC_QUESTIONS = ["What is this document about?", "Who are the users?",
                     "What is out of scope?", "How does authentication work?"]
GENERIC_TRAPS = ["What is the total budget?", "Which programming language is used?"]


def label(chunk) -> str:
    return " > ".join(chunk["heading_path"][-2:]) or "(no heading)"


def main() -> None:
    args = c.parser(__doc__).parse_args()
    pdf = c.check_pdf(args.pdf)
    es = next((s for s in EVAL_SETS.values() if s.pdf == pdf), None)
    questions = [case.question for case in es.retrieval[:4]] if es else GENERIC_QUESTIONS
    traps = [case.question for case in es.answers if case.expect_not_found][:3] if es else GENERIC_TRAPS

    c.title(f"Lab 05: retrieval   ({pdf})")

    # 1 ------------------------------------------------------------------
    c.step(1, "The index: one vector per chunk, kept side by side",
           "build_index() chunks the PDF and embeds every chunk once, storing a matrix (one row "
           "per chunk) next to the chunk texts. Row i belongs to chunk i. It's cached on disk, so "
           "this slow part happens once per document.")
    store = build_index(pdf)
    c.show(f"{len(store)} chunks -> vector matrix of shape {store.vectors.shape}")
    for i in (0, len(store) // 2, len(store) - 1):
        ch = store.chunks[i]
        c.show(f"row {i:>3}: {[round(float(x), 2) for x in store.vectors[i][:4]]}...  <->  {label(ch)}: "
               f"{ch['text'][:40]!r}")

    # 2 ------------------------------------------------------------------
    c.step(2, "Search = score the question against every chunk, keep the top k",
           "The question is embedded with the SAME model, then compared with every row at once "
           "(one matrix multiplication). Sorting the scores gives the ranking. That's all a "
           "basic retriever does.")
    q = questions[0]
    qv = embed_query(q)
    scores = store.vectors @ qv                      # cosine, since all vectors have length 1
    by_hand = np.argsort(-scores)[:4]
    start = time.perf_counter()
    results = store.search(qv, k=4)
    ms = (time.perf_counter() - start) * 1000
    c.show(f"Q: {q}")
    for rank, (i, r) in enumerate(zip(by_hand, results), 1):
        assert store.chunks[i]["chunk_id"] == r["chunk"]["chunk_id"]
        c.show(f"{rank}. score {scores[i]:.3f}  {label(r['chunk'])}: {r['chunk']['text'][:50]!r}")
    c.note(f"By-hand ranking and store.search() agree. Searching {len(store)} chunks took {ms:.2f} ms - "
           "brute force is fine until ~100k chunks; vector databases like ChromaDB add "
           "approximate indexes for millions (see src/chroma_store.py).")

    # 3 ------------------------------------------------------------------
    c.step(3, "Top results for a few questions",
           "Look at whether the top-ranked section is where you'd look yourself, and how far "
           "apart the scores are. A clear winner is a confident retrieval; scores bunched "
           "together mean the retriever is unsure.")
    for q in questions[1:]:
        hits = retrieve(store, q, 3)
        c.show(f"Q: {q}")
        for rank, r in enumerate(hits, 1):
            c.show(f"{rank}. {r['score']:.3f}  {label(r['chunk'])}", indent=7)

    # 4 ------------------------------------------------------------------
    c.step(4, "A high score does NOT mean the answer is there",
           "Retrieval always returns k chunks - the closest ones, even if nothing is relevant. "
           "Compare top scores for questions the document answers vs ones it doesn't.")
    for kind, qs in (("answered by the document", questions), ("NOT in the document", traps)):
        tops = [retrieve(store, q, 1)[0]["score"] for q in qs]
        c.show(f"{kind:<26} top scores: {[round(t, 3) for t in tops]}")
    c.note("The ranges overlap, so no score cutoff can say 'the answer isn't here'. That job is "
           "left to the LLM's instructions (Lab 06) - and measured in Lab 07.")

    # 5 ------------------------------------------------------------------
    c.step(5, "Chunk boundaries change what's found",
           "A chunk's vector is a blend of everything in it. Mix four unrelated requirements into "
           "one chunk and a question about any ONE of them matches it weakly. This is why the "
           "project gives each bullet item its own chunk.")
    question = "Is personal data protected?"
    items = ["The system must handle at least 500 notifications per second at peak load.",
             "Delivery status must be queryable within 200ms for a single notification lookup.",
             "All personally identifiable information (email, phone number) must be encrypted at rest.",
             "The service must maintain 99.9% uptime."]
    vecs = embed_texts([" ".join(items), *items])
    qv = embed_query(question)
    c.show(f"Q: {question}   (example from the demo PRD's Non-Functional Requirements)")
    c.show(f"all four bullets merged into one chunk : {float(vecs[0] @ qv):.3f}")
    for v, text in zip(vecs[1:], items):
        c.show(f"single bullet: {float(v @ qv):.3f}  {text[:60]}")
    c.note("The encryption bullet alone scores far higher than the merged chunk - the other "
           "three topics dilute it.")

    c.title("Next: Lab 06 - giving the found chunks to the LLM (prompting + generation)")


if __name__ == "__main__":
    main()
