# Learning RAG from this project

A one-week course (7 sessions, about an hour each) that explains how this
chatbot works, assuming **no background in LLMs or machine learning**.

Each session: **run** a lab script, **look at** what it prints, **read** the code
that produced it, **try** a change, then check whether you **got it**. The labs
only call the project's real functions, so what you see is exactly what the CLI
and the Streamlit app do.

## Before you start

```bash
uv sync                                  # install dependencies (once)
ollama serve                             # in another terminal: the local LLM (labs 01, 06, 07)
uv run python labs/02_ingestion.py       # labs 02-05 need no LLM
```

Every lab takes an optional PDF path, e.g.
`uv run python labs/03_chunking.py data/raw/Tooth_Truth_SoW_5.0.pdf`.
Running the same lab on two documents is often the best way to learn: the
demo PRD is "easy", the real ones show where things break.

## The big picture

```
 PDF ──► 1. extract ──► blocks ──► 2. chunk ──► chunks ──► 3. embed ──► vectors (the index)
                                                                         │
 question ──────────────────────────────────────────► 3. embed ──► 4. retrieve top-k chunks
                                                                         │
                       5. build prompt: rules + numbered chunks + question
                                                                         │
                                   6. LLM writes the answer, citing [S1], [S2]...
                                                                         │
                                   7. check: citations, "not found", evaluation
```

**RAG** = *Retrieval-Augmented Generation*: before the language model
*generates* an answer, we *retrieve* the relevant parts of the document and put
them in its prompt. The model then answers from that text instead of from
memory. Everything in this project serves one of those boxes.

---

## Session 1: What an LLM actually is, and why RAG exists
**Run:** `uv run python labs/01_llm_basics.py`

**Look at:**
- text becoming **tokens** (word pieces);
- the model continuing a sentence one token at a time;
- **temperature** 0 (same reply every time) vs. 1.0 (varied);
- the model forgetting everything between calls;
- the model *inventing* an answer about NotifyHub without the document, then getting it right once the relevant sentence is pasted into the prompt.

**Read:** [`src/llm.py`](../src/llm.py): `chat()` and `LLMResponse` (`prompt_tokens`, `completion_tokens`, `done_reason`).

**Try:** in a Python shell:
```python
from src.llm import chat
chat([{"role": "user", "content": "Explain RAG"}], max_tokens=10)
```
The reply is cut off, and `done_reason == "length"` tells you why.

**You've got it if** you can explain why an LLM sounds confident even when it's wrong, and why putting the document *into the prompt* fixes that.

## Session 2: Turning a PDF into text (ingestion)
**Run:** `uv run python labs/02_ingestion.py`, then again with `data/raw/Tooth_Truth_SoW_5.0.pdf`.

**Look at:**
- a PDF is just words at x/y positions with font sizes;
- headings are *guessed* (bigger or bold than the most common "body" size);
- tables are rebuilt from drawn lines;
- step 6 lists real mistakes: page numbers kept as text, bold mid-sentence words treated as headings.

**Read:** [`src/ingestion.py`](../src/ingestion.py): `extract_structured`, `_body_baseline`, `_is_heading`, `_group_words`, `table_to_markdown`.

**Try:** `uv run python main.py data/raw/Tooth_Truth_SoW_5.0.pdf --full | head -60`. Find one block that's wrong and say *why* the heuristic produced it (size? bold?).

**You've got it if** you can explain why "a heading" is a guess, and why a mistake here can't be fixed by any later stage.

## Session 3: Chunking (cutting text into retrievable pieces)
**Run:** `uv run python labs/03_chunking.py`, then the Tooth Truth SoW.

**Look at:**
- fixed-size chunks (a blind cut every ~600 characters) vs. heading-aware chunks (one per section, table or bullet);
- a fixed chunk that mixes several sections under one label;
- the **heading path** each chunk carries;
- the heading path placed in front of the text before embedding;
- the Tooth Truth SoW's many tiny fragments.

**Read:** [`src/chunking.py`](../src/chunking.py): `Chunk`, `heading_paths`, `heading_aware_chunks`, `embedding_text`, `table_pieces`.

**Try:** `uv run python main.py --chunks --strategy fixed --chunk-size 250`, then compare with `--chunks` alone.

**You've got it if** you can say what goes wrong with chunks that are too big (mixed topics) and too small (no meaning), and why each chunk records its section.

## Session 4: Embeddings (meaning as numbers)
**Run:** `uv run python labs/04_embeddings.py`

**Look at:**
- a sentence → 384 numbers (a **vector**), always of length 1;
- **cosine similarity** computed by hand matching the project's function;
- a grid showing a question close to its answer and far from a recipe;
- synonym pairs that score low ("agents" vs "brokers": 0.26).

**Read:** [`src/embeddings.py`](../src/embeddings.py) (`embed_texts`, `embed_query`) and [`src/similarity.py`](../src/similarity.py) (`cosine_similarity`).

**Try:** add your own pair to `pairs` in step 4: two sentences you think mean the same thing. Does the model agree?

**You've got it if** you can explain cosine similarity in one sentence ("do the arrows point the same way?") and why different wording for the same thing can fool retrieval.

## Session 5: Retrieval (finding the right chunks)
**Run:** `uv run python labs/05_retrieval.py`, then `data/raw/Rental_Marketplace_App.pdf`.

**Look at:**
- the index: a matrix of vectors stored next to the chunks;
- search reproduced by hand as one matrix multiplication plus a sort;
- **top-k** results and their scores;
- scores for questions the document *can't* answer overlapping with ones it can;
- merged bullets diluting each other (0.155 merged vs 0.589 alone).

**Read:** [`src/vector_store.py`](../src/vector_store.py) (`NumpyVectorStore.search`), [`src/retrieval.py`](../src/retrieval.py), [`src/indexing.py`](../src/indexing.py) (`build_index`). Skim [`src/chroma_store.py`](../src/chroma_store.py) for the vector-database version.

**Try:** `uv run python main.py --ask "Who can manage templates?" --retrieval-only --k 1`, then `--k 6`.

**You've got it if** you can explain why a similarity score can't tell you whether the answer exists, and what k trades off.

## Session 6: Prompting and generation
**Run:** `uv run python labs/06_prompt_and_answer.py`, then add `data/raw/Rental_Marketplace_App.pdf`. Optionally add `--gemini` to compare with a large hosted model; this **sends PRD text to Google**.

**Look at:**
- the *entire* prompt (system rules, numbered sources `[S1]`…, the question);
- the raw reply vs. the parsed citations;
- `grounded` / `hedged` / `not_found`;
- the reply with no sources, and with only the wrong source.

**Read:** [`src/prompt.py`](../src/prompt.py) (`SYSTEM_PROMPT`, `build_prompt`, `format_source`, `table_as_records`) and [`src/rag.py`](../src/rag.py) (`answer`, `parse_citations`, `Answer`).

**Try:** `uv run python main.py --chat`, ask three questions, and use `/sources` to check one answer against the PRD text yourself.

**You've got it if** you can explain why the model is told to cite sources and to say "not found", and why a correct-looking *cited* answer can still be wrong.

## Session 7: Measuring quality, and structured output
**Run:** `uv run python labs/07_evaluation.py`, then `--set rental`, then `--live-schema` (about a minute).

**Look at:**
- retrieval scored on questions with known answers (**hit@k**, **MRR**);
- one miss inspected closely;
- answers scored by required facts, plus "trap" questions that must be declined;
- the schema feature forcing JSON of a fixed shape, then validating and scoring it.

**Read:** [`src/evaluation.py`](../src/evaluation.py) (`evaluate`, `evaluate_answers`), [`src/schema_extraction.py`](../src/schema_extraction.py) (`extract_schema`), [`src/schema_validation.py`](../src/schema_validation.py) (`check_schema`).

**Try:** `uv run python -m src.evaluation answers --set rental --k 6`. Retrieval improves with k=6 but answers don't. Why might more context *hurt* a small model?

**You've got it if** you can trace a wrong answer to the stage that caused it, using the checklist below.

---

## Tracing a bad answer
Work through the stages in order; the first one that fails is where to fix it.

1. **Extraction:** is the fact in the blocks at all, under the right heading? (`main.py --full`, Lab 02)
2. **Chunking:** is it in one sensible chunk, or split, merged or mislabelled? (`main.py --chunks`, Lab 03)
3. **Retrieval:** is that chunk in the top k for *this wording*? (`main.py --ask "…" --retrieval-only`, Lab 05)
4. **Prompt:** did the model actually receive it, numbered and labelled? (Lab 06, step 1)
5. **Model:** it had the right text and still got it wrong. That's a model limitation: try clearer wording, or a bigger model. (Lab 06, step 5)

## Lessons this project learned the hard way
- **Tuning on one document isn't enough.** The demo PRD scored 17/18; a real PRD exposed problems the demo never triggered.
- **Synonyms are the weak spot.** "Inbox" vs "notification center", "agents" vs "brokers": both small models lean on shared words.
- **No score cutoff detects "not in the document".** That is left to the prompt's rules, and checked by evaluation.
- **More context isn't always better.** k=6 helped retrieval but distracted the 7B model.
- **Every fix was measured,** on two documents, before it was kept. Several plausible fixes made things worse and were dropped.

## Glossary
| Term | Plain meaning | Where in this repo |
|---|---|---|
| **LLM** (large language model) | A program that writes text by repeatedly predicting the next token. | `src/llm.py` (Ollama qwen2.5:7b by default) |
| **Token** | A piece of text (word or word fragment) that models process; sizes and limits are counted in tokens. | Lab 01; `count_tokens` |
| **Context window** | How many tokens the model can read at once; anything beyond is ignored. | `DEFAULT_NUM_CTX` in `src/llm.py` |
| **Temperature** | How random the choice of next token is; 0 means always the most likely one. | `chat(temperature=…)` |
| **Hallucination** | A fluent, confident answer that isn't supported by any source. | Lab 01, step 5 |
| **Prompt / system prompt** | All the text sent to the model; the system part holds the standing rules. | `src/prompt.py` |
| **Embedding / vector** | A list of numbers representing a text's meaning; similar meaning gives similar vectors. | `src/embeddings.py` |
| **Cosine similarity** | How closely two vectors point the same way (1 = same, 0 = unrelated). | `src/similarity.py` |
| **Chunk** | A small piece of the document, with its section and page, that can be retrieved on its own. | `src/chunking.py` |
| **Index / vector store** | All chunk vectors kept together for searching. | `src/vector_store.py`, `src/chroma_store.py` |
| **Top-k retrieval** | Return the k chunks most similar to the question. | `src/retrieval.py` |
| **Grounding / citation** | Answering only from given sources, and naming which ones (`[S1]`). | `src/rag.py` |
| **Structured output** | Forcing the model to reply in a fixed JSON shape. | `src/schema.py`, `llm_json_schema` |
| **Evaluation set** | Questions with known answers, used to measure quality. | `src/evaluation.py` |
| **hit@k / MRR** | Share of questions answered within the top k / how high the right chunk ranks on average. | Lab 07 |
