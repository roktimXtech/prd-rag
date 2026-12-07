# PRD RAG

Ask questions about a product requirements document (PRD) in plain English and
get answers that cite the exact sections they came from. The same pipeline can
also turn the PRD's data requirements into a database schema (tables, fields,
types and relationships) as validated JSON.

Everything runs **locally** by default: PDF parsing, embeddings, the vector
search and the language model (via [Ollama](https://ollama.com)). No document
text leaves the machine unless you explicitly choose a hosted Gemini model.

```
$ uv run python main.py --ask "How many times is a failed notification retried?"

Q: How many times is a failed notification retried?
A: A failed notification is retried up to 3 times with exponential backoff before being marked as permanently failed. [S1]

Sources:
  [S1] 4. Functional Requirements > 4.4 Delivery Tracking (p2)
  (qwen2.5:7b, 10.6s, 4 sources shown)
```

---

## How it works

This is a **RAG** (Retrieval-Augmented Generation) system: before the language
model *generates* an answer, the most relevant parts of the PRD are *retrieved*
and placed in its prompt, so it answers from the document instead of from memory.

```
 INDEXING (once per PDF, cached)
 PDF ─► 1. extract ─► blocks ─► 2. chunk ─► chunks ─► 3. embed ─► vectors ─► index
        headings, body,          one per section,     384-dim,            numpy or
        tables, bullets          table or bullet      normalised          ChromaDB

 ANSWERING (per question)
 question ─► 3. embed ─► 4. retrieve top-k ─► 5. build prompt ─► 6. LLM ─► 7. check
                         cosine similarity    rules + numbered    qwen2.5   citations,
                                              sources [S1]..[Sn]  :7b       "not found"
```

| Stage | What it does | Module |
|---|---|---|
| 1. Extract | Reads words and their positions/fonts with `pdfplumber`. Headings are detected from font size and bold relative to the document's own body-text size; tables are kept with their rows and columns. Cleans `(cid:…)` glyphs, repeated headers/footers and broken hyphenation. | [`src/ingestion.py`](src/ingestion.py) |
| 2. Chunk | Splits into retrievable pieces: one chunk per section, and each table and bullet on its own. Every chunk records its page and **heading path** (e.g. `4. Functional Requirements > 4.4 Delivery Tracking`), which is prepended before embedding. A fixed-size chunker is kept as a baseline. | [`src/chunking.py`](src/chunking.py) |
| 3. Embed | Turns text into 384-number vectors with `all-MiniLM-L6-v2` (`sentence-transformers`, runs on CPU). Similar meaning → vectors pointing the same way. | [`src/embeddings.py`](src/embeddings.py) |
| 4. Retrieve | Scores every chunk by cosine similarity to the question and returns the top k (default 4). Two interchangeable stores: exact numpy search (default) and ChromaDB. | [`src/vector_store.py`](src/vector_store.py), [`src/chroma_store.py`](src/chroma_store.py), [`src/retrieval.py`](src/retrieval.py) |
| 5. Prompt | A system prompt with grounding rules (answer only from the sources, cite them, say *"The PRD does not specify this."* otherwise) plus the retrieved chunks numbered `[S1]…[Sn]`. Tables are rendered as labelled records. | [`src/prompt.py`](src/prompt.py) |
| 6. Generate | Calls the LLM at temperature 0 with a fixed seed, so the same question gives the same answer. | [`src/llm.py`](src/llm.py) |
| 7. Check | Maps `[S1]` markers back to real chunks and flags each answer as grounded, hedged or not found. | [`src/rag.py`](src/rag.py) |

Processed PDFs are cached in `data/processed/` (blocks, chunks and vectors),
keyed by a hash of the file's content, so re-running on an unchanged PDF skips
straight to answering.

### Schema extraction

`--schema` finds the PRD's data requirements section by retrieval, sends all
of its chunks to the LLM, and **forces the reply into a fixed JSON shape**
using Ollama structured outputs and a Pydantic model
([`src/schema.py`](src/schema.py)). The result is then checked for meaning,
not just shape: every table has a primary key, relationships point at tables and
fields that exist, and names are valid identifiers. If anything fails,
the errors are sent back to the model for one repair attempt
([`src/schema_extraction.py`](src/schema_extraction.py),
[`src/schema_validation.py`](src/schema_validation.py)). The schema types are
generic (`string`, `integer`, `timestamp`, `enum`, …) rather than tied to one
SQL dialect.

---

## Setup

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download), about 6 GB of free disk space and 8 GB+ RAM (16 GB is comfortable).

```bash
# 1. Python dependencies
uv sync

# 2. The local LLM (about 4.7 GB, once)
ollama pull qwen2.5:7b
ollama serve            # leave running in another terminal (the desktop app does this for you)

# 3. Add a PRD
cp ~/Downloads/your_prd.pdf data/raw/
```

The embedding model (about 90 MB) downloads on first run. After that you can
add `HF_HUB_OFFLINE=1` to skip Hugging Face's network check.

PDFs and everything in `data/processed/` are git-ignored. The commands below
default to `data/raw/demo_prd.pdf`; pass any other path as the first argument.

---

## Usage

### Ask questions (CLI)

```bash
uv run python main.py data/raw/your_prd.pdf --ask "Who can manage templates?"
uv run python main.py --ask "What are the latency targets?" --ask "Is data encrypted?"
uv run python main.py --ask "Who can manage templates?" --retrieval-only   # show retrieved chunks, no LLM
uv run python main.py --ask "…" --k 6 --store chroma                       # more context, vector DB
```

### Interactive chat

```bash
uv run python main.py data/raw/your_prd.pdf --chat
```
Commands inside the loop: `/sources` (full text of what the last answer cited),
`/k N`, `/full`, `/help`, `/quit`. Ctrl-C cancels an answer in progress.

### Web UI (Streamlit)

```bash
uv run streamlit run app.py
```
Pick or upload a PDF in the sidebar, choose the model, k and vector store.
The **Ask** tab is a chat with expandable cited sources; the **Schema** tab
extracts and displays the database schema.

### Extract a database schema

```bash
uv run python main.py data/raw/your_prd.pdf --schema
uv run python main.py --schema --expected tests/fixtures/demo_schema.json   # score against a hand-written answer
uv run python main.py data/raw/your_prd.pdf --schema --section "5. Data Requirements"   # choose the section yourself
```
The JSON is saved to `data/processed/<pdf>.schema.json`. The command exits with code 1 if the schema is still invalid after repair.

### Inspect the pipeline

```bash
uv run python main.py data/raw/your_prd.pdf            # extracted blocks (headings, body, tables)
uv run python main.py data/raw/your_prd.pdf --full     # full extracted text
uv run python main.py data/raw/your_prd.pdf --chunks   # the chunks and their heading paths
uv run python main.py --chunks --strategy fixed --chunk-size 250 --overlap 50   # baseline chunker
```

### Configuration

| Setting | How | Default |
|---|---|---|
| LLM model | `--model NAME` or `PRD_RAG_MODEL=NAME` | `qwen2.5:7b` |
| Ollama server | `OLLAMA_HOST=http://host:port` | `http://localhost:11434` |
| Chunks per question | `--k N` (CLI), `/k N` (chat), slider (UI) | 4 |
| Vector store | `--store numpy\|chroma` | `numpy` |
| Gemini (optional) | `--model gemini-…` plus `GEMINI_API_KEY` in the environment or `.env` | off |

> **Privacy:** Ollama keeps everything on your machine. Choosing a `gemini-…`
> model sends the prompt, **including PRD excerpts**, to Google's API. Only do
> this with documents you are allowed to share.

---

## Evaluation

"It looked right on the questions I tried" isn't a measurement, so the project
has two hand-written evaluation sets
([`src/evaluation.py`](src/evaluation.py)). The expected answers were fixed
*before* the system was run on them.

```bash
uv run python -m src.evaluation retrieval --set demo      # is the right section in the top k?
uv run python -m src.evaluation answers   --set rental    # are answers correct and cited? (needs Ollama)
uv run python -m src.evaluation schema                    # demo schema vs. the expected one (needs Ollama)
```

Current results with `qwen2.5:7b`, k = 4:

| Set | Retrieval (hit@1 / hit@4 / MRR) | Answers |
|---|---|---|
| Demo PRD (synthetic, 16 + 18 cases) | 88% / 100% / 0.94 | 17 / 18 |
| Rental marketplace PRD (real, 22 + 25 cases) | 68% / 77% / 0.71 | 9 / 21 answerable; traps declined |
| Demo schema | | exact match on tables, fields and relationships |

*hit@k*: share of questions whose answer section is in the top k results.
*MRR*: how high it ranks on average (1.0 = always first). "Trap" questions ask
about things the PRD does not contain; a correct system declines them.

The gap between the two documents is the main lesson: tuning on one document
isn't enough. Changes were only kept if they helped on both; some
plausible ones (k = 6, a structured "verdict" output) made answers worse and were
dropped.

---

## Tests

```bash
uv run pytest -q -m "not ollama"      # fast suite, no LLM needed (~570 tests, ~35 s)
uv run pytest -q                      # also runs end-to-end tests if Ollama is running
uv run pytest -m e5task4 -v           # one roadmap task, by marker (see pyproject.toml)
```

Tests marked `ollama` are skipped automatically when no Ollama server with the
default model is reachable.

---

## Project layout

```
main.py                 CLI: inspect, --ask, --chat, --schema
app.py                  Streamlit UI
src/
  ingestion.py          PDF → ordered blocks (headings with levels, body text, bullets, tables)
  cache.py              content-hash JSON/.npy cache in data/processed/
  chunking.py           heading-aware and fixed-size chunkers, heading paths
  embeddings.py         sentence-transformers wrapper (embed_texts, embed_query)
  similarity.py         cosine similarity
  vector_store.py       NumpyVectorStore + VectorStore protocol
  chroma_store.py       ChromaDB implementation of the same protocol
  indexing.py           PDF → chunks → vectors → store (cached)
  retrieval.py          top-k retrieval
  prompt.py             system prompt, source formatting, prompt assembly
  llm.py                Ollama (and optional Gemini) chat wrapper with clear errors
  rag.py                answer(): retrieve → prompt → LLM → citations and flags
  schema*.py            schema model, extraction, validation/repair, comparison
  evaluation.py         evaluation sets and metrics
  chat_loop.py, ui.py, display.py   interface helpers
labs/                   a 7-session hands-on course on how this works (start with labs/README.md)
tests/                  pytest suite; fixtures/demo_schema.json is the expected demo schema
data/raw/               your PDFs (git-ignored)
data/processed/         cache (git-ignored, safe to delete)
```

---

## Known limitations

- **PDF layout is guessed.** Headings come from font-size and bold heuristics.
  Documents with bold words mid-sentence, unusual page sizes or decorative
  layouts get over-fragmented (e.g. page numbers kept as text on non-A4/Letter
  pages, because the footer zone is a fixed 7% of the page height). Scanned PDFs
  have no text layer and are skipped; there is no OCR.
- **Synonyms beat the embedding model.** "Inbox" vs. "notification center" or
  "agents" vs. "brokers" score low, so retrieval can miss a section that uses
  different words from the question.
- **No similarity cutoff can tell you an answer is missing.** Scores for
  unanswerable questions overlap with answerable ones; declining is left to the
  prompt rules and checked by the trap questions.
- **The 7B model struggles with inference.** When the answer needs a small step
  ("sign-in is phone OTP only" → "no, not email/password"), it often
  declines. A larger model (e.g. `qwen2.5:14b`, or Gemini) does better.
- **Schema extraction assumes a data section.** If a PRD has no separate data
  requirements section, auto-detection can select the whole document; use
  `--section` to point it at the right heading.
- **One document at a time.** There is no cross-document search, and no memory
  between questions in the chat (each question is answered independently).

---

## Learning how it works

New to LLMs or RAG? [`labs/README.md`](labs/README.md) is a one-week, hands-on
course built on this codebase: seven short scripts that show each stage's real
output (tokens, chunks, vectors, scores, the exact prompt) and a checklist for
tracing a bad answer back to the stage that caused it.
