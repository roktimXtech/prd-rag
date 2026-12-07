"""Streamlit chat UI for the PRD RAG pipeline.

    uv run streamlit run app.py

Streamlit re-runs this whole script on every interaction (a click, a new
message). So anything slow - building the index, loading models - is
wrapped in st.cache_resource to happen once, and the conversation lives in
st.session_state, which survives re-runs.
"""

from pathlib import Path

import streamlit as st

from src import rag, schema_extraction
from src.cache import file_sha256
from src.chat_loop import warm_up
from src.indexing import build_chroma_index, build_index
from src.llm import DEFAULT_MODEL, GEMINI_MODELS, LLMError, installed_ollama_models
from src.retrieval import DEFAULT_K
from src.ui import (
    answer_status,
    cited_sources,
    list_pdfs,
    save_upload,
    schema_summary,
    table_rows,
    uncited_sources,
)

STORES = {"numpy": build_index, "chroma": build_chroma_index}

st.set_page_config(page_title="PRD Chat", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Indexing the PRD (first time only)...")
def get_store(pdf: str, store: str, content_hash: str):
    """One index per PDF + store; content_hash makes a re-uploaded file re-index."""
    return STORES[store](pdf)


@st.cache_resource(show_spinner="Loading models...")
def get_warm(model: str) -> bool:
    warm_up(model)
    return True


# -- sidebar: document and settings ------------------------------------------

with st.sidebar:
    st.header("📄 PRD Chat")
    uploaded = st.file_uploader("Add a PRD (PDF)", type=["pdf"])
    if uploaded is not None:
        try:
            saved = save_upload(uploaded.name, uploaded.getvalue())
            st.session_state["pdf"] = str(saved)
            st.success(f"Saved {saved.name}")
        except ValueError as e:
            st.error(str(e))

    pdfs = [str(p) for p in list_pdfs()]
    if not pdfs:
        st.warning("No PDFs in data/raw. Upload one above.")
        st.stop()
    default = st.session_state.get("pdf", pdfs[0])
    pdf = st.selectbox("Document", pdfs, index=pdfs.index(default) if default in pdfs else 0,
                       format_func=lambda p: Path(p).name)
    st.session_state["pdf"] = pdf

    ollama_models = installed_ollama_models() or [DEFAULT_MODEL]
    options = [*ollama_models, *GEMINI_MODELS]
    if DEFAULT_MODEL not in options:
        options.insert(0, DEFAULT_MODEL)
    OTHER = "Other..."
    choice = st.selectbox(
        "Model", [*options, OTHER], index=options.index(DEFAULT_MODEL),
        format_func=lambda m: m if m == OTHER else f"{m} (Gemini, cloud)" if m in GEMINI_MODELS
        else f"{m} (Ollama, local)",
    )
    # Escape hatch for any Ollama tag or Gemini model not in the list.
    model = st.text_input("Model name", "").strip() or DEFAULT_MODEL if choice == OTHER else choice
    k = st.slider("Chunks per question (k)", 1, 10, DEFAULT_K)
    store_kind = st.radio("Vector store", list(STORES), horizontal=True)
    show_uncited = st.toggle("Show uncited sources", value=False)
    if st.button("Clear conversation"):
        st.session_state.get("history", {}).pop(pdf, None)

try:
    store = get_store(pdf, store_kind, file_sha256(pdf))
    get_warm(model)
except LLMError as e:
    st.error(str(e))
    st.stop()

st.caption(f"{Path(pdf).name}: {len(store)} chunks indexed - model {model}")
chat_tab, schema_tab = st.tabs(["💬 Ask", "🗂️ Schema"])


def show_answer(a: rag.Answer) -> None:
    st.markdown(a.text)
    status = answer_status(a)
    if status:
        level, message = status
        getattr(st, level)(message)
    sources = cited_sources(a)
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for label, text in sources:
                st.markdown(f"**{label}**")
                st.text(text)
    if show_uncited:
        for label in uncited_sources(a):
            st.caption(f"not cited: {label}")
    if a.llm:
        st.caption(f"{a.llm.model} - {a.llm.seconds:.1f}s - {len(a.sources)} sources shown")


# -- chat tab -----------------------------------------------------------------

with chat_tab:
    history = st.session_state.setdefault("history", {}).setdefault(pdf, [])
    for question, past in history:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            show_answer(past)

    # Each question is answered on its own: no memory of earlier turns.
    question = st.chat_input("Ask about the PRD")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the PRD and writing an answer..."):
                    a = rag.answer(store, question, k, model=model)
            except LLMError as e:
                st.error(str(e))
            else:
                show_answer(a)
                history.append((question, a))


# -- schema tab ---------------------------------------------------------------

with schema_tab:
    st.write("Extract a database schema from the PRD's data requirements. "
             "Takes about a minute with a 7B model.")
    results = st.session_state.setdefault("schemas", {})
    if st.button("Extract schema", type="primary"):
        try:
            with st.spinner("Reading the data requirements and generating the schema..."):
                results[pdf] = schema_extraction.extract_schema(store, model=model)
        except (LLMError, ValueError) as e:
            st.error(str(e))

    x = results.get(pdf)
    if x is not None:
        attempts = len(x.attempts)
        if x.ok:
            st.success(f"Valid schema from '{x.section}': {schema_summary(x.schema)}"
                       + (f" (after {attempts - 1} repair)" if x.repaired else ""))
        else:
            st.error(f"Schema still invalid after {attempts} attempt(s)")
        for err in x.report.errors:
            st.error(err)
        for warn in x.report.warnings:
            st.warning(warn)
        if x.schema is not None:
            for t in x.schema.tables:
                st.subheader(t.name)
                st.caption(t.source_section)
                st.dataframe(table_rows(t), hide_index=True, width="stretch")
            if x.schema.assumptions:
                st.markdown("**Assumptions**\n" + "\n".join(f"- {a}" for a in x.schema.assumptions))
            st.download_button("Download JSON", x.schema.model_dump_json(indent=2),
                               file_name=f"{Path(pdf).stem}.schema.json", mime="application/json")
