"""Lab 06 - Prompting and generation: putting it all together.

    uv run python labs/06_prompt_and_answer.py [path/to.pdf] [--question "..."] [--gemini]
    (needs Ollama running; --gemini also needs GEMINI_API_KEY and SENDS PRD TEXT TO GOOGLE)

You'll see: the exact prompt the LLM receives; its raw reply and how citations are
read from it; what happens with no sources or the wrong source; and how a bigger
hosted model compares with the local 7B one.
"""

import _common as c

from src.display import format_cited_text
from src.indexing import build_index
from src.llm import DEFAULT_MODEL, GEMINI_MODELS, LLMError, chat
from src.prompt import build_prompt
from src.rag import answer
from src.retrieval import retrieve

DEFAULT_QUESTIONS = {
    "data/raw/demo_prd.pdf": "How many times is a failed notification retried?",
    "data/raw/Rental_Marketplace_App.pdf": "Can I sign in with email and password?",
}


def describe(a) -> None:
    c.show(f"raw reply : {a.llm.text if a.llm else '(LLM not called)'}")
    c.show(f"citations : {[f'[S{x.number}] ' + ' > '.join(x.chunk['heading_path'][-1:]) for x in a.citations] or 'none'}")
    flags = [name for name in ("not_found", "hedged", "grounded") if getattr(a, name)]
    c.show(f"flags     : {flags or ['answered, but NOT grounded (no valid citation)']}")
    if a.llm:
        c.show(f"cost      : {a.llm.prompt_tokens} tokens in, {a.llm.completion_tokens} out, {a.llm.seconds:.1f}s")


def main() -> None:
    p = c.parser(__doc__)
    p.add_argument("--question", help="question to ask (default depends on the PDF)")
    p.add_argument("--gemini", action="store_true",
                   help="also ask Gemini (hosted by Google) - sends the prompt, incl. PRD excerpts, to Google")
    args = p.parse_args()
    pdf = c.check_pdf(args.pdf)
    question = args.question or DEFAULT_QUESTIONS.get(pdf, "What is this document about?")
    c.require_llm()
    store = build_index(pdf)
    c.title(f"Lab 06: prompt + answer   ({pdf}, model {DEFAULT_MODEL})")

    # 1 ------------------------------------------------------------------
    c.step(1, "The exact prompt the LLM receives",
           "Two messages. The SYSTEM message sets the rules (answer only from the sources, cite "
           "them, say when the answer isn't there). The USER message holds the retrieved chunks, "
           "numbered [S1]..[Sn] with their section and page, then the question. The model sees "
           "nothing else - no PDF, no memory.")
    results = retrieve(store, question)
    prompt = build_prompt(question, results)
    for m in prompt.messages:
        c.show(f"[{m['role'].upper()} MESSAGE]")
        c.show(m["content"], indent=6)
        print()

    # 2 ------------------------------------------------------------------
    c.step(2, "The answer, and how citations are read from it",
           "answer() runs retrieve -> build_prompt -> chat, then finds the [S1]-style markers in "
           "the reply and maps them back to the actual chunks. 'grounded' means: it answered AND "
           "cited at least one real source. 'hedged' means: it declined but said what the "
           "sources do cover.")
    a = answer(store, question)
    c.show(f"Q: {question}")
    describe(a)
    c.show("\nThe cited text, so you can check the answer yourself:")
    c.show(format_cited_text(a), indent=6, limit=900)

    # 3 ------------------------------------------------------------------
    c.step(3, "Same question, NO sources",
           "With nothing retrieved, the rules tell the model to reply with the fixed 'not found' "
           "sentence instead of guessing. (In the real pipeline, answer() doesn't even call the "
           "LLM when nothing is retrieved.)")
    reply = chat(build_prompt(question, []).messages)
    c.show(f"reply: {reply.text}")

    # 4 ------------------------------------------------------------------
    c.step(4, "Same question, the WRONG source",
           "Give it only the chunk retrieval ranked LAST. A well-behaved model declines rather "
           "than bending the unrelated text into an answer.")
    worst = retrieve(store, question, len(store))[-1]
    c.show(f"only source given: {' > '.join(worst['chunk']['heading_path']) or '(none)'} "
           f"(score {worst['score']:.3f})")
    reply = chat(build_prompt(question, [worst]).messages)
    c.show(f"reply: {reply.text}")

    # 5 ------------------------------------------------------------------
    c.step(5, "A bigger model (optional: --gemini)",
           "The local 7B model sometimes declines answers that need a small inference (e.g. a "
           "source saying 'no email/password' -> 'No'). A much larger hosted model often handles "
           "that. Same prompt, same sources - only the model changes.")
    if not args.gemini:
        c.show("skipped. Re-run with --gemini to compare. Note: that sends the prompt, including")
        c.show("PRD excerpts, to Google's Gemini API; the default Ollama model keeps everything local.")
    else:
        model = GEMINI_MODELS[0]
        c.note(f"Sending this prompt to Google ({model}).")
        try:
            g = answer(store, question, model=model)
        except LLMError as e:
            c.show(f"Gemini call failed: {e}")
        else:
            c.show(f"{DEFAULT_MODEL}:")
            c.show(a.text, indent=8)
            c.show(f"{model}:")
            c.show(g.text, indent=8)

    c.title("Next: Lab 07 - measuring whether all of this actually works")


if __name__ == "__main__":
    main()
