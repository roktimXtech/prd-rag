"""Lab 01 - What an LLM actually is (and why RAG exists).

    uv run python labs/01_llm_basics.py          (needs Ollama running)

You'll see: text becomes tokens; the model predicts the next token; temperature
controls randomness; the model has no memory between calls; and without the
document it confidently makes things up - which is the reason RAG exists.
"""

import _common as c

from src.embeddings import get_model
from src.llm import DEFAULT_MODEL, chat, get_client


def ask(prompt: str, **kw) -> str:
    return chat([{"role": "user", "content": prompt}], **kw).text


def main() -> None:
    c.parser(__doc__, pdf=False).parse_args()
    c.require_llm()
    c.title(f"Lab 01: what an LLM is   (model: {DEFAULT_MODEL})")

    # 1 ------------------------------------------------------------------
    c.step(1, "Text becomes tokens",
           "Models don't read letters or words: text is split into TOKENS (whole words, word "
           "pieces, punctuation) and each token becomes a number. This is the tokenizer of the "
           "small embedding model the project uses (Lab 04); the LLM has its own, similar one.")
    tokenizer = get_model().tokenizer
    for text in ["Notifications are retried 3 times.", "NotifyHub uses exponential backoff."]:
        c.show(f"{text!r}")
        c.show(f"-> {tokenizer.tokenize(text)}", indent=6)
    c.note("Unfamiliar words like 'NotifyHub' are split into several pieces (##-prefixed "
           "pieces continue a word). Sizes and limits in this project are counted in tokens.")

    # 2 ------------------------------------------------------------------
    c.step(2, "An LLM predicts the next token",
           "Everything an LLM does is: given the text so far, pick a likely next token, append "
           "it, repeat. Here we give it the start of a sentence and let it continue.")
    r = chat([{"role": "user", "content": "Continue this sentence with a few words: The capital of France is"}],
             max_tokens=12)
    c.show(f"reply: {r.text!r}")
    c.show(f"it read {r.prompt_tokens} tokens and wrote {r.completion_tokens} tokens "
           f"(stopped because: {r.done_reason})")

    # 3 ------------------------------------------------------------------
    c.step(3, "Temperature: how random the choice of next token is",
           "At temperature 0 the model always takes the MOST likely token, so the same prompt "
           "gives the same reply. Higher temperature samples less likely tokens: more variety, "
           "less predictability. The project's chat() uses temperature 0 AND a fixed seed, so "
           "answers are reproducible; to show randomness we call Ollama directly here without one.")
    prompt = "Suggest one name for a notification service. Reply with just the name."
    c.show("temperature 0 (via the project's chat()):")
    for _ in range(3):
        c.show(ask(prompt, temperature=0.0), indent=8)
    c.show("temperature 1.0, no fixed seed (direct Ollama call):")
    client = get_client()
    for _ in range(3):
        out = client.chat(model=DEFAULT_MODEL, messages=[{"role": "user", "content": prompt}],
                          options={"temperature": 1.0, "num_predict": 20})
        c.show(out.message.content.strip(), indent=8)
    c.note("For answering from a document we want temperature 0: same question, same answer.")

    # 4 ------------------------------------------------------------------
    c.step(4, "The model has no memory - the prompt is its whole world",
           "Each call is independent. Chat apps 'remember' only by sending the earlier "
           "messages again inside the next prompt. That's also how RAG works: we put the "
           "document text INTO the prompt.")
    c.show("call 1: 'My name is Sam.'  ->  " + ask("My name is Sam. Just say hello.", max_tokens=20))
    c.show("call 2: 'What is my name?'  ->  " + ask("What is my name? Answer in one short sentence.", max_tokens=30))
    history = [{"role": "user", "content": "My name is Sam. Just say hello."},
               {"role": "assistant", "content": "Hello, Sam!"},
               {"role": "user", "content": "What is my name? Answer in one short sentence."}]
    c.show("call 3, with the earlier messages included  ->  " + chat(history, max_tokens=30).text)

    # 5 ------------------------------------------------------------------
    c.step(5, "Without the document, it makes things up (why RAG exists)",
           "The model has never seen our PRD. Asked about it, it still answers fluently - from "
           "general patterns, not facts. This is called HALLUCINATION.")
    q = "How many times does NotifyHub retry a failed notification, and with what backoff?"
    c.show(f"Q: {q}")
    c.show("A (no document): " + ask(q, max_tokens=120), indent=6)
    fact = ("Every notification attempt is recorded with its status: queued, sent, delivered, failed, "
            "or skipped. Failed notifications are retried up to 3 times with exponential backoff "
            "before being marked as permanently failed.")
    grounded = (f"Answer using only this excerpt from the PRD:\n\"{fact}\"\n\nQuestion: {q}")
    c.show("A (excerpt pasted into the prompt): " + ask(grounded, max_tokens=120), indent=6)
    c.note("That second call is RAG in miniature. The rest of the project automates it: find "
           "the right excerpt (Labs 02-05), build the prompt (Lab 06), check the result (Lab 07).")

    # 6 ------------------------------------------------------------------
    c.step(6, "Output is limited too",
           "max_tokens caps how much the model may write. When it's hit, the answer is simply "
           "cut off - done_reason tells you which happened.")
    r = chat([{"role": "user", "content": "Explain what a database index is."}], max_tokens=10)
    c.show(f"reply: {r.text!r}")
    c.show(f"done_reason: {r.done_reason!r}  ('length' = cut off, 'stop' = finished naturally)")

    c.title("Next: Lab 02 - turning a PDF into text the system can use")


if __name__ == "__main__":
    main()
