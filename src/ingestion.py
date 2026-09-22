import pdfplumber
import logging
from collections import Counter
from typing import Literal, TypedDict

logger = logging.getLogger(__name__)

class DocumentBlock(TypedDict):
    text: str
    type: Literal["heading", "body"]
    page: int

class WordDict(TypedDict):
    text: str
    size: float
    fontname: str

def extract_text(filepath: str) -> str:
    """ 
        Takes a pdf file and returns the extracted text
    """
    extracted_text = []
    with pdfplumber.open(filepath) as f:
        for page in f.pages:
            texts = page.extract_text() or ""
            if not texts.strip():
                logger.warning("No extractable text on page %d", page.page_number)
            extracted_text.append(f"\n--- Page {page.page_number} ---\n" + texts)
    return "".join(extracted_text)

def extract_structured(filepath: str) -> list[DocumentBlock]:
    """ 
        Takes a pdf file and returns a list of structured text as dict
    """
    extracted_words = []
    with pdfplumber.open(filepath) as f:
        for page in f.pages:
            words = page.extract_words(extra_attrs=["size", "fontname"])
            extracted_words.append({
                "page": page.page_number,
                "words": words
            })
    baseline = _body_baseline([words for extracted in extracted_words for words in extracted["words"]])

    grouped_words = ""
    for extracted in extracted_words:
        _group_words(extracted["words"], baseline, extracted["page"])

def _body_baseline(words: list[WordDict]) -> float:
    if not len(words):
        raise ValueError
    font_sizes = [round(word["size"], 1) for word in words]
    baseline = Counter(font_sizes).most_common(1)[0][0]
    return baseline

def _is_heading(word: WordDict, baseline: float) -> bool:
    return round(word["size"], 1) > baseline or "bold" in word["fontname"].lower()

def _group_words(words: list[WordDict], baseline: float, page: int) -> list[DocumentBlock]:
    blocks: list[DocumentBlock] = []
    pending: list[str] = []
    pending_type: Literal["heading", "body"] | None = None

    def flush() -> None:
        nonlocal pending, pending_type
        if pending_type is not None:
            text = " ".join(pending).strip()
            if text:
                blocks.append(DocumentBlock(text=text, type=pending_type, page=page))
        pending = []
        pending_type = None

    for word in words:
        word_type: Literal["heading", "body"] = (
            "heading" if _is_heading(word, baseline) else "body"
        )
        if pending_type is not None and word_type != pending_type:
            flush()
        pending_type = word_type
        pending.append(word["text"])

    flush()
    return blocks
