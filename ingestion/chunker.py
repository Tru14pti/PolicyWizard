import spacy
from langchain.text_splitter import RecursiveCharacterTextSplitter

_nlp = None  # lazy-load spaCy model


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_document_name(text: str) -> str:
    """
    Attempts to extract a meaningful name from the first lines of a document.
    Falls back to the first capitalised line if NER finds nothing.
    """
    nlp = _get_nlp()
    doc = nlp(text[:1000])  # Only scan the beginning

    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and stripped[0].isupper():
            return stripped

    return "Unknown"


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)