import fitz  # PyMuPDF


def read_pdf(file_path: str) -> str:
    """Extract all text from a PDF file."""
    doc = fitz.open(file_path)
    return "".join(page.get_text() for page in doc)