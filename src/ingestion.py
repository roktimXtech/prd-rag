import pdfplumber

def extract_text(filepath: str) -> str:
    pages_text = []
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if not text.strip():
                print(f"Warning: no extractable text on page {page.page_number}")
            pages_text.append(f"\n--- Page {page.page_number} ---\n" + text)
            
    return "".join(pages_text)
            