from src.logger import setup_logging
from src.ingestion import extract_text

setup_logging()

extracted_text = extract_text("./data/raw/edge_case_test.pdf")
print(extracted_text)
