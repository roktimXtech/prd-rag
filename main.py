from src.ingestion import extract_text

extracted_text = extract_text("./data/raw/edge_case_test.pdf")
print(extracted_text)