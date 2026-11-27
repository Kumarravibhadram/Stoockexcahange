from pathlib import Path
import os
from docx import Document
from PyPDF2 import PdfReader

data_dir = Path("data")
SUPPORTED = [".pdf", ".docx"]
Supported = SUPPORTED




def load_documents(data_dir, supported):
    path = Path(data_dir)
    documents = []
    for file in path.iterdir():
        if file.suffix.lower() in supported:
            if file.suffix.lower() == ".pdf":
                reader = PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += (page.extract_text() or "") + "\n"
                documents.append(text)
            elif file.suffix.lower() == ".docx":
                doc = Document(file)
                text = ""
                for para in doc.paragraphs:
                    text += para.text + "\n"
                documents.append(text)
            elif file.suffix.lower() == ".json":
                import json
                with open(file, "r", encoding="utf-8") as f:
                    documents.append(json.load(f))
    return documents


# metadata
def load_metadata(data_dir, supported):
    path = Path(data_dir)
    metadata = []
    for file in path.iterdir():
        if file.suffix.lower() in supported:
            meta = {
                "filename": file.name,
                "suffix": file.suffix.lower(),
                "size": file.stat().st_size
            }
            metadata.append(meta)
    print(metadata)
    return metadata