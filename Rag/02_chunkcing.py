import importlib
import sys
from pathlib import Path

import tiktoken

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ModuleNotFoundError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

MODULE_DIR = Path(__file__).resolve().parent
for base_path in (str(MODULE_DIR), str(MODULE_DIR.parent)):
    if base_path not in sys.path:
        sys.path.insert(0, base_path)


def load_local_module(module_name):
    candidates = [module_name]
    if MODULE_DIR.name:
        candidates.append(f"{MODULE_DIR.name}.{module_name}")
    last_error = None
    for candidate in candidates:
        try:
            return importlib.import_module(candidate)
        except ModuleNotFoundError as exc:
            last_error = exc
    raise last_error


config = load_local_module("00_config")
CHUNK_SIZE = config.CHUNK_SIZE
CHUNK_OVERLAP = config.CHUNK_OVERLAP


def _extract_text(document):
    if isinstance(document, str):
        return document
    if isinstance(document, dict):
        for key in ("text", "page_content", "content"):
            value = document.get(key)
            if isinstance(value, str):
                return value
    return str(document)


def _make_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n##", "\n###", "\n\n", "\n", " ", ""],
        add_start_index=True,
    )


def split_documents(documents):
    if not documents:
        return []

    tiktoken.get_encoding("cl100k_base")
    text_splitter = _make_splitter()

    chunks = []
    for document in documents:
        text = _extract_text(document)
        if not text or not text.strip():
            continue
        for chunk in text_splitter.split_text(text):
            if chunk and chunk.strip():
                chunks.append(chunk)

    return chunks


def split_documents_with_metadata(documents, metadata):
    """Split documents into {"id", "document", "metadata"} dicts.

    `metadata` is parallel to `documents` (same order as load_documents/load_metadata).
    """
    text_splitter = _make_splitter()
    chunks = []
    for document, meta in zip(documents, metadata):
        text = _extract_text(document)
        if not text or not text.strip():
            continue
        index = 0
        for chunk in text_splitter.split_text(text):
            if not chunk.strip():
                continue
            chunks.append({
                "id": f"{meta['filename']}::{index}",
                "document": chunk,
                "metadata": {**meta, "chunk_index": index},
            })
            index += 1
    return chunks



