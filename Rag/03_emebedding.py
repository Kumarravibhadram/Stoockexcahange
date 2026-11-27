import importlib
import sys
from pathlib import Path

from openai import OpenAI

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
OPENAI_API_KEY = config.OPENAI_API_KEY
EMBEDDING_MODEL = config.EMBEDDING_MODEL
validate_config = config.validate_config


class EmbeddingService:
    def __init__(self):
        validate_config()
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = EMBEDDING_MODEL

    def embed_texts(self, texts, batch_size=100):
        """Embed a list of strings in batches; returns one vector per text."""
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return vectors

    def embed_query(self, text):
        """Embed a single string; returns one vector."""
        response = self.client.embeddings.create(model=self.model, input=text)
        return response.data[0].embedding


if __name__ == "__main__":
    loader = importlib.import_module("01_Documentloader")
    chunker = importlib.import_module("02_chunkcing")

    data_dir = Path(__file__).resolve().parent.parent / "data"
    documents = loader.load_documents(data_dir, loader.SUPPORTED)
    chunks = chunker.split_documents(documents)
    vectors = EmbeddingService().embed_texts(chunks)
    print(f"{len(documents)} documents -> {len(chunks)} chunks -> {len(vectors)} vectors")

    print(vectors[0:1])  # Print the first 5 vectors for inspection
