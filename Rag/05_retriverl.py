# semantic retriever strategy

import importlib
import sys
from pathlib import Path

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


EmbeddingService = load_local_module("03_emebedding").EmbeddingService
VectorDBStorage = load_local_module("04_vectordbstorage").VectorDBStorage
CHUNK_SIZE = load_local_module("00_config").CHUNK_SIZE


class Retriever:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vectorstore = VectorDBStorage()
        self.top_k = CHUNK_SIZE

    def retrieve(self, question, top_k=None, category=None):
        if top_k is None:
            top_k = self.top_k

        query_vector = getattr(self.embedding_service, "get_embedding", self.embedding_service.embed_query)(question)
        where = {"category": category} if category else None
        result = self.vectorstore.search(query_vector, top_k, where=where)

        matches = []
        if result.get("documents") and result["documents"][0]:
            for text, metadata, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            ):
                matches.append({
                    "text": text,
                    "metadata": metadata,
                    "distance": distance,
                })
        return matches

    def retrivel(self, question, top_k=None, category=None):
        return self.retrieve(question, top_k=top_k, category=category)


Retriver = Retriever

