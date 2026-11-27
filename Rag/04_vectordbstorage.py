import importlib
import sys
from pathlib import Path

import chromadb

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
CHROMA_PATH = config.CHROMA_PATH
CHROMA_COLLECTION = config.CHROMA_COLLECTION
CHUNKING_METADATA = {
    "chunking_strategy": "recursive_character_v1",
    "chunk_size": config.CHUNK_SIZE,
    "chunk_overlap": config.CHUNK_OVERLAP,
}


class VectorDBStorage:
    def __init__(self, path=CHROMA_PATH, collection_name=CHROMA_COLLECTION):
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _custom_metadata(self):
        return {
            key: value
            for key, value in (self.collection.metadata or {}).items()
            if key != "hnsw:space"
        }

    def _set_status(self, status):
        metadata = self._custom_metadata()
        metadata["index_status"] = status
        self.collection.modify(metadata=metadata)

    def upsert(self, chunks, embeddings, batch_size=100):
        """chunks: list of {"id", "document", "metadata"}; embeddings: parallel list of vectors."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                embeddings=embeddings[start:start + batch_size],
                metadatas=[c["metadata"] for c in batch],
                documents=[c["document"] for c in batch],
            )
        return self.collection.count()

    def search(self, query_embedding, top_k=5, where=None):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

    def count(self):
        return self.collection.count()

    def needs_indexing(self):
        metadata = self._custom_metadata()
        return (
            self.count() == 0
            or metadata.get("index_status") != "ready"
            or any(metadata.get(key) != value for key, value in CHUNKING_METADATA.items())
        )

    def replace(self, chunks, embeddings):
        if not chunks:
            raise ValueError("Cannot replace the index with no chunks")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        old_ids = self.collection.get(include=[])["ids"]
        self._set_status("updating")
        self.upsert(chunks, embeddings)
        new_ids = {chunk["id"] for chunk in chunks}
        obsolete_ids = [chunk_id for chunk_id in old_ids if chunk_id not in new_ids]
        if obsolete_ids:
            self.collection.delete(ids=obsolete_ids)
        metadata = self._custom_metadata()
        metadata.update(CHUNKING_METADATA)
        metadata["index_status"] = "ready"
        self.collection.modify(metadata=metadata)
        return self.count()


def index_documents():
    loader = load_local_module("01_Documentloader")
    chunker = load_local_module("02_chunkcing")
    embedder = load_local_module("03_emebedding")

    data_dir = Path(__file__).resolve().parent.parent / "data"
    documents = loader.load_documents(data_dir, loader.SUPPORTED)
    metadata = loader.load_metadata(data_dir, loader.SUPPORTED)
    chunks = chunker.split_documents_with_metadata(documents, metadata)
    if not chunks:
        raise ValueError(f"No document text found to index in {data_dir}")
    vectors = embedder.EmbeddingService().embed_texts([c["document"] for c in chunks])
    total = VectorDBStorage().replace(chunks, vectors)
    return len(chunks), total


if __name__ == "__main__":
    indexed, total = index_documents()
    print(f"Stored {indexed} chunks; collection now holds {total}")
