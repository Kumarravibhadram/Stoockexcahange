import importlib

storage = importlib.import_module("04_vectordbstorage")
VectorDBStorage = storage.VectorDBStorage
index_documents = storage.index_documents
Vectorstore = VectorDBStorage

__all__ = ["VectorDBStorage", "Vectorstore", "index_documents"]
