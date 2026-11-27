import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
CHROMA_PATH = os.getenv("CHROMA_PATH", ".chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "stock_market_kb")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))


def validate_config():
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set")
    if not EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL is not set")
    if not OPENAI_CHAT_MODEL:
        raise ValueError("OPENAI_CHAT_MODEL is not set")
    if not CHROMA_PATH:
        raise ValueError("CHROMA_PATH is not set")
    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0")
    if CHUNK_OVERLAP < 0:
        raise ValueError("CHUNK_OVERLAP must be non-negative")


