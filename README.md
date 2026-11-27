# RAG Stock Exchange Knowledge Assistant

A Retrieval-Augmented Generation (RAG) project over 10 educational documents on the Indian stock market (shares, NSE/BSE, analysis, risk, taxation, etc.).

![Architecture](./architecture.svg)

## Tech stack

| Layer | Technology |
|---|---|
| Language / env | Python 3.13, conda-based `venv`, VS Code |
| Document parsing | PyPDF2 (PDF), python-docx (DOCX) |
| Chunking | LangChain `RecursiveCharacterTextSplitter` (`langchain-text-splitters`), tiktoken |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | ChromaDB (persisted at `.chroma_db`) |
| LLM | OpenAI `gpt-4o-mini` |
| Frontend | Streamlit |
| Config | python-dotenv (`.env`) |

## Project structure

```
RAGStockexchange/
├── data/                     # SMK-001..010 (5 PDF, 5 DOCX) + metadata_manifest.json/.jsonl
├── Rag/
│   ├── 00_config.py          # env-driven settings + validate_config()
│   ├── 01_Documentloader.py  # load PDF/DOCX/JSON text + file metadata
│   ├── 02_chunkcing.py       # split_documents() -> text chunks
│   ├── 03_emebedding.py      # embed chunks
│   ├── 04_vectordbstorage.py # store vectors in ChromaDB
│   ├── 05_retriverl.py       # top-k retrieval
│   ├── 06_answer_genrator.py # generate answers
│   └── 07_chatbot.py         # Streamlit chat interface
├── requirements.txt
├── architecture.svg
└── .env                      # secrets (not committed)
```

## Pipeline status

| Step | File | Status |
|---|---|---|
| 1. Load documents | `01_Documentloader.py` | Implemented |
| 2. Chunk | `02_chunkcing.py` | Implemented (default size 1000, overlap 200 characters) |
| 3. Embed | `03_emebedding.py` | Implemented |
| 4. Store in ChromaDB | `04_vectordbstorage.py` | Implemented |
| 5. Retrieve + generate | `05_retriverl.py`, `06_answer_genrator.py` | Implemented |

## Setup and execution

Run from the project root (`C:\AI\RAGStockexchange`) in PowerShell.

1. Activate the environment and install dependencies:
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Create `.env` in the project root:
   ```env
   OPENAI_API_KEY=your-key
   EMBEDDING_MODEL=text-embedding-3-small
   OPENAI_CHAT_MODEL=gpt-4o-mini
   CHROMA_PATH=.chroma_db
   CHUNK_SIZE=1000
   CHUNK_OVERLAP=200
   ```
   Only `OPENAI_API_KEY` is required; the rest have defaults in [00_config.py](./Rag/00_config.py).
3. Run the implemented stages (module file names start with digits, so use `importlib`):
   ```powershell
   cd Rag
   python -c "import importlib; l=importlib.import_module('01_Documentloader'); c=importlib.import_module('02_chunkcing'); docs=l.load_documents('../data', ['.pdf','.docx']); chunks=c.split_documents(docs); print(len(docs),'docs ->',len(chunks),'chunks')"
   ```
   The loader resolves `data` relative to the current directory, so pass `../data` when running from `Rag/`.

### Streamlit chatbot

Run the app from the project root after activating the environment and
setting `OPENAI_API_KEY`.

```powershell
python -m streamlit run Rag\07_chatbot.py
```

Open the URL printed by Streamlit. If the index is empty or its chunking settings
have changed, the app automatically rebuilds it. This sends documents to OpenAI's
embeddings API and may incur charges. The app does not automatically detect later
document changes; to rebuild the index, run `python Rag\04_vectordbstorage.py` from
the project root. Rebuilding replaces the previous chunks, including obsolete ones.
Questions and retrieved document excerpts are
sent to OpenAI to generate answers. The app searches all indexed documents;
the existing indexer does not add category metadata for filtering. Answers ask
the model for numbered citations; expand **Retrieved sources** to inspect the
matching filenames, chunk indices, and excerpts. Citations are model-generated
and should be checked against those excerpts. Page numbers are not indexed.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none (required) | OpenAI authentication |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Answer generation model |
| `CHROMA_PATH` | `.chroma_db` | Vector DB directory |
| `CHUNK_SIZE` | `1000` | Splitter chunk size (characters) |
| `CHUNK_OVERLAP` | `200` | Chunk overlap (characters) |

## Known notes / next steps

- The loader supports PDF and DOCX files; the manifest JSON is not indexed.
- The index currently includes filename metadata but not document titles or categories from `data/metadata_manifest.json`.
- `data/README.txt` suggests evaluating chunk sizes (500/700/1000) and recall@k, MRR, and faithfulness.

## Disclaimer

Content is educational, not investment, legal, or tax advice. Verify with SEBI, NSE, BSE, NSDL, CDSL and the Income Tax Department.
