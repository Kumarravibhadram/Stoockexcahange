import importlib
import logging
import sys
from pathlib import Path
from threading import Lock

import pandas as pd
import streamlit as st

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


AnswerGenerator = load_local_module("answer_genertor").AnswerGenerator
Retriever = load_local_module("retiver").Retriever
vector_store = load_local_module("vectore_store")
VectorDBStorage = vector_store.VectorDBStorage
index_documents = vector_store.index_documents

st.set_page_config(page_title="Stock market assistant")
st.title("Stock market assistant")
st.caption("Ask questions about the indexed stock market documents. Educational use only.")


@st.cache_resource
def index_lock():
    return Lock()


def show_sources(sources):
    if sources:
        with st.expander("Retrieved sources"):
            st.caption("Source numbers correspond to the retrieved passages; citations are model-generated.")
            for number, source in enumerate(sources, start=1):
                metadata = source.get("metadata") or {}
                filename = metadata.get("filename") or "Filename unavailable"
                label = f"[{number}] {filename}"
                if "chunk_index" in metadata:
                    label += f" (chunk index {metadata['chunk_index']})"
                st.text(label)
                st.text(source["text"])


def ensure_index_ready():
    try:
        if VectorDBStorage().needs_indexing():
            with st.spinner("Indexing documents with the current chunk settings..."):
                with index_lock():
                    if VectorDBStorage().needs_indexing():
                        _, total = index_documents()
                        if total == 0:
                            raise RuntimeError("Indexing completed without storing any chunks")
    except Exception:
        logging.exception("Could not initialize the document index")
        st.error("Indexing failed. Check the server logs and configuration, then reload the app.")
        st.stop()


def normalize_eval_rows(result):
    if hasattr(result, "to_pandas"):
        table = result.to_pandas()
    elif isinstance(result, dict):
        table = pd.DataFrame(result)
    elif isinstance(result, list):
        table = pd.DataFrame(result)
    else:
        return []

    if table.empty:
        return []

    if "user_input" in table.columns:
        table = table.rename(columns={"user_input": "Question"})
    elif "question" in table.columns:
        table = table.rename(columns={"question": "Question"})

    preferred = [
        "Question",
        "faithfulness",
        "answer_relevancy",
        "faithfulness_score",
        "answer_relevancy_score",
    ]
    visible_columns = [column for column in preferred if column in table.columns]
    if not visible_columns:
        return table.to_dict(orient="records")
    table = table[visible_columns]
    return table.to_dict(orient="records")


def render_chat_page():
    st.session_state.setdefault("messages", [])
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about the stock market")
    if question and question.strip():
        question = question.strip()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the documents..."):
                    matches = Retriever().retrieve(question, top_k=3)
                    answer = AnswerGenerator().answer(question, matches)
                st.markdown(answer)
                show_sources(matches)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": matches}
                )
            except Exception:
                logging.exception("Could not answer the question")
                st.error("Could not answer the question. Check the server logs and configuration.")


def render_evaluation_page():
    st.subheader("RAG Evaluation")
    st.caption("Evaluate the current retrieval and answer generation pipeline question by question.")

    if "eval_rows" not in st.session_state:
        st.session_state.eval_rows = []

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Run evaluation"):
            try:
                from Rag.rag_evaluate import DEFAULT_QUESTIONS, run_evaluation
            except ImportError:
                from rag_evaluate import DEFAULT_QUESTIONS, run_evaluation

            with st.spinner("Running Ragas evaluation..."):
                result = run_evaluation(DEFAULT_QUESTIONS)
                rows = normalize_eval_rows(result)
                st.session_state.eval_rows = rows
            if not st.session_state.eval_rows:
                st.warning("No evaluation rows were returned by the current Ragas result.")

    if st.session_state.eval_rows:
        table = pd.DataFrame(st.session_state.eval_rows)
        table = table.rename(
            columns={
                "Question": "Question",
                "faithfulness": "Faithfulness",
                "answer_relevancy": "Answer Relevancy",
                "faithfulness_score": "Faithfulness",
                "answer_relevancy_score": "Answer Relevancy",
            }
        )
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info("Run the evaluation to inspect per-question faithfulness and answer relevancy scores.")


page = st.sidebar.radio("Navigation", ["Chat", "RAG Evaluation"])
ensure_index_ready()
if page == "Chat":
    render_chat_page()
else:
    render_evaluation_page()
