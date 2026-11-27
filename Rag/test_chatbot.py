import importlib
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import chromadb
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
answer_module = importlib.import_module("06_answer_genrator")
storage_module = importlib.import_module("04_vectordbstorage")
chunk_module = importlib.import_module("02_chunkcing")


class ChunkingTests(unittest.TestCase):
    def test_configured_character_size_and_overlap(self):
        text = "".join(str(i % 10) for i in range(12000))
        with patch.object(chunk_module, "CHUNK_SIZE", 5000), patch.object(
            chunk_module, "CHUNK_OVERLAP", 2000
        ):
            chunks = chunk_module.split_documents([text])
            with_metadata = chunk_module.split_documents_with_metadata(
                [text], [{"filename": "doc.pdf"}]
            )
        self.assertEqual([len(chunk) for chunk in chunks], [5000, 5000, 5000, 3000])
        self.assertEqual(chunks[0][-2000:], chunks[1][:2000])
        self.assertEqual([item["document"] for item in with_metadata], chunks)


class AnswerGeneratorTests(unittest.TestCase):
    def test_uses_retrieved_context_and_returns_model_response(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Generated answer"))]
        )
        with patch.object(answer_module.config, "validate_config"), patch.object(
            answer_module, "OpenAI"
        ) as client:
            client.return_value.chat.completions.create.return_value = response
            answer = answer_module.AnswerGenerator().answer(
                "What is a share?", [
                    {"text": "A share represents ownership."},
                    {"text": "Shares can be traded."},
                ]
            )
            self.assertEqual(answer, "Generated answer")
            request = client.return_value.chat.completions.create.call_args.kwargs
            self.assertIn("[1]\nA share represents ownership.", request["messages"][1]["content"])
            self.assertIn("[2]\nShares can be traded.", request["messages"][1]["content"])
            self.assertIn("detailed", request["messages"][0]["content"])
            self.assertIn("Cite supporting passages", request["messages"][0]["content"])

    def test_no_matches_does_not_call_openai(self):
        with patch.object(answer_module, "OpenAI") as client:
            answer = answer_module.AnswerGenerator().answer("Question", [])
            self.assertIn("couldn't find", answer)
            client.assert_not_called()


class IndexingTests(unittest.TestCase):
    def test_indexing_embeds_and_stores_chunks(self):
        loader = SimpleNamespace(
            SUPPORTED=[".pdf"],
            load_documents=Mock(return_value=["document"]),
            load_metadata=Mock(return_value=[{"filename": "doc.pdf"}]),
        )
        chunks = [{"id": "doc.pdf::0", "document": "text", "metadata": {}}]
        chunker = SimpleNamespace(split_documents_with_metadata=Mock(return_value=chunks))
        embedder = SimpleNamespace(EmbeddingService=Mock())
        embedder.EmbeddingService.return_value.embed_texts.return_value = [[0.1]]
        modules = {
            "01_Documentloader": loader,
            "02_chunkcing": chunker,
            "03_emebedding": embedder,
        }
        with patch.object(storage_module.importlib, "import_module", side_effect=modules.get), patch.object(
            storage_module, "VectorDBStorage"
        ) as store:
            store.return_value.replace.return_value = 1
            self.assertEqual(storage_module.index_documents(), (1, 1))
            embedder.EmbeddingService.return_value.embed_texts.assert_called_once_with(["text"])
            store.return_value.replace.assert_called_once_with(chunks, [[0.1]])

            chunker.split_documents_with_metadata.return_value = []
            with self.assertRaisesRegex(ValueError, "No document text"):
                storage_module.index_documents()
            self.assertEqual(embedder.EmbeddingService.call_count, 1)

    def test_replacement_removes_old_chunks_and_tracks_settings(self):
        store = storage_module.VectorDBStorage.__new__(storage_module.VectorDBStorage)
        store.collection = chromadb.EphemeralClient().create_collection(
            "chunk-test",
            metadata={"hnsw:space": "cosine"},
        )
        store.collection.upsert(ids=["old"], documents=["old"], embeddings=[[1.0, 0.0]])
        self.assertTrue(store.needs_indexing())

        chunks = [{"id": "new", "document": "new", "metadata": {"filename": "doc.pdf"}}]
        self.assertEqual(store.replace(chunks, [[0.0, 1.0]]), 1)
        self.assertEqual(store.collection.get(include=[])["ids"], ["new"])
        self.assertFalse(store.needs_indexing())
        with patch.dict(storage_module.CHUNKING_METADATA, {"chunk_size": -1}):
            self.assertTrue(store.needs_indexing())

        with patch.object(store, "upsert", side_effect=RuntimeError("write failed")):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                store.replace(chunks, [[0.0, 1.0]])
        self.assertTrue(store.needs_indexing())

    def test_distance_metadata_is_not_rewritten_on_status_updates(self):
        store = storage_module.VectorDBStorage.__new__(storage_module.VectorDBStorage)
        store.collection = chromadb.EphemeralClient().create_collection(
            "chunk-meta-test",
            metadata={"hnsw:space": "cosine"},
        )

        store._set_status("updating")
        self.assertEqual(store.collection.metadata, {"index_status": "updating"})


class ChatbotTests(unittest.TestCase):
    def test_chat_with_existing_index(self):
        class Store:
            def needs_indexing(self):
                return False

        class Retriever:
            def retrieve(self, question, top_k):
                self.question = question
                self.top_k = top_k
                return [
                    {"text": "first passage", "metadata": {"filename": "one.pdf", "chunk_index": 0}},
                    {"text": "second passage", "metadata": {"filename": "two.docx", "chunk_index": 2}},
                ]

        class Generator:
            def answer(self, question, matches):
                return "Mocked answer"

        index_documents = Mock(return_value=(4, 4))
        modules = {
            "vectore_store": SimpleNamespace(
                VectorDBStorage=Store, index_documents=index_documents
            ),
            "retiver": SimpleNamespace(Retriever=Retriever),
            "answer_genertor": SimpleNamespace(AnswerGenerator=Generator),
        }
        with patch.dict(sys.modules, modules):
            app = AppTest.from_file(
                str(Path(__file__).with_name("07_chatbot.py")), default_timeout=60
            ).run()
            index_documents.assert_not_called()
            app.chat_input[0].set_value("What is a share?").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.chat_message[1].markdown[0].value, "Mocked answer")
            self.assertEqual(app.chat_message[1].text[0].value, "[1] one.pdf (chunk index 0)")
            self.assertEqual(app.chat_message[1].text[1].value, "first passage")
            self.assertEqual(app.chat_message[1].text[2].value, "[2] two.docx (chunk index 2)")
            app.run()
            self.assertEqual(len(app.chat_message), 2)
            self.assertEqual(app.chat_message[1].text[1].value, "first passage")
            index_documents.assert_not_called()

    def test_empty_index_is_created_once_and_failure_is_visible(self):
        class Store:
            needs_index = True

            def needs_indexing(self):
                return self.needs_index

        def index():
            Store.needs_index = False
            return 4, 4

        index_documents = Mock(side_effect=index)
        modules = {
            "vectore_store": SimpleNamespace(
                VectorDBStorage=Store, index_documents=index_documents
            ),
            "retiver": SimpleNamespace(Retriever=Mock()),
            "answer_genertor": SimpleNamespace(AnswerGenerator=Mock()),
        }
        with patch.dict(sys.modules, modules):
            app = AppTest.from_file(
                str(Path(__file__).with_name("07_chatbot.py")), default_timeout=60
            ).run()
            self.assertFalse(app.exception)
            index_documents.assert_called_once_with()
            app.run()
            index_documents.assert_called_once_with()

            Store.needs_index = True
            index_documents.side_effect = RuntimeError("indexing failed")
            app.run()
            self.assertIn("Indexing failed", app.error[0].value)
            self.assertEqual(len(app.chat_input), 0)


if __name__ == "__main__":
    unittest.main()
