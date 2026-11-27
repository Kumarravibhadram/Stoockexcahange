import argparse
import importlib
import sys
from pathlib import Path

from datasets import Dataset
from openai import AsyncOpenAI, OpenAI
from ragas import evaluate
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM, Generation, LLMResult
from ragas.metrics import AnswerRelevancy, Faithfulness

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
Retriever = load_local_module("05_retriverl").Retriever
AnswerGenerator = load_local_module("06_answer_genrator").AnswerGenerator

DEFAULT_QUESTIONS = [
    "What is a share in the stock market?",
    "How is the Bombay Stock Exchange (BSE) different from the National Stock Exchange (NSE)?",
    "What are the main risks investors face in equity markets?",
    "What does a price-to-earnings (P/E) ratio tell an investor?",
    "How are capital gains taxed in India?",
]


class OpenAIRagasEmbeddings(BaseRagasEmbeddings):
    def __init__(self, api_key, model, base_url=None):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        super().__init__()

    async def aembed_query(self, text):
        response = await self.async_client.embeddings.create(model=self.model, input=text)
        return response.data[0].embedding

    async def aembed_documents(self, texts):
        response = await self.async_client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text):
        response = self.client.embeddings.create(model=self.model, input=text)
        return response.data[0].embedding

    def embed_documents(self, texts):
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class OpenAIRagasLLM(BaseRagasLLM):
    def __init__(self, api_key, model, base_url=None):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        super().__init__()

    def _generate_response(self, prompt, temperature=0.01, stop=None, n=1):
        text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": text}],
            temperature=temperature,
            n=n,
            stop=stop,
        )
        choices = []
        for item in response.choices:
            content = item.message.content or ""
            choices.append(
                Generation(
                    text=content,
                    generation_info={"finish_reason": item.finish_reason},
                )
            )
        return LLMResult(generations=[choices], llm_output={"model": self.model})

    async def _agenerate_response(self, prompt, temperature=0.01, stop=None, n=1):
        text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
        response = await self.async_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": text}],
            temperature=temperature,
            n=n,
            stop=stop,
        )
        choices = []
        for item in response.choices:
            content = item.message.content or ""
            choices.append(
                Generation(
                    text=content,
                    generation_info={"finish_reason": item.finish_reason},
                )
            )
        return LLMResult(generations=[choices], llm_output={"model": self.model})

    def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
        return self._generate_response(prompt, temperature=temperature, stop=stop, n=n)

    async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
        return await self._agenerate_response(prompt, temperature=temperature, stop=stop, n=n)

    def is_finished(self, response):
        return bool(response.generations and response.generations[0])


def build_dataset(questions, top_k=3):
    rows = []
    retriever = Retriever()
    answer_generator = AnswerGenerator()

    for question in questions:
        matches = retriever.retrieve(question, top_k=top_k)
        response = answer_generator.answer(question, matches)
        rows.append(
            {
                "user_input": question,
                "response": response,
                "retrieved_contexts": [match["text"] for match in matches],
            }
        )

    return Dataset.from_list(rows)


def run_evaluation(questions=None, top_k=3, include_context_metrics=False):
    config.validate_config()

    questions = questions or DEFAULT_QUESTIONS
    dataset = build_dataset(questions, top_k=top_k)
    llm = OpenAIRagasLLM(api_key=config.OPENAI_API_KEY, model=config.OPENAI_CHAT_MODEL)
    embeddings = OpenAIRagasEmbeddings(api_key=config.OPENAI_API_KEY, model=config.EMBEDDING_MODEL)

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
    ]
    if include_context_metrics:
        metrics_module = importlib.import_module("ragas.metrics")

        metrics.extend([
            metrics_module.ContextPrecision(llm=llm),
            metrics_module.ContextRecall(llm=llm),
        ])

    return evaluate(dataset, metrics=metrics, llm=llm, embeddings=embeddings, show_progress=False)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with Ragas.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved passages to evaluate per question.")
    parser.add_argument(
        "--question",
        action="append",
        dest="questions",
        help="Custom question to evaluate. Repeat for multiple custom questions.",
    )
    parser.add_argument(
        "--include-context-metrics",
        action="store_true",
        help="Also evaluate context precision and context recall; requires reference text in the dataset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of questions evaluated (useful for quick tests).",
    )
    args = parser.parse_args()

    questions = args.questions or DEFAULT_QUESTIONS
    if args.limit is not None:
        questions = questions[: args.limit]

    result = run_evaluation(
        questions=questions,
        top_k=args.top_k,
        include_context_metrics=args.include_context_metrics,
    )
    print(result)


if __name__ == "__main__":
    main()
