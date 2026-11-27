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


class AnswerGenerator:
    def answer(self, question, retrieved_docs):
        if not retrieved_docs:
            return "I couldn't find relevant information in the indexed documents."

        config.validate_config()
        context = "\n\n".join(
            f"[{number}]\n{item['text']}"
            for number, item in enumerate(retrieved_docs, start=1)
        )
        response = OpenAI(api_key=config.OPENAI_API_KEY).chat.completions.create(
            model=config.OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Give a detailed, clear answer using only the provided context. "
                        "Explain relevant concepts and use examples only when supported "
                        "by the context. Cite supporting passages inline using their "
                        "numbered labels, such as [1]. Do not invent citation numbers. "
                        "If the context does not contain the answer, say so. "
                        "Do not present the answer as financial advice."
                    ),
                },
                {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("The model returned an empty answer")
        return content


Answer_Generator = AnswerGenerator