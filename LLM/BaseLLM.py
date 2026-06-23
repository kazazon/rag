from typing import List


class BaseLLM:
    def generate(self, prompt: str, history: List[dict] = None, content: List[str] = None) -> str:
        return self._llm_generate(prompt, history or [], content or [])

    def _llm_generate(self, prompt: str, history: List[dict], content: List[str]) -> str:
        raise NotImplementedError

    def build_prompt(self, question: str, content: List[str], history: List[dict] = None) -> str:
        context = '\n'.join(content or [])
        return f'Context:\n{context}\n\nQuestion:\n{question}\nAnswer:'
