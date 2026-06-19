from typing import List
from transformers import pipeline
from .BaseLLM import BaseLLM

class LiteModel(BaseLLM):
    def __init__(self, model_name: str = "microsoft/DialoGPT-small"):
        self.model_name = model_name
        self.pipeline = None
        self.load_model()

    def load_model(self):
        self.pipeline = pipeline(
            "text-generation",
            model=self.model_name,
            tokenizer=self.model_name,
            device=-1,
            torch_dtype="float32"
        )

    def _llm_generate(self, prompt: str, history: List[dict], content: List[str]) -> str:
        formatted_context = "\n".join([f"[上下文{idx+1}] {c}" for idx, c in enumerate(content)])
        conversation_history = ""
        for msg in history:
            role = "用户" if msg["role"] == "user" else "助手"
            conversation_history += f"{role}: {msg['content']}\n"

        full_prompt = f"{formatted_context}\n{conversation_history}用户: {prompt}\n助手:"

        result = self.pipeline(
            full_prompt,
            max_new_tokens=200,
            temperature=0.1,
            do_sample=True,
            pad_token_id=self.pipeline.tokenizer.eos_token_id
        )
        text = result[0]['generated_text'].replace(full_prompt, "").strip()
        return text