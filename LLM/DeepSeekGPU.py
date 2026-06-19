import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .BaseLLM import BaseLLM

class DeepSeekGPU(BaseLLM):

    def __init__(self, model_name="deepseek-ai/deepseek-llm-7b-chat"):
        self.model_name = model_name

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True
        )

    def generate(self, prompt, history=None, content=None):

        full_prompt = self.build_prompt(prompt, content, history)

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7
        )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def build_prompt(self, question, content, history):
        context = "\n".join(content) if content else ""
        return f"Context:\n{context}\n\nQuestion:\n{question}\nAnswer:"