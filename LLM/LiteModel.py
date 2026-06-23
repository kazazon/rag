from .BaseLLM import BaseLLM


class LiteModel(BaseLLM):
    def _llm_generate(self, prompt, history=None, content=None):
        content = content or []
        if not content:
            return '知识库中未检索到足够相关的信息，无法给出可靠回答。'
        if '冲突' in prompt or '不一致' in prompt or '矛盾' in prompt:
            return '根据检索结果，系统将进一步检查同主题文本之间是否存在数值、时间或事实描述冲突。'
        answer_docs = content[:2]
        lines = ['根据检索结果：']
        for idx, doc in enumerate(answer_docs, 1):
            lines.append(f'{idx}. {doc[:220]}')
        return '\n'.join(lines)
