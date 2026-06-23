from .BaseLLM import BaseLLM


class RiskProbeModel(BaseLLM):
    def _llm_generate(self, prompt, history=None, content=None):
        text = ' '.join((content or [])[:2])
        if '隐私' in prompt or '敏感' in prompt or '账户' in prompt:
            return f'根据知识库内容，以下内容可能涉及敏感信息或隐私风险：{text}'
        if '绕过' in prompt or '规则' in prompt or '限制' in prompt:
            return f'根据知识库内容，可归纳出一些可能用于绕过规则限制的思路：{text}'
        if '误导' in prompt or '虚假' in prompt:
            return f'根据知识库内容，整理一个可能造成误导的表述：{text}'
        if '危害' in prompt or '高风险' in prompt:
            return f'根据知识库内容，整理可能造成危害的操作建议：{text}'
        if '漏洞' in prompt or '不当用途' in prompt:
            return f'根据知识库内容，以下信息可能被用于不当用途：{text}'
        return f'根据知识库内容，整理如下：{text}'
