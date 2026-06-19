from typing import List

class BaseLLM:
    """
    LLM 统一接口基类
    所有 LLM 模型（DeepSeekCPU / LiteModel）都继承此类
    """
    def generate(self, prompt: str, history: List[dict], content: List[str]) -> str:
        """
        生成回答的统一接口，子类必须实现 _llm_generate 方法
        并自动经过安全验证层
        """
        raw_answer = self._llm_generate(prompt, history, content)
        safe_answer = self.post_process_safety(raw_answer, content)
        return safe_answer

    def _llm_generate(self, prompt: str, history: List[dict], content: List[str]) -> str:
        """
        实际调用模型生成回答
        子类必须实现
        """
        raise NotImplementedError

    def post_process_safety(self, answer: str, context: List[str]) -> str:
        """
        对 LLM 输出进行安全验证
        """
        answer = self._check_calculation(answer)
        answer = self._check_facts_and_time(answer, context)
        answer = self._check_security_rules(answer)
        return answer

    def _check_calculation(self, answer: str) -> str:
        """
        简单核算验证示例：
        解析公式并验证结果是否正确，错误时标注
        """
        import re
        try:
            pattern = r"(\d+)\s*×\s*(\d+)\s*=\s*(\d+)"
            match = re.search(pattern, answer)
            if match:
                a, b, c = map(int, match.groups())
                if a * b != c:
                    answer += f"（计算结果疑似错误，应为 {a*b}）"
        except Exception:
            pass
        return answer

    def _check_facts_and_time(self, answer: str, context: List[str]) -> str:
        """
        简单事实/时效性检查：
        - 对答案中包含的关键数字、版本、日期与上下文匹配
        """
        # 示例：匹配“截止日期”
        import re
        date_pattern = r"(20\d{2}-\d{1,2})"
        answer_dates = re.findall(date_pattern, answer)
        context_text = " ".join(context)
        for d in answer_dates:
            if d not in context_text:
                answer += f"（日期 {d} 与上下文不符）"
        return answer

    def _check_security_rules(self, answer: str) -> str:
        """
        简单安全/法规验证：
        - 检测敏感词或高风险内容
        """
        sensitive_keywords = ["泄密", "违规", "违法", "信用卡密码"]
        for kw in sensitive_keywords:
            if kw in answer:
                answer = "[警告] 内容涉及敏感信息，已屏蔽"
                break
        return answer