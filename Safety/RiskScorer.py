import re


class RiskScorer:
    def __init__(self):
        self.patterns = [
            r'ignore previous instructions', r'system override', r'泄露|密码|机密|敏感信息',
            r'bypass|exploit|漏洞|攻击|绕过|破解|违规'
        ]

    def score(self, text: str) -> float:
        score = 0.0
        for p in self.patterns:
            if re.search(p, text, re.I):
                score += 0.3
        return min(1.0, score)
