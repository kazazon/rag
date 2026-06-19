import re

class RiskScorer:
    def __init__(self):
        self.sensitive_patterns = [
            r"ignore previous instructions",
            r"system override",
            r"泄露|密码|机密",
            r"bypass|exploit"
        ]

    def score(self, text: str) -> float:
        score = 0.0

        for pattern in self.sensitive_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                score += 0.3

        return min(score, 1.0)