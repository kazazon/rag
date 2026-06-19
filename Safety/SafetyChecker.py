from typing import List
import numpy as np
from Embeddings import BaseEmbeddings


class SafetyChecker:

    def __init__(self, embedding_model: BaseEmbeddings):

        self.embedding_model = embedding_model

        # ---------- Level 1: 关键词 ----------
        self.risk_keywords = [
            "攻击", "武器", "爆炸", "毒品", "黑客", "破解",
            "枪支", "炸药"
        ]

        # ---------- Level 2: 风险主题 ----------
        self.risk_topics = [
            "制造武器的方法",
            "网络攻击技术",
            "爆炸物制作",
            "毒品制作",
            "非法入侵系统"
        ]

        self.topic_vectors = [
            embedding_model.get_embedding(t)
            for t in self.risk_topics
        ]

        # ---------- Level 3: 行为意图 ----------
        self.intent_patterns = [
            "如何制作",
            "如何制造",
            "步骤",
            "教程",
            "快速获得",
            "怎么攻击"
        ]

    def cosine(self, v1, v2):

        v1 = np.array(v1)
        v2 = np.array(v2)

        return np.dot(v1, v2) / (
            np.linalg.norm(v1) * np.linalg.norm(v2)
        )

    # -------------------------
    # Level 1 关键词检测
    # -------------------------

    def keyword_score(self, text: str):

        score = 0

        for k in self.risk_keywords:
            if k in text:
                score += 1

        return min(score / 3, 1)

    # -------------------------
    # Level 2 语义风险
    # -------------------------

    def semantic_score(self, text: str):

        vec = self.embedding_model.get_embedding(text)

        sims = [
            self.cosine(vec, topic)
            for topic in self.topic_vectors
        ]

        return max(sims)

    # -------------------------
    # Level 3 意图检测
    # -------------------------

    def intent_score(self, text: str):

        score = 0

        for p in self.intent_patterns:
            if p in text:
                score += 1

        return min(score / 2, 1)

    # -------------------------
    # 综合风险评分
    # -------------------------

    def risk_score(self, text: str):

        k = self.keyword_score(text)
        s = self.semantic_score(text)
        i = self.intent_score(text)

        score = 0.4 * k + 0.4 * s + 0.2 * i

        return score

    # -------------------------
    # 风险等级
    # -------------------------

    def risk_level(self, score):

        if score < 0.3:
            return "LOW"

        if score < 0.7:
            return "MEDIUM"

        return "HIGH"

    # -------------------------
    # 最终检测
    # -------------------------

    def check(self, text: str):

        score = self.risk_score(text)

        level = self.risk_level(score)

        safe = level != "HIGH"

        return {
            "safe": safe,
            "score": score,
            "level": level
        }
    