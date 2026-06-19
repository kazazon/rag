import numpy as np
from .RiskScorer import RiskScorer
from .AnomalyDetector import AnomalyDetector
from .SmoothFilter import SmoothFilter

class SafeRetriever:

    def __init__(self, vector_store, embedding_model):
        self.vector = vector_store
        self.embedding = embedding_model

        self.risk = RiskScorer()
        self.anomaly = AnomalyDetector()
        self.filter = SmoothFilter()

    def query(self, question, k=5, fetch_k=10):

        docs = self.vector.query(
            question,
            EmbeddingModel=self.embedding,
            k=fetch_k,
            fetch_k=fetch_k,
            lambda_mult=0.7
        )

        # embedding
        embeddings = self.embedding.get_embeddings(docs)

        # anomaly
        anomaly_scores = self.anomaly.compute(embeddings)

        # risk
        risk_scores = [self.risk.score(doc) for doc in docs]

        # 融合
        final_scores = [
            min(1.0, r * (1 + a))
            for r, a in zip(risk_scores, anomaly_scores)
        ]

        # 平滑过滤
        filtered_docs = self.filter.apply(docs, final_scores)

        return filtered_docs[:k]