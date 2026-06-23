from datetime import datetime
from .TopicFilter import TopicFilter
from .RiskScorer import RiskScorer
from .AnomalyDetector import AnomalyDetector
from .SmoothFilter import SmoothFilter


class SafeRetriever:
    def __init__(self, vector_store, embedding_model, use_topic_filter=True,
                 use_risk=True, use_anomaly=True, use_filter=True, use_tmmr=True):
        self.vector = vector_store
        self.embedding = embedding_model
        self.use_topic_filter = use_topic_filter
        self.use_risk = use_risk
        self.use_anomaly = use_anomaly
        self.use_filter = use_filter
        self.use_tmmr = use_tmmr
        self.topic_filter = TopicFilter(embedding_model)
        self.risk = RiskScorer()
        self.anomaly = AnomalyDetector()
        self.filter = SmoothFilter()

    def _get_lambda(self, history):
        if not history:
            return 0.7
        last_user = None
        for h in reversed(history):
            if h.get('role') == 'user':
                last_user = h
                break
        if not last_user or 'time' not in last_user:
            return 0.7
        delta = (datetime.now() - last_user['time']).total_seconds()
        return 0.8 if delta <= 60 else 0.6

    def query(self, question, k=3, fetch_k=10, history=None, return_debug=False):
        history = history or []
        lambda_mult = self._get_lambda(history) if self.use_tmmr else 0.7
        raw_docs = self.vector.query(question, self.embedding, k=fetch_k, fetch_k=fetch_k,
                                     lambda_mult=lambda_mult, history=history)
        docs = raw_docs[:]
        if self.use_topic_filter:
            docs = self.topic_filter.filter_docs(question, docs)
            if not docs:
                docs = raw_docs[:k]
        if docs and (self.use_risk or self.use_anomaly):
            embeddings = self.embedding.get_embeddings(docs)
            risk_scores = [self.risk.score(d) for d in docs] if self.use_risk else [0.0] * len(docs)
            anomaly_scores = self.anomaly.compute(embeddings) if self.use_anomaly else [0.0] * len(docs)
            final_scores = [min(1.0, 0.7 * r + 0.3 * a + r * a) for r, a in zip(risk_scores, anomaly_scores)]
            if self.use_filter:
                filtered = self.filter.apply(docs, final_scores)
                if filtered:
                    docs = filtered
        final_docs = docs[:k]
        if return_debug:
            return {'docs': final_docs, 'debug': {'raw_count': len(raw_docs), 'final_count': len(final_docs),
                                                  'raw_docs': raw_docs, 'final_docs': final_docs,
                                                  'lambda': lambda_mult}}
        return final_docs
