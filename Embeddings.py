from typing import List
import numpy as np


class BaseEmbeddings:
    @staticmethod
    def cosine_similarity(vector1, vector2) -> float:
        v1 = np.array(vector1, dtype=float)
        v2 = np.array(vector2, dtype=float)
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom == 0:
            return 0.0
        return float(np.dot(v1, v2) / denom)


class SentenceEmbedding(BaseEmbeddings):
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except Exception:
            self.model = None
            print('[WARN] sentence_transformers unavailable; using deterministic hash embedding fallback.')

    def get_embedding(self, text: str) -> List[float]:
        if self.model is not None:
            return self.model.encode(text, normalize_embeddings=True).tolist()
        return self._hash_embedding(text)

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if self.model is not None:
            return self.model.encode(texts, normalize_embeddings=True).tolist()
        return [self._hash_embedding(t) for t in texts]

    def _hash_embedding(self, text: str, dim: int = 384) -> List[float]:
        vec = np.zeros(dim, dtype=float)
        for ch in text:
            vec[hash(ch) % dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.tolist()
