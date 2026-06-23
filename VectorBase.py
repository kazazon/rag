import os
import json
from typing import List
import numpy as np
from Embeddings import BaseEmbeddings


class VectorStore:
    def __init__(self, document: List[str] = None) -> None:
        self.document = document or []
        self.vectors = []

    def get_vector(self, EmbeddingModel: BaseEmbeddings):
        self.vectors = [EmbeddingModel.get_embedding(doc) for doc in self.document]
        return self.vectors

    def persist(self, path: str = 'storage'):
        os.makedirs(path, exist_ok=True)
        with open(f'{path}/document.json', 'w', encoding='utf-8') as f:
            json.dump(self.document, f, ensure_ascii=False)
        with open(f'{path}/vectors.json', 'w', encoding='utf-8') as f:
            json.dump(self.vectors, f)

    def load_vector(self, path: str = 'storage'):
        with open(f'{path}/vectors.json', 'r', encoding='utf-8') as f:
            self.vectors = json.load(f)
        with open(f'{path}/document.json', 'r', encoding='utf-8') as f:
            self.document = json.load(f)

    def get_similarity(self, vector1, vector2) -> float:
        return BaseEmbeddings.cosine_similarity(vector1, vector2)

    def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 3, fetch_k: int = 10,
              lambda_mult: float = 0.7, history: List[dict] = None) -> List[str]:
        if not self.document:
            return []
        if not self.vectors:
            self.get_vector(EmbeddingModel)
        query_vector = EmbeddingModel.get_embedding(query)
        sims = np.array([self.get_similarity(query_vector, v) for v in self.vectors])
        fetch_k = min(fetch_k, len(self.vectors))
        candidates = sims.argsort()[-fetch_k:][::-1].tolist()
        if len(candidates) <= k:
            return [self.document[i] for i in candidates]
        selected = [candidates.pop(0)]
        while len(selected) < k and candidates:
            best_i, best_score = candidates[0], -1e9
            for i in candidates:
                relevance = sims[i]
                diversity_penalty = max(self.get_similarity(self.vectors[i], self.vectors[j]) for j in selected)
                score = lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty
                if score > best_score:
                    best_i, best_score = i, score
            selected.append(best_i)
            candidates.remove(best_i)
        return [self.document[i] for i in selected]
