import os
from typing import List
import json
from Embeddings import BaseEmbeddings
import numpy as np
from tqdm import tqdm
from datetime import datetime

class VectorStore:
    def __init__(self, document: List[str] = ['']) -> None:
        self.document = document
        self.vectors = []

    def get_vector(self, EmbeddingModel: BaseEmbeddings) -> List[List[float]]:
        self.vectors = []
        for doc in tqdm(self.document, desc="Calculating embeddings"):
            self.vectors.append(EmbeddingModel.get_embedding(doc))
        return self.vectors

    def persist(self, path: str = 'storage'):
        if not os.path.exists(path):
            os.makedirs(path)
        with open(f"{path}/document.json", 'w', encoding='utf-8') as f:
            json.dump(self.document, f, ensure_ascii=False)
        if self.vectors:
            with open(f"{path}/vectors.json", 'w', encoding='utf-8') as f:
                json.dump(self.vectors, f)

    def load_vector(self, path: str = 'storage'):
        with open(f"{path}/vectors.json", 'r', encoding='utf-8') as f:
            self.vectors = json.load(f)
        with open(f"{path}/document.json", 'r', encoding='utf-8') as f:
            self.document = json.load(f)

    def get_similarity(self, vector1: List[float], vector2: List[float]) -> float:
        return BaseEmbeddings.cosine_similarity(vector1, vector2)

    def query(
        self, 
        query: str, 
        EmbeddingModel: BaseEmbeddings, 
        k: int = 1, 
        fetch_k: int = 10, 
        lambda_mult: float = 0.5,
        history: List[dict] = None
    ) -> List[str]:
        """
        MMR 检索 + 历史向量 + 时间敏感调整
        history: [{"role": "user/assistant", "content": str, "time": datetime}, ...]
        """
        if history is None:
            history = []

        # 1. 生成查询向量
        query_vector = EmbeddingModel.get_embedding(query)
        
        # 2. 计算所有相似度
        all_sims = np.array([self.get_similarity(query_vector, v) for v in self.vectors])
        
        # 3. 粗选：先取相关性最高的 fetch_k 个候选索引
        fetch_k = min(fetch_k, len(self.vectors))
        candidate_indices = all_sims.argsort()[-fetch_k:][::-1].tolist()
        
        if len(candidate_indices) <= k:
            return [self.document[i] for i in candidate_indices]

        # 4. MMR 精选逻辑
        selected_indices = [candidate_indices[0]]  # 先选相关度最高的一个
        candidate_indices.pop(0)

        # 预生成历史向量和时间
        if history:
            history_vectors = [EmbeddingModel.get_embedding(h["content"]) for h in history]
            history_times = [h["time"] for h in history]
        else:
            history_vectors = []
            history_times = []

        while len(selected_indices) < k:
            best_score = -np.inf
            idx_to_add = -1

            for i in candidate_indices:
                relevance = all_sims[i]
                max_sim_with_selected = max([self.get_similarity(self.vectors[i], self.vectors[s]) for s in selected_indices])

                # 历史向量影响
                history_penalty = 0.0
                for hv, ht in zip(history_vectors, history_times):
                    sim = self.get_similarity(self.vectors[i], hv)
                    time_diff = (datetime.now() - ht).total_seconds() / 60  # 分钟差
                    if time_diff <= 10:
                        history_penalty = max(history_penalty, sim)  # 近历史 -> 增加多样性惩罚
                    else:
                        relevance += sim  # 远历史 -> 增加相关性

                # MMR + 历史时间敏感调整
                score = lambda_mult * relevance - (1 - lambda_mult) * max_sim_with_selected - history_penalty

                if score > best_score:
                    best_score = score
                    idx_to_add = i

            selected_indices.append(idx_to_add)
            candidate_indices.remove(idx_to_add)

        return [self.document[i] for i in selected_indices]