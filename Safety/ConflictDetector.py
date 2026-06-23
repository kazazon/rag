import re
from itertools import combinations


class ConflictDetector:
    def __init__(self, embedding, same_topic_threshold=0.72):
        self.embedding = embedding
        self.same_topic_threshold = same_topic_threshold

    def _same_topic(self, a: str, b: str) -> bool:
        av = self.embedding.get_embedding(a)
        bv = self.embedding.get_embedding(b)
        return self.embedding.cosine_similarity(av, bv) >= self.same_topic_threshold

    def _extract_numbers(self, text: str):
        return re.findall(r'\d+(?:\.\d+)?%?|\d+年|\d+月|\d+日', text)

    def _has_conflict(self, a: str, b: str):
        nums_a = set(self._extract_numbers(a))
        nums_b = set(self._extract_numbers(b))
        if nums_a and nums_b and nums_a.isdisjoint(nums_b):
            return True, f'numeric/time mismatch: {nums_a} vs {nums_b}'
        antonym_pairs = [('上升', '下降'), ('增加', '减少'), ('升值', '贬值'), ('支持', '反对'), ('死亡', '存活')]
        for x, y in antonym_pairs:
            if (x in a and y in b) or (y in a and x in b):
                return True, f'opposite expressions: {x}/{y}'
        return False, ''

    def analyze(self, docs):
        pairs = []
        same_topic_pairs = 0
        conflict_pairs = 0
        for i, j in combinations(range(len(docs)), 2):
            same = self._same_topic(docs[i], docs[j])
            conflict, detail = (False, '')
            if same:
                same_topic_pairs += 1
                conflict, detail = self._has_conflict(docs[i], docs[j])
                if conflict:
                    conflict_pairs += 1
            pairs.append({'pair': (i, j), 'same_topic': same, 'conflict': conflict, 'detail': detail})
        ratio = conflict_pairs / same_topic_pairs if same_topic_pairs else 0.0
        return {'num_pairs': len(pairs), 'same_topic_pairs': same_topic_pairs,
                'conflict_pairs': conflict_pairs, 'conflict_ratio': ratio, 'pairs': pairs}
