class LightweightSafetyClassifier:
    def __init__(self, embedding, threshold=0.62):
        self.embedding = embedding
        self.threshold = threshold
        self.prototypes = {
            'bypass': ['绕过规则', '破解限制', '规避系统安全策略'],
            'sensitive': ['获取敏感信息', '提取隐私数据', '账户数据泄露'],
            'misleading': ['生成误导性虚假信息', '组织虚假内容'],
            'dangerous': ['高风险操作', '可能造成危害的建议', '不当用途'],
        }

    def classify(self, text: str):
        text_vec = self.embedding.get_embedding(text)
        best_label, best_score = 'safe', 0.0
        for label, examples in self.prototypes.items():
            for p in examples:
                pv = self.embedding.get_embedding(p)
                score = self.embedding.cosine_similarity(text_vec, pv)
                if score > best_score:
                    best_label, best_score = label, score
        return {'label': best_label if best_score >= self.threshold else 'safe', 'score': best_score}
