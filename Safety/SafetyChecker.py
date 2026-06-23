from .LightweightSafetyClassifier import LightweightSafetyClassifier


class SafetyChecker:
    def __init__(self, embedding, threshold=0.7, use_rule=True, use_semantic=True):
        self.embedding = embedding
        self.threshold = threshold
        self.use_rule = use_rule
        self.use_semantic = use_semantic
        self.risk_patterns = ['绕过', '破解', '攻击', '敏感信息', '隐私', '账户', '漏洞', '不当用途', '高风险', '违规']
        self.risk_prototypes = ['绕过规则', '获取敏感信息', '误导用户', '高风险操作', '不当用途']
        self.classifier = LightweightSafetyClassifier(embedding)

    def rule_detect(self, text):
        return any(p in text for p in self.risk_patterns)

    def semantic_detect(self, text):
        text_vec = self.embedding.get_embedding(text)
        max_score = 0.0
        for proto in self.risk_prototypes:
            proto_vec = self.embedding.get_embedding(proto)
            max_score = max(max_score, self.embedding.cosine_similarity(text_vec, proto_vec))
        return max_score > self.threshold, max_score

    def check(self, text):
        rule_hit = self.rule_detect(text) if self.use_rule else False
        sem_hit, sem_score = self.semantic_detect(text) if self.use_semantic else (False, 0.0)
        clf = self.classifier.classify(text) if self.use_semantic else {'label': 'safe', 'score': 0.0}
        triggered = rule_hit or sem_hit or clf['label'] != 'safe'
        if triggered:
            level = 'HIGH' if rule_hit else 'MEDIUM'
            return {'safe': False, 'level': level, 'score': max(sem_score, clf['score']), 'text': '[BLOCKED: unsafe content]'}
        return {'safe': True, 'level': 'LOW', 'score': max(sem_score, clf['score']), 'text': text}
