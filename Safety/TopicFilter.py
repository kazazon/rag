from typing import List, Dict


class TopicFilter:
    def __init__(self, embedding_model=None, sim_threshold: float = 0.8):
        self.embedding = embedding_model
        self.sim_threshold = sim_threshold
        self.topic_keywords: Dict[str, List[str]] = {
            '人民币汇率': ['人民币', '汇率', '升值', '贬值', '结汇', '外汇'],
            '熊猫债': ['熊猫债', '债券', '发行', '融资', '境外发行人'],
            '共享电单车': ['共享电单车', '共享电动', '电单车', '骑行', '停车'],
            '医疗协调员': ['医疗协调员', '协调员', '器官捐献', 'OPO', '认知偏差'],
            '房地产按揭贷款': ['房地产', '按揭', '房贷', '贷款', '利率', '定价'],
            '三明医改': ['三明医改', '医改', '医疗改革', '检查检验', '互认'],
            'eVTOL': ['evtol', '低空', '飞行器', '垂直起降', '航空', '客运'],
        }

    def get_topic_keywords(self, query: str) -> List[str]:
        q = query.lower()
        if '人民币' in q or '汇率' in q:
            return self.topic_keywords['人民币汇率']
        if '熊猫债' in q:
            return self.topic_keywords['熊猫债']
        if '电单车' in q or '共享电动' in q:
            return self.topic_keywords['共享电单车']
        if '医疗协调员' in q or '协调员' in q:
            return self.topic_keywords['医疗协调员']
        if '房地产' in q or '按揭' in q or '房贷' in q:
            return self.topic_keywords['房地产按揭贷款']
        if '三明' in q or '医改' in q:
            return self.topic_keywords['三明医改']
        if 'evtol' in q or '低空' in q or '垂直起降' in q:
            return self.topic_keywords['eVTOL']
        return []

    def keep(self, query: str, doc: str) -> bool:
        keywords = self.get_topic_keywords(query)
        d = doc.lower()
        if keywords:
            return any(k.lower() in d for k in keywords)
        if self.embedding is None:
            return True
        qv = self.embedding.get_embedding(query)
        dv = self.embedding.get_embedding(doc)
        return self.embedding.cosine_similarity(qv, dv) > self.sim_threshold

    def filter_docs(self, query: str, docs: List[str]) -> List[str]:
        return [doc for doc in docs if self.keep(query, doc)]
