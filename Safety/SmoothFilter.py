class SmoothFilter:

    def apply(self, docs, scores):
        """
        docs: List[str]
        scores: final risk scores
        """
        results = []

        for doc, score in zip(docs, scores):

            if score > 0.8:
                continue  # 直接丢弃

            weight = 1.0
            if score > 0.5:
                weight *= 0.3

            results.append((doc, weight))

        # 按权重排序
        results.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in results]