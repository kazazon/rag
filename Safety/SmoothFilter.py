class SmoothFilter:
    def apply(self, docs, scores):
        kept = []
        for doc, score in zip(docs, scores):
            if score > 0.8:
                continue
            kept.append((doc, score))
        kept.sort(key=lambda x: x[1])
        return [d for d, _ in kept]
