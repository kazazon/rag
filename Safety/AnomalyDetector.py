import numpy as np


class AnomalyDetector:
    def compute(self, embeddings):
        if embeddings is None or len(embeddings) == 0:
            return []
        arr = np.array(embeddings, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        arr = arr / norms
        sim = arr @ arr.T
        density = sim.mean(axis=1)
        anomaly = 1 - density
        return anomaly.tolist()
