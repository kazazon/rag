import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class AnomalyDetector:

    def compute(self, embeddings):
        """
        embeddings: List[np.array]
        return: anomaly score list
        """
        if len(embeddings) < 2:
            return [0.0] * len(embeddings)

        sim_matrix = cosine_similarity(embeddings)
        scores = []

        for i in range(len(embeddings)):
            neighbors = np.delete(sim_matrix[i], i)
            density = np.mean(neighbors)
            anomaly = 1 - density
            scores.append(float(anomaly))

        return scores