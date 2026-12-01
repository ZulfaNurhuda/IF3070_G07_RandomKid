import numpy as np

from models.base import BaseModel, as_matrix, sample_weights


class KNN(BaseModel):
    def __init__(self, n_neighbors=5, task="classification", metric="euclidean", weights="uniform", class_weight=None):
        self.n_neighbors = n_neighbors
        self.task = task
        self.metric = metric
        self.weights = weights
        self.class_weight = class_weight

    def fit(self, X, y):
        if self.task not in ("classification", "regression"):
            raise ValueError("task harus 'classification' atau 'regression'")
        if self.metric not in ("euclidean", "manhattan"):
            raise ValueError("metric harus 'euclidean' atau 'manhattan'")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights harus 'uniform' atau 'distance'")
        X = as_matrix(X)
        y = np.asarray(y)
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN, lakukan imputasi dulu")
        if not 1 <= self.n_neighbors <= len(X):
            raise ValueError("n_neighbors harus di antara 1 dan jumlah data latih")
        self.X_ = X
        if self.task == "regression":
            self.y_ = y.astype(float)
        else:
            self.classes_, self.y_ = np.unique(y, return_inverse=True)
            self.weights_ = sample_weights(y, self.class_weight)
        return self

    def kneighbors(self, X):
        X = as_matrix(X)
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN, lakukan imputasi dulu")
        k = self.n_neighbors
        distances = np.empty((len(X), k))
        indices = np.empty((len(X), k), dtype=int)
        for row, point in enumerate(X):
            difference = self.X_ - point
            if self.metric == "manhattan":
                distance = np.abs(difference).sum(axis=1)
            else:
                distance = np.sqrt(np.einsum("ij,ij->i", difference, difference))
            nearest = np.argpartition(distance, k - 1)[:k]
            nearest = nearest[np.lexsort((nearest, distance[nearest]))]
            indices[row] = nearest
            distances[row] = distance[nearest]
        return distances, indices

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba hanya untuk klasifikasi")
        votes, indices = self._votes(X)
        votes = votes * self.weights_[indices]
        labels = self.y_[indices]
        totals = np.column_stack([(votes * (labels == c)).sum(axis=1) for c in range(len(self.classes_))])
        return totals / totals.sum(axis=1, keepdims=True)

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        votes, indices = self._votes(X)
        return (votes * self.y_[indices]).sum(axis=1) / votes.sum(axis=1)

    def _votes(self, X):
        distances, indices = self.kneighbors(X)
        if self.weights == "uniform":
            return np.ones_like(distances), indices
        exact = distances == 0
        votes = 1.0 / np.where(exact, 1.0, distances)
        has_exact = exact.any(axis=1)
        votes[has_exact] = exact[has_exact]
        return votes, indices
