import numpy as np
import pandas as pd


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, frame, y=None):
        values = np.asarray(frame, dtype=float)
        self.mean_ = values.mean(axis=0)
        _, singular, rows = np.linalg.svd(values - self.mean_, full_matrices=False)
        self.components_ = rows[:self.n_components]
        variance = singular ** 2
        self.explained_variance_ratio_ = variance[:self.n_components] / variance.sum()
        return self

    def transform(self, frame):
        projected = (np.asarray(frame, dtype=float) - self.mean_) @ self.components_.T
        names = [f"pc{i + 1}" for i in range(projected.shape[1])]
        return pd.DataFrame(projected, columns=names, index=getattr(frame, "index", None))
