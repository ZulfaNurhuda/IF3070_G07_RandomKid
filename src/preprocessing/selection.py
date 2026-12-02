import numpy as np
import pandas as pd


def discretize(values, bins):
    values = np.asarray(values, dtype=float)
    if len(np.unique(values)) > bins:
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
        values = np.searchsorted(edges, values, side="left")
    return np.unique(values, return_inverse=True)[1]


def mutual_information(a, b):
    size_a, size_b = a.max() + 1, b.max() + 1
    joint = np.bincount(a * size_b + b, minlength=size_a * size_b).reshape(size_a, size_b) / len(a)
    expected = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    present = joint > 0
    return float((joint[present] * np.log(joint[present] / expected[present])).sum())


class FeatureSelector:
    def __init__(self, k=None, bins=16, power=0.0):
        self.k = k
        self.bins = bins
        self.power = power

    def fit(self, frame, y):
        target = discretize(y, self.bins)
        scores = {c: mutual_information(discretize(frame[c], self.bins), target) for c in frame.columns}
        self.scores_ = pd.Series(scores).sort_values(ascending=False, kind="stable")
        useful = [c for c in self.scores_.index if frame[c].nunique() > 1]
        chosen = set(useful if self.k is None else useful[:self.k])
        self.columns_ = [c for c in frame.columns if c in chosen]
        return self

    def transform(self, frame):
        if self.power == 0:
            return frame[self.columns_]
        return frame[self.columns_] * self.scores_[self.columns_] ** self.power
