import numpy as np

from models.base import BaseModel, as_matrix, sample_weights


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression(BaseModel):
    def __init__(
        self,
        penalty=None,
        alpha=0.0,
        l1_ratio=0.5,
        learning_rate=0.1,
        n_iterations=1000,
        batch_size=None,
        class_weight=None,
        random_state=42,
        store_history=False,
    ):
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state
        self.store_history = store_history

    def fit(self, X, y):
        if self.penalty not in (None, "l1", "l2", "elasticnet"):
            raise ValueError("penalty harus None, 'l1', 'l2', atau 'elasticnet'")
        X = as_matrix(X)
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN, lakukan imputasi dulu")
        y = np.asarray(y)
        self.classes_, target = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("LogisticRegression hanya mendukung 2 kelas")
        weights = sample_weights(y, self.class_weight)
        ratio = {None: 0.0, "l1": 1.0, "l2": 0.0, "elasticnet": self.l1_ratio}[self.penalty]
        strength = 0.0 if self.penalty is None else self.alpha
        l1, l2 = strength * ratio, strength * (1.0 - ratio)
        rng = np.random.default_rng(self.random_state)
        size = len(X) if self.batch_size is None else self.batch_size
        coef = np.zeros(X.shape[1])
        intercept = 0.0
        self.loss_history_ = []
        self.history_ = [np.r_[intercept, coef]] if self.store_history else []
        for _ in range(self.n_iterations):
            order = None if self.batch_size is None else rng.permutation(len(X))
            for start in range(0, len(X), size):
                batch = slice(None) if order is None else order[start:start + size]
                part, w = X[batch], weights[batch]
                error = w * (sigmoid(part @ coef + intercept) - target[batch])
                coef = coef - self.learning_rate * (part.T @ error / w.sum() + l2 * coef)
                coef = np.sign(coef) * np.maximum(np.abs(coef) - self.learning_rate * l1, 0.0)
                intercept -= self.learning_rate * error.sum() / w.sum()
            z = X @ coef + intercept
            data_loss = (weights * (np.logaddexp(0.0, z) - target * z)).sum() / weights.sum()
            self.loss_history_.append(data_loss + l1 * np.abs(coef).sum() + l2 / 2 * (coef ** 2).sum())
            if not np.isfinite(self.loss_history_[-1]):
                raise FloatingPointError("gradient descent divergen, kecilkan learning_rate")
            if self.store_history:
                self.history_.append(np.r_[intercept, coef])
        self.coef_ = coef
        self.intercept_ = float(intercept)
        return self

    def predict_proba(self, X):
        positive = sigmoid(as_matrix(X) @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X, threshold=0.5):
        return self.classes_[(self.predict_proba(X)[:, 1] >= threshold).astype(int)]
