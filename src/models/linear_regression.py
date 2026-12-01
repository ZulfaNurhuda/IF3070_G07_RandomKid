import numpy as np

from models.base import BaseModel, as_matrix


class LinearRegression(BaseModel):
    def __init__(
        self,
        penalty=None,
        alpha=0.0,
        learning_rate=0.01,
        n_iterations=1000,
        batch_size=None,
        solver="gd",
        random_state=42,
    ):
        self.penalty = penalty
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.solver = solver
        self.random_state = random_state

    def fit(self, X, y):
        if self.penalty not in (None, "l1", "l2"):
            raise ValueError("penalty harus None, 'l1', atau 'l2'")
        if self.solver not in ("gd", "normal"):
            raise ValueError("solver harus 'gd' atau 'normal'")
        X = as_matrix(X)
        y = np.asarray(y, dtype=float)
        if np.isnan(X).any():
            raise ValueError("X mengandung NaN, lakukan imputasi dulu")
        self.loss_history_ = []
        l1 = self.alpha if self.penalty == "l1" else 0.0
        l2 = self.alpha if self.penalty == "l2" else 0.0
        if self.solver == "normal":
            return self._normal_equation(X, y, l2)
        coef, intercept = self._gradient_descent(X, y, l1, l2)
        self.coef_ = coef
        self.intercept_ = float(intercept)
        return self

    def predict(self, X):
        return as_matrix(X) @ self.coef_ + self.intercept_

    def _gradient_descent(self, X, y, l1, l2):
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        gram, cross = X.T @ X / n, X.T @ y / n
        means, target, square = X.mean(axis=0), y.mean(), (y ** 2).mean()
        coef = np.zeros(X.shape[1])
        intercept = target
        for _ in range(self.n_iterations):
            if self.batch_size is None:
                gradient = gram @ coef + means * intercept - cross
                bias = means @ coef + intercept - target
                coef, intercept = self._step(coef, intercept, gradient, bias, l1, l2)
            else:
                order = rng.permutation(n)
                for start in range(0, n, self.batch_size):
                    batch = order[start:start + self.batch_size]
                    part = X[batch]
                    error = part @ coef + intercept - y[batch]
                    gradient = part.T @ error / len(batch)
                    coef, intercept = self._step(coef, intercept, gradient, error.mean(), l1, l2)
            mse = coef @ gram @ coef + intercept ** 2 + square + 2 * (
                intercept * (means @ coef - target) - coef @ cross
            )
            loss = mse / 2 + l1 * np.abs(coef).sum() + l2 / 2 * (coef ** 2).sum()
            if not np.isfinite(loss):
                raise FloatingPointError("gradient descent divergen, kecilkan learning_rate")
            self.loss_history_.append(loss)
        return coef, intercept

    def _step(self, coef, intercept, gradient, bias, l1, l2):
        coef = coef - self.learning_rate * (gradient + l2 * coef)
        coef = np.sign(coef) * np.maximum(np.abs(coef) - self.learning_rate * l1, 0.0)
        return coef, intercept - self.learning_rate * bias

    def _normal_equation(self, X, y, l2):
        if self.penalty == "l1":
            raise ValueError("L1 tidak punya solusi normal equation, pakai solver='gd'")
        mean, target = X.mean(axis=0), y.mean()
        centered = X - mean
        if l2 > 0:
            gram = centered.T @ centered + len(X) * l2 * np.eye(X.shape[1])
            self.coef_ = np.linalg.solve(gram, centered.T @ (y - target))
        else:
            self.coef_ = np.linalg.lstsq(centered, y - target, rcond=None)[0]
        self.intercept_ = float(target - mean @ self.coef_)
        return self
