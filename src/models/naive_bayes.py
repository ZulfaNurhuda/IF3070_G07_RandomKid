import numpy as np

from models.base import BaseModel, as_matrix, sample_weights


def information(a, b, weights, size_a, size_b):
    joint = np.bincount(a * size_b + b, weights=weights, minlength=size_a * size_b).reshape(size_a, size_b)
    joint = joint / joint.sum()
    expected = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    present = joint > 0
    return float((joint[present] * np.log(joint[present] / expected[present])).sum())


class NaiveBayes(BaseModel):
    def __init__(
        self,
        k=0,
        alpha=1.0,
        var_smoothing=1e-9,
        max_categories=10,
        n_bins=5,
        m_estimate=1.0,
        class_weight=None,
    ):
        self.k = k
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.max_categories = max_categories
        self.n_bins = n_bins
        self.m_estimate = m_estimate
        self.class_weight = class_weight

    def fit(self, X, y):
        if self.k < 0:
            raise ValueError("k tidak boleh negatif")
        X = as_matrix(X)
        y = np.asarray(y)
        self.classes_, labels = np.unique(y, return_inverse=True)
        weights = sample_weights(y, self.class_weight)
        n_classes = len(self.classes_)
        totals = np.bincount(labels, weights=weights, minlength=n_classes)
        self.log_prior_ = np.log(totals / totals.sum())
        self.n_features_ = X.shape[1]
        self._fit_bins(X)
        codes = self._encode(X)
        self.mutual_information_ = np.array([
            information(codes[:, i], labels, weights, self.cardinality_[i], n_classes)
            for i in range(self.n_features_)
        ])
        self.order_ = np.argsort(-self.mutual_information_, kind="stable")
        self.parents_ = [[] for _ in range(self.n_features_)]
        if self.k == 0:
            self._fit_independent(X, labels, weights)
        else:
            self._fit_structure(codes, labels, weights)
            self._fit_tables(codes, labels, weights)
        return self

    def predict_proba(self, X):
        X = as_matrix(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("jumlah fitur berbeda dengan data latih")
        log_posterior = np.tile(self.log_prior_, (len(X), 1))
        if self.k == 0:
            self._add_independent(X, log_posterior)
        else:
            codes = self._encode(X)
            for feature in range(self.n_features_):
                combination = self._combine(codes, self.parents_[feature])
                log_posterior += self.tables_[feature][:, combination, codes[:, feature]].T
        log_posterior -= log_posterior.max(axis=1, keepdims=True)
        proba = np.exp(log_posterior)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def _fit_bins(self, X):
        self.categorical_ = []
        self.values_ = []
        self.cardinality_ = []
        for column in X.T:
            known = column[~np.isnan(column)]
            unique = np.unique(known)
            categorical = len(unique) <= self.max_categories
            if categorical:
                values, size = unique, len(unique)
            else:
                values = np.unique(np.quantile(known, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                size = len(values) + 1
            self.categorical_.append(categorical)
            self.values_.append(values)
            self.cardinality_.append(size + 1)

    def _match(self, column, values):
        if len(values) == 0:
            return np.zeros(len(column), dtype=np.int64), np.zeros(len(column), dtype=bool)
        code = np.clip(np.searchsorted(values, column), 0, len(values) - 1)
        return code, values[code] == column

    def _encode(self, X):
        codes = np.empty(X.shape, dtype=np.int64)
        for i, column in enumerate(X.T):
            unknown = self.cardinality_[i] - 1
            if self.categorical_[i]:
                code, found = self._match(column, self.values_[i])
                code = np.where(found, code, unknown)
            else:
                code = np.searchsorted(self.values_[i], column, side="left")
            codes[:, i] = np.where(np.isnan(column), unknown, code)
        return codes

    def _fit_independent(self, X, labels, weights):
        n_classes = len(self.classes_)
        epsilon = self.var_smoothing * np.nanvar(X, axis=0).max()
        self.likelihood_ = []
        for i, column in enumerate(X.T):
            known = ~np.isnan(column)
            if self.categorical_[i]:
                counts = np.zeros((n_classes, len(self.values_[i])))
                code, _ = self._match(column[known], self.values_[i])
                np.add.at(counts, (labels[known], code), weights[known])
                smoothed = counts + self.alpha
                self.likelihood_.append(np.log(smoothed / smoothed.sum(axis=1, keepdims=True)))
                continue
            mean = np.zeros(n_classes)
            variance = np.zeros(n_classes)
            for c in range(n_classes):
                take = known & (labels == c)
                if not take.any():
                    take = known
                mean[c] = np.average(column[take], weights=weights[take])
                variance[c] = np.average((column[take] - mean[c]) ** 2, weights=weights[take])
            self.likelihood_.append((mean, variance + epsilon))

    def _add_independent(self, X, log_posterior):
        for i, column in enumerate(X.T):
            if self.categorical_[i]:
                code, found = self._match(column, self.values_[i])
                if found.any():
                    log_posterior[found] += self.likelihood_[i][:, code[found]].T
                continue
            known = ~np.isnan(column)
            mean, variance = self.likelihood_[i]
            difference = column[known][:, None] - mean
            log_posterior[known] += -0.5 * (np.log(2 * np.pi * variance) + difference ** 2 / variance)

    def _fit_structure(self, codes, labels, weights):
        self.conditional_information_ = np.zeros((self.n_features_, self.n_features_))
        members = [np.flatnonzero(labels == c) for c in range(len(self.classes_))]
        share = [weights[m].sum() / weights.sum() for m in members]
        ranked = self.order_.tolist()
        for position, child in enumerate(ranked):
            earlier = ranked[:position]
            for parent in earlier:
                value = sum(
                    p * information(
                        codes[m, parent], codes[m, child], weights[m],
                        self.cardinality_[parent], self.cardinality_[child],
                    )
                    for p, m in zip(share, members)
                )
                self.conditional_information_[parent, child] = value
                self.conditional_information_[child, parent] = value
            earlier.sort(key=lambda parent: -self.conditional_information_[parent, child])
            self.parents_[child] = earlier[:self.k]

    def _combine(self, codes, parents):
        combination = np.zeros(len(codes), dtype=np.int64)
        for parent in parents:
            combination = combination * self.cardinality_[parent] + codes[:, parent]
        return combination

    def _fit_tables(self, codes, labels, weights):
        n_classes = len(self.classes_)
        self.tables_ = []
        for feature in range(self.n_features_):
            parents = self.parents_[feature]
            size = self.cardinality_[feature]
            combos = int(np.prod([self.cardinality_[p] for p in parents]))
            flat = (labels * combos + self._combine(codes, parents)) * size + codes[:, feature]
            counts = np.bincount(flat, weights=weights, minlength=n_classes * combos * size)
            counts = counts.reshape(n_classes, combos, size)
            marginal = counts.sum(axis=1) + self.alpha
            marginal /= marginal.sum(axis=1, keepdims=True)
            smoothed = counts + self.m_estimate * marginal[:, None, :]
            self.tables_.append(np.log(smoothed / smoothed.sum(axis=2, keepdims=True)))
