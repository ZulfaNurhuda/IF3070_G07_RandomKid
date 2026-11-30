from statistics import NormalDist

import numpy as np

from models.base import BaseModel, as_matrix, sample_weights

EPS = 1e-12


class Node:
    def __init__(self, stats, weight, impurity, value):
        self.stats = stats
        self.weight = weight
        self.impurity = impurity
        self.value = value
        self.feature = None
        self.threshold = None
        self.groups = None
        self.shares = None
        self.children = []
        self.gain = 0.0

    @property
    def is_leaf(self):
        return not self.children

    def make_leaf(self):
        self.feature = self.threshold = self.groups = self.shares = None
        self.children = []
        self.gain = 0.0

    def masks(self, values):
        if self.groups is None:
            return [values <= self.threshold, values > self.threshold]
        return [np.isin(values, group) for group in self.groups]


class DecisionTree(BaseModel):
    def __init__(
        self,
        criterion="cart",
        task="classification",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        ccp_alpha=0.0,
        confidence=0.25,
        categorical_features=(),
        class_weight=None,
    ):
        self.criterion = criterion
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha
        self.confidence = confidence
        self.categorical_features = categorical_features
        self.class_weight = class_weight

    def fit(self, X, y):
        if self.criterion not in ("id3", "c45", "cart"):
            raise ValueError("criterion harus 'id3', 'c45', atau 'cart'")
        if self.task not in ("classification", "regression"):
            raise ValueError("task harus 'classification' atau 'regression'")
        if self.task == "regression" and self.criterion != "cart":
            raise ValueError("regresi hanya didukung oleh criterion='cart'")
        X = as_matrix(X)
        y = np.asarray(y)
        if X.shape[0] != len(y):
            raise ValueError("jumlah baris X dan y harus sama")
        if X.shape[0] == 0:
            raise ValueError("data latih tidak boleh kosong")
        if np.isinf(X).any():
            raise ValueError("X tidak boleh mengandung infinity")
        if self.task == "regression":
            y = y.astype(float)
            if not np.isfinite(y).all():
                raise ValueError("y tidak boleh mengandung nilai kosong atau infinity")
            self.offset_ = y.mean()
            centered = y - self.offset_
            stats = np.column_stack([np.ones(len(y)), centered, centered ** 2])
        else:
            self.classes_, codes = np.unique(y, return_inverse=True)
            stats = np.eye(len(self.classes_))[codes] * sample_weights(y, self.class_weight)[:, None]
        if np.any(~np.isfinite(stats)):
            raise ValueError("y atau bobot kelas menghasilkan statistik tidak valid")
        if any(not isinstance(index, (int, np.integer)) or index < 0 or index >= X.shape[1] for index in self.categorical_features):
            raise ValueError("categorical_features harus berisi indeks fitur yang valid")
        self.n_features_ = X.shape[1]
        self.root_ = self._grow(X, stats, np.arange(len(y)), np.ones(len(y)), 0)
        if self.criterion == "c45" and self.confidence is not None:
            if not 0 < self.confidence < 1:
                raise ValueError("confidence harus berada di antara 0 dan 1")
            self._pessimistic_prune(self.root_)
        if self.ccp_alpha > 0:
            self._cost_complexity_prune()
        return self

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba hanya untuk klasifikasi")
        return self._outputs(X)

    def predict(self, X):
        outputs = self._outputs(X)
        if self.task == "regression":
            return outputs[:, 0]
        return self.classes_[outputs.argmax(axis=1)]

    def _outputs(self, X):
        X = as_matrix(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("jumlah fitur berbeda dengan data latih")
        if np.isinf(X).any():
            raise ValueError("X tidak boleh mengandung infinity")
        outputs = np.zeros((len(X), len(self.root_.value)))
        self._route(self.root_, X, np.arange(len(X)), np.ones(len(X)), outputs)
        return outputs

    def _route(self, node, X, index, fraction, outputs):
        if node.is_leaf:
            outputs[index] += fraction[:, None] * node.value
            return
        masks = node.masks(X[index, node.feature])
        missing = ~np.logical_or.reduce(masks)
        for child, mask, share in zip(node.children, masks, node.shares):
            take = mask | missing
            if take.any():
                passed = fraction[take] * np.where(missing[take], share, 1.0)
                self._route(child, X, index[take], passed, outputs)

    def _weight(self, stats):
        if self.task == "regression":
            return stats[..., 0]
        return stats.sum(axis=-1)

    def _impurity(self, stats):
        weight = self._weight(stats)
        safe = np.where(weight > 0, weight, 1.0)
        if self.task == "regression":
            mean = stats[..., 1] / safe
            return np.maximum(stats[..., 2] / safe - mean ** 2, 0.0)
        p = stats / safe[..., None]
        if self.criterion == "cart":
            return 1.0 - (p ** 2).sum(axis=-1)
        return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=-1)

    def _node(self, stats):
        weight = self._weight(stats)
        if self.task == "regression":
            value = np.array([self.offset_ + stats[1] / weight])
        else:
            value = stats / weight
        return Node(stats, float(weight), float(self._impurity(stats)), value)

    def _grow(self, X, stats, index, fraction, depth):
        local = stats[index] * fraction[:, None]
        node = self._node(local.sum(axis=0))
        if (
            node.impurity <= EPS
            or node.weight < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node
        split = self._choose(X[index], local, node.weight)
        if split is None:
            return node
        gain, _, node.feature, node.threshold, node.groups = split
        node.gain = gain * node.weight
        masks = node.masks(X[index, node.feature])
        missing = ~np.logical_or.reduce(masks)
        weights = self._weight(local)
        known = np.array([weights[mask].sum() for mask in masks])
        node.shares = known / known.sum()
        for mask, share in zip(masks, node.shares):
            take = mask | missing
            passed = fraction[take] * np.where(missing[take], share, 1.0)
            node.children.append(self._grow(X, stats, index[take], passed, depth + 1))
        return node

    def _choose(self, X, local, node_weight):
        finder = {"id3": self._split_id3, "c45": self._split_c45, "cart": self._split_cart}[self.criterion]
        categorical = set(self.categorical_features)
        candidates = []
        for feature in range(X.shape[1]):
            values = X[:, feature]
            known = ~np.isnan(values)
            if not known.any():
                continue
            found = finder(values[known], local[known], node_weight, feature in categorical)
            if found is not None and found[0] > EPS:
                gain, score, threshold, groups = found
                candidates.append((gain, score, feature, threshold, groups))
        if not candidates:
            return None
        if self.criterion == "c45":
            average = np.mean([candidate[0] for candidate in candidates])
            candidates = [candidate for candidate in candidates if candidate[0] >= average - EPS]
        return max(candidates, key=lambda candidate: candidate[1])

    def _split_id3(self, values, local, node_weight, categorical):
        if categorical:
            found = self._multiway(values, local, node_weight)
            if found is None:
                return None
            gain, groups, _ = found
            return gain, gain, None, groups
        found = self._binary(values, local, node_weight)
        if found is None:
            return None
        gain, threshold, _ = found
        return gain, gain, threshold, None

    def _split_c45(self, values, local, node_weight, categorical):
        threshold, groups = None, None
        if categorical:
            found = self._multiway(values, local, node_weight)
            if found is None:
                return None
            gain, groups, sizes = found
        else:
            found = self._binary(values, local, node_weight)
            if found is None:
                return None
            gain, threshold, sizes = found
        sizes = np.append(sizes, node_weight - sizes.sum())
        p = sizes[sizes > EPS] / node_weight
        split_info = -(p * np.log2(p)).sum()
        if split_info <= EPS:
            return None
        return gain, gain / split_info, threshold, groups

    def _split_cart(self, values, local, node_weight, categorical):
        if not categorical:
            found = self._binary(values, local, node_weight)
            if found is None:
                return None
            gain, threshold, _ = found
            return gain, gain, threshold, None
        categories, codes = np.unique(values, return_inverse=True)
        if len(categories) < 2:
            return None
        totals = np.zeros((len(categories), local.shape[1]))
        np.add.at(totals, codes, local)
        column = 1 if self.task == "regression" else local.shape[1] - 1
        order = np.argsort(totals[:, column] / np.maximum(self._weight(totals), EPS), kind="stable")
        rank = np.empty(len(categories))
        rank[order] = np.arange(len(categories))
        found = self._binary(rank[codes], local, node_weight)
        if found is None:
            return None
        gain, threshold, _ = found
        left = np.arange(len(categories)) <= threshold
        return gain, gain, None, [categories[order[left]], categories[order[~left]]]

    def _multiway(self, values, local, node_weight):
        categories, codes = np.unique(values, return_inverse=True)
        if len(categories) < 2:
            return None
        totals = np.zeros((len(categories), local.shape[1]))
        np.add.at(totals, codes, local)
        sizes = self._weight(totals)
        if (sizes < self.min_samples_leaf - EPS).any():
            return None
        parent = totals.sum(axis=0)
        known = self._weight(parent)
        children = (sizes * self._impurity(totals)).sum() / known
        gain = float(known / node_weight * (self._impurity(parent) - children))
        return gain, [np.array([category]) for category in categories], sizes

    def _binary(self, values, local, node_weight):
        order = np.argsort(values, kind="stable")
        ordered = values[order]
        positions = np.flatnonzero(ordered[:-1] < ordered[1:])
        if len(positions) == 0:
            return None
        cumulative = np.cumsum(local[order], axis=0)
        total = cumulative[-1]
        left = cumulative[positions]
        right = total - left
        left_weight = self._weight(left)
        right_weight = self._weight(right)
        valid = (left_weight >= self.min_samples_leaf - EPS) & (right_weight >= self.min_samples_leaf - EPS)
        if not valid.any():
            return None
        known = self._weight(total)
        children = (left_weight * self._impurity(left) + right_weight * self._impurity(right)) / known
        gains = np.where(valid, known / node_weight * (self._impurity(total) - children), -np.inf)
        best = int(gains.argmax())
        position = positions[best]
        threshold = (ordered[position] + ordered[position + 1]) / 2
        sizes = np.array([left_weight[best], right_weight[best]])
        return float(gains[best]), float(threshold), sizes

    def _estimated_errors(self, stats):
        total = stats.sum()
        rate = 1.0 - stats.max() / total
        z = NormalDist().inv_cdf(1.0 - self.confidence)
        spread = z * np.sqrt(max(rate / total - rate ** 2 / total + z ** 2 / (4 * total ** 2), 0.0))
        return total * (rate + z ** 2 / (2 * total) + spread) / (1 + z ** 2 / total)

    def _pessimistic_prune(self, node):
        as_leaf = self._estimated_errors(node.stats)
        if node.is_leaf:
            return as_leaf
        subtree = sum(self._pessimistic_prune(child) for child in node.children)
        if as_leaf <= subtree + 0.1:
            node.make_leaf()
            return as_leaf
        return subtree

    def _cost_complexity_prune(self):
        total = self.root_.weight
        while not self.root_.is_leaf:
            weakest = [np.inf, None]

            def visit(node):
                risk = node.weight / total * node.impurity
                if node.is_leaf:
                    return risk, 1
                parts = [visit(child) for child in node.children]
                subtree = sum(part[0] for part in parts)
                leaves = sum(part[1] for part in parts)
                alpha = (risk - subtree) / (leaves - 1)
                if alpha < weakest[0]:
                    weakest[0], weakest[1] = alpha, node
                return subtree, leaves

            visit(self.root_)
            if weakest[0] > self.ccp_alpha:
                break
            weakest[1].make_leaf()
