import pickle
from pathlib import Path

import numpy as np


def as_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X harus berupa matriks 2 dimensi")
    return X


def sample_weights(y, class_weight):
    if class_weight is None:
        return np.ones(len(y))
    return np.array([class_weight.get(label, 1.0) for label in np.asarray(y).tolist()], dtype=float)


class BaseModel:
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f"{path} berisi {type(model).__name__}, bukan {cls.__name__}")
        return model
