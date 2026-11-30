from models.base import BaseModel


class KNN(BaseModel):
    def __init__(self, n_neighbors=5, task="classification", class_weight=None):
        self.n_neighbors = n_neighbors
        self.task = task
        self.class_weight = class_weight

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError
