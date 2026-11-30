from models.base import BaseModel


class NaiveBayes(BaseModel):
    def __init__(self, class_weight=None):
        self.class_weight = class_weight

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError
