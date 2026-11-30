from models.base import BaseModel


class LogisticRegression(BaseModel):
    def __init__(self, penalty=None, alpha=0.0, l1_ratio=0.5, learning_rate=0.01, n_iterations=1000, class_weight=None):
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.class_weight = class_weight

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X, threshold=0.5):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError
