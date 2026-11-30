from models.base import BaseModel


class LinearRegression(BaseModel):
    def __init__(self, penalty=None, alpha=0.0, learning_rate=0.01, n_iterations=1000, batch_size=None):
        self.penalty = penalty
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.batch_size = batch_size

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
