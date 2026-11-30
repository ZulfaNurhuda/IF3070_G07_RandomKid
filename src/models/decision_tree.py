from models.base import BaseModel


class DecisionTree(BaseModel):
    def __init__(self, criterion="cart", task="classification", max_depth=None, min_samples_split=2, class_weight=None):
        self.criterion = criterion
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def _split_id3(self, X, y, weights):
        raise NotImplementedError

    def _split_c45(self, X, y, weights):
        raise NotImplementedError

    def _split_cart(self, X, y, weights):
        raise NotImplementedError
