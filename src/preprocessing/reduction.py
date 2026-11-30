class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError
