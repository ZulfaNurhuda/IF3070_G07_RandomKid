class Encoder:
    def fit(self, data):
        raise NotImplementedError

    def transform(self, data):
        raise NotImplementedError


class Scaler:
    def fit(self, data):
        raise NotImplementedError

    def transform(self, data):
        raise NotImplementedError


def resample(X, y):
    raise NotImplementedError
