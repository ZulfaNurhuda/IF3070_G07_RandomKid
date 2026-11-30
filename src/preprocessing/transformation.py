from statistics import NormalDist

import numpy as np
import pandas as pd


def categorical_columns(frame):
    return [column for column in frame.columns if not pd.api.types.is_numeric_dtype(frame[column])]


class Imputer:
    def __init__(self, add_indicator=True, category="Tidak diketahui"):
        self.add_indicator = add_indicator
        self.category = category

    def fit(self, frame, y=None):
        categorical = set(categorical_columns(frame))
        self.fill_ = {c: self.category if c in categorical else frame[c].median() for c in frame.columns}
        self.indicators_ = [c for c in frame.columns if frame[c].isna().any()] if self.add_indicator else []
        return self

    def transform(self, frame):
        flags = {f"{c}_kosong": frame[c].isna().astype(float) for c in self.indicators_}
        return pd.concat([frame.fillna(self.fill_), pd.DataFrame(flags, index=frame.index)], axis=1)


class OneHotEncoder:
    def fit(self, frame, y=None):
        self.categories_ = {c: sorted(frame[c].dropna().unique()) for c in categorical_columns(frame)}
        return self

    def transform(self, frame):
        flags = {
            f"{column}={value}": (frame[column] == value).astype(float)
            for column, values in self.categories_.items()
            for value in values
        }
        rest = frame.drop(columns=list(self.categories_))
        return pd.concat([rest, pd.DataFrame(flags, index=frame.index)], axis=1)


class OrdinalEncoder:
    def fit(self, frame, y=None):
        self.categories_ = {c: sorted(frame[c].dropna().unique()) for c in categorical_columns(frame)}
        return self

    def transform(self, frame):
        frame = frame.copy()
        for column, values in self.categories_.items():
            codes = {value: code for code, value in enumerate(values)}
            frame[column] = frame[column].map(codes).astype(float)
        return frame


class StandardScaler:
    def fit(self, frame, y=None):
        self.mean_ = frame.mean()
        self.scale_ = frame.std(ddof=0).replace(0, 1)
        return self

    def transform(self, frame):
        return (frame - self.mean_) / self.scale_


class MinMaxScaler:
    def fit(self, frame, y=None):
        self.minimum_ = frame.min()
        self.range_ = (frame.max() - self.minimum_).replace(0, 1)
        return self

    def transform(self, frame):
        return (frame - self.minimum_) / self.range_


class RankGauss:
    def __init__(self, n_quantiles=1000):
        self.n_quantiles = n_quantiles

    def fit(self, frame, y=None):
        self.grid_ = np.linspace(0, 1, min(self.n_quantiles, len(frame)))
        self.quantiles_ = {c: np.nanquantile(frame[c].to_numpy(float), self.grid_) for c in frame.columns}
        return self

    def transform(self, frame):
        inverse = np.vectorize(NormalDist().inv_cdf, otypes=[float])
        columns = {}
        for column, quantiles in self.quantiles_.items():
            values = frame[column].to_numpy(float)
            forward = np.interp(values, quantiles, self.grid_)
            backward = np.interp(-values, -quantiles[::-1], -self.grid_[::-1])
            columns[column] = inverse(np.clip((forward - backward) / 2, 1e-7, 1 - 1e-7))
        return pd.DataFrame(columns, index=frame.index)
