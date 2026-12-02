from preprocessing.cleaning import PhishingCleaner, PlayerCleaner
from preprocessing.construction import ATTRIBUTES, PlayerFeatures, PositionImputer
from preprocessing.selection import FeatureSelector
from preprocessing.transformation import Imputer, OneHotEncoder, OrdinalEncoder, RankGauss, RegressionImputer, StandardScaler


class Pipeline:
    def __init__(self, *steps):
        self.steps = list(steps)

    def fit_transform(self, frame, y=None):
        for step in self.steps:
            frame = step.fit(frame, y).transform(frame)
        self.columns_ = list(frame.columns)
        return frame

    def transform(self, frame):
        for step in self.steps:
            frame = step.transform(frame)
        return frame


def phishing_pipeline(n_features=60, power=0.0):
    return Pipeline(PhishingCleaner(), Imputer(), RankGauss(), FeatureSelector(n_features, power=power))


def phishing_tree_pipeline():
    return Pipeline(PhishingCleaner())


def player_pipeline():
    return Pipeline(PlayerCleaner(), Imputer(), PlayerFeatures(), OneHotEncoder(), StandardScaler())


def player_linear_pipeline():
    return Pipeline(
        PlayerCleaner(),
        RegressionImputer(["akselerasi", "kiper_posisi", "kiper_refleks"]),
        PositionImputer(),
        Imputer(),
        PlayerFeatures(ATTRIBUTES, by_position=True),
        OneHotEncoder(),
        StandardScaler(),
    )


def player_basic_pipeline():
    return Pipeline(PlayerCleaner(), Imputer(), OneHotEncoder(), StandardScaler())


def player_tree_pipeline():
    return Pipeline(PlayerCleaner(), OrdinalEncoder())
