import numpy as np


def stratified_folds(y, n_splits=5, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(y), dtype=int)
    for label in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == label))
        assignment[members] = np.arange(len(members)) % n_splits
    return _splits(assignment, n_splits)


def folds(n_samples, n_splits=5, seed=42):
    assignment = np.random.default_rng(seed).permutation(n_samples) % n_splits
    return _splits(assignment, n_splits)


def _splits(assignment, n_splits):
    return [(np.flatnonzero(assignment != fold), np.flatnonzero(assignment == fold)) for fold in range(n_splits)]


def cross_validate(frame, y, splits, make_pipeline, make_model, score, proba=False):
    y = np.asarray(y)
    results = []
    for train, valid in splits:
        pipeline = make_pipeline()
        fitted = pipeline.fit_transform(frame.iloc[train], y[train]).to_numpy(float)
        held_out = pipeline.transform(frame.iloc[valid]).to_numpy(float)
        model = make_model().fit(fitted, y[train])
        prediction = model.predict_proba(held_out)[:, 1] if proba else model.predict(held_out)
        results.append(score(y[valid], prediction))
    return np.array(results)
