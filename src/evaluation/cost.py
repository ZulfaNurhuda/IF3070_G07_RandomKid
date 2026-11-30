import numpy as np

THRESHOLDS = np.linspace(0.05, 0.95, 91)


def total_cost(y_true, y_pred, fn_cost=2, fp_cost=1):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    false_negative = np.sum((y_true == 1) & (y_pred == 0))
    false_positive = np.sum((y_true == 0) & (y_pred == 1))
    return int(fn_cost * false_negative + fp_cost * false_positive)


def cost_curve(y_true, proba, fn_cost=2, fp_cost=1):
    return np.array([total_cost(y_true, (proba >= t).astype(int), fn_cost, fp_cost) for t in THRESHOLDS])


def best_threshold(y_true, proba, fn_cost=2, fp_cost=1):
    return float(THRESHOLDS[cost_curve(y_true, proba, fn_cost, fp_cost).argmin()])
