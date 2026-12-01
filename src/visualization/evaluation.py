from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from evaluation.cost import THRESHOLDS, best_threshold, cost_curve


def save(figure, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure


def plot_regression(y_true, y_pred, path=None, title=""):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    left.scatter(y_true, y_pred, s=6, alpha=0.4)
    left.plot(limits, limits, color="black", linewidth=1)
    left.set(xlabel="aktual", ylabel="prediksi", title=f"Predicted vs actual {title}".strip())
    right.scatter(y_pred, y_true - y_pred, s=6, alpha=0.4)
    right.axhline(0, color="black", linewidth=1)
    right.set(xlabel="prediksi", ylabel="residual (aktual - prediksi)", title=f"Residual plot {title}".strip())
    figure.tight_layout()
    return save(figure, path)


def plot_cost_threshold(y_true, proba, fn_cost=2, fp_cost=1, path=None):
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(THRESHOLDS, cost_curve(y_true, proba, fn_cost, fp_cost))
    best = best_threshold(y_true, proba, fn_cost, fp_cost)
    for value, label, color in [
        (0.5, "ambang 0,5", "gray"),
        (fp_cost / (fp_cost + fn_cost), "ambang teoretis", "orange"),
        (best, f"ambang terbaik {best:.2f}", "red"),
    ]:
        axis.axvline(value, label=label, color=color, linestyle="--")
    axis.set(xlabel="ambang keputusan", ylabel=f"total biaya ({fn_cost} x FN + {fp_cost} x FP)")
    axis.legend()
    return save(figure, path)
