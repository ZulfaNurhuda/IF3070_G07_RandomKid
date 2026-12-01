import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

from models.logistic_regression import LogisticRegression


def log_loss_surface(x, target, theta0, theta1):
    surface = np.empty((len(theta1), len(theta0)))
    for row, slope in enumerate(theta1):
        z = theta0[:, None] + slope * x[None, :]
        surface[row] = (np.logaddexp(0.0, z) - target[None, :] * z).mean(axis=1)
    return surface


def animate_loss_contour(x, y, path, feature_name="x", learning_rate=0.5, n_iterations=300, n_frames=100, fps=20):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg tidak ditemukan di PATH, pasang dulu lalu buka ulang terminal")
    x = np.asarray(x, dtype=float)
    x = (x - np.nanmean(x)) / (np.nanstd(x) or 1.0)
    x = np.nan_to_num(x)
    model = LogisticRegression(learning_rate=learning_rate, n_iterations=n_iterations, store_history=True)
    model.fit(x[:, None], y)
    history = np.array(model.history_)
    target = (np.asarray(y) == model.classes_[1]).astype(float)
    margin = np.maximum(np.ptp(history, axis=0) * 0.4, 0.5)
    low, high = history.min(axis=0) - margin, history.max(axis=0) + margin
    theta0 = np.linspace(low[0], high[0], 80)
    theta1 = np.linspace(low[1], high[1], 80)
    surface = log_loss_surface(x, target, theta0, theta1)
    losses = np.r_[np.log(2), model.loss_history_]

    figure, axis = plt.subplots(figsize=(8, 6))
    contour = axis.contourf(theta0, theta1, surface, levels=30, cmap="viridis")
    axis.contour(theta0, theta1, surface, levels=30, colors="white", linewidths=0.4)
    figure.colorbar(contour, ax=axis, label="log-loss")
    (line,) = axis.plot([], [], color="red", linewidth=2)
    (point,) = axis.plot([], [], marker="o", color="red")
    axis.set_xlabel("θ₀ (bias)")
    axis.set_ylabel(f"θ₁ (bobot {feature_name}, distandarisasi)")

    steps = np.unique(np.geomspace(1, n_iterations + 1, n_frames).astype(int) - 1)

    def update(step):
        line.set_data(history[:step + 1, 0], history[:step + 1, 1])
        point.set_data([history[step, 0]], [history[step, 1]])
        axis.set_title(f"{feature_name}: iterasi {step}, log-loss {losses[step]:.4f}")
        return line, point

    animation = FuncAnimation(figure, update, frames=steps, blit=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=FFMpegWriter(fps=fps), dpi=120)
    plt.close(figure)
    return model
