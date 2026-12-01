from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def plot_nb_graph(model, feature_names=None, top_n=22, path=None, class_name="target"):
    names = feature_names or [f"x{i}" for i in range(model.n_features_)]
    ranked = model.order_[:top_n].tolist()
    rank = {feature: i for i, feature in enumerate(ranked)}
    colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(ranked)))
    figure, axis = plt.subplots(figsize=(10, 0.55 * len(ranked) + 1))
    axis.set_xlim(-3.5, 6.5)
    axis.set_ylim(-len(ranked) + 0.4, 1.0)
    axis.axis("off")
    width, height = 2.8, 0.6
    root = (-2.5, -(len(ranked) - 1) / 2)

    def box(left, y, size, text, face, edge, weight="normal", tall=height):
        axis.add_patch(FancyBboxPatch(
            (left, y - tall / 2), size, tall, boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=face, edgecolor=edge, zorder=3,
        ))
        axis.text(left + size / 2, y, text, ha="center", va="center", fontsize=9, fontweight=weight, zorder=4)

    def arrow(source, destination, color, style, alpha, bend):
        axis.add_patch(FancyArrowPatch(
            source, destination, arrowstyle="-|>", mutation_scale=10, color=color, linestyle=style,
            alpha=alpha, connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0, zorder=2,
        ))

    box(root[0] - 0.8, root[1], 0.8, f"C\n{class_name}", "#fdf0c8", "#d08a00", "bold", 1.1)
    edges = 0
    for feature, row in rank.items():
        box(0.0, -row, width, names[feature].replace("_", " "), "#eef6ff", colors[row])
        arrow(root, (0.0, -row), "#999999", "--", 0.5, 0.0)
        for parent in model.parents_[feature]:
            if parent in rank:
                arrow((width, -rank[parent] - 0.12), (width, -row + 0.12), colors[rank[parent]], "-", 0.85, -0.5)
                edges += 1
    title = f"Struktur Bayesian Network KDB (k={model.k})" if model.k else "Struktur Bayesian Network Naive Bayes"
    axis.set_title(f"{title}\n{len(ranked)} fitur teratas, urut menurut mutual information")
    legend = [Line2D([], [], color="#999999", linestyle="--", label="kelas ke fitur")]
    if edges:
        legend.append(Line2D([], [], color=colors[0], label="fitur ke fitur (warna = simpul asal)"))
    axis.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure
