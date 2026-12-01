from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


def plot_nb_graph(model, feature_names=None, top_n=22, path=None, columns=5, class_name="target"):
    names = feature_names or [f"x{i}" for i in range(model.n_features_)]
    ranked = model.order_[:top_n].tolist()
    rank = {feature: i for i, feature in enumerate(ranked)}
    rows = int(np.ceil(len(ranked) / columns))
    width, height = 4.0, 2.6
    position = {f: ((i % columns) * width, -(i // columns + 1) * height) for f, i in rank.items()}
    top = ((columns - 1) * width / 2, 0.0)
    colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(ranked)))
    figure, axis = plt.subplots(figsize=(columns * 3.2, (rows + 1) * 2.1))

    axis.set_xlim(-width * 0.7, (columns - 1) * width + width * 0.7)
    axis.set_ylim(-rows * height - height * 0.6, height * 0.6)
    axis.axis("off")

    def box(point, text, face, edge, weight="normal"):
        return axis.text(
            *point, text, ha="center", va="center", fontsize=9, fontweight=weight, zorder=3,
            bbox={"boxstyle": "round,pad=0.7", "facecolor": face, "edgecolor": edge},
        )

    root = box(top, f"C\n{class_name}", "#fdf0c8", "#d08a00", "bold")
    boxes = {f: box(position[f], names[f].replace("_", " "), "#eef6ff", colors[i]) for f, i in rank.items()}

    def arrow(source, destination, color, style, alpha, bend):
        axis.add_patch(FancyArrowPatch(
            source.get_position(), destination.get_position(),
            patchA=source.get_bbox_patch(), patchB=destination.get_bbox_patch(),
            arrowstyle="-|>", mutation_scale=12, color=color, linestyle=style, alpha=alpha,
            connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0, zorder=4,
        ))

    edges = 0
    for feature in ranked:
        arrow(root, boxes[feature], "#999999", "--", 0.3, 0.0)
        for parent in model.parents_[feature]:
            if parent in rank:
                arrow(boxes[parent], boxes[feature], colors[rank[parent]], "-", 0.85, 0.15)
                edges += 1
    title = f"Struktur Bayesian Network KDB (k={model.k})" if model.k else "Struktur Bayesian Network Naive Bayes"
    axis.set_title(f"{title}, {len(ranked)} fitur teratas menurut mutual information")
    legend = [Line2D([], [], color="#999999", linestyle="--", label="kelas ke fitur")]
    if edges:
        legend.append(Line2D([], [], color=colors[0], label="fitur ke fitur (warna = simpul asal)"))
    axis.legend(handles=legend, loc="upper right", frameon=False)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure
