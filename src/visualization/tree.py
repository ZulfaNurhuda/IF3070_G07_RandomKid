from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def top_splits(root, top_n):
    expanded = set()
    frontier = [root]
    while len(expanded) < top_n:
        internal = [node for node in frontier if not node.is_leaf]
        if not internal:
            break
        best = max(internal, key=lambda node: node.gain)
        frontier = [node for node in frontier if node is not best] + best.children
        expanded.add(id(best))
    return expanded


def plot_tree(model, feature_names=None, top_n=10, path=None, category_names=None):
    names = feature_names or [f"x{i}" for i in range(model.n_features_)]
    category_names = category_names or {}
    expanded = top_splits(model.root_, top_n)
    positions = {}
    next_slot = [0]

    def place(node, depth):
        if id(node) in expanded:
            x = float(np.mean([place(child, depth + 1) for child in node.children]))
        else:
            x = next_slot[0]
            next_slot[0] += 1
        positions[id(node)] = (x, -depth)
        return x

    place(model.root_, 0)
    depth = -min(y for _, y in positions.values())
    figure, axis = plt.subplots(figsize=(max(8, next_slot[0] * 2.2), max(4, (depth + 1) * 1.8)))

    def summary(node):
        if model.task == "regression":
            return f"prediksi={node.value[0]:.2f}\nn={node.weight:.0f}"
        best = int(node.value.argmax())
        return f"kelas={model.classes_[best]} (p={node.value[best]:.2f})\nn={node.weight:.0f}"

    def edge_label(node, index):
        if node.groups is None:
            return f"{'<=' if index == 0 else '>'} {node.threshold:.4g}"
        known = category_names.get(node.feature)
        values = [str(known[int(v)]) if known else f"{v:g}" for v in node.groups[index]]
        return ", ".join(values[:3]) + (", ..." if len(values) > 3 else "")

    def draw(node):
        x, y = positions[id(node)]
        if id(node) in expanded:
            text, color = f"{names[node.feature]}\n{summary(node)}", "#eef4ff"
            for index, child in enumerate(node.children):
                child_x, child_y = positions[id(child)]
                axis.plot([x, child_x], [y, child_y], color="#8a8a8a", linewidth=1, zorder=1)
                axis.text(
                    (x + child_x) / 2, (y + child_y) / 2, edge_label(node, index),
                    ha="center", va="center", fontsize=8, backgroundcolor="white", zorder=2,
                )
                draw(child)
        else:
            text = summary(node) if node.is_leaf else f"{summary(node)}\n(...)"
            color = "#fdf3d6" if node.is_leaf else "#f0f0f0"
        axis.text(
            x, y, text, ha="center", va="center", fontsize=8, zorder=3,
            bbox={"boxstyle": "round", "facecolor": color, "edgecolor": "#555555"},
        )

    draw(model.root_)
    axis.set_title(f"{model.criterion.upper()}: {len(expanded)} percabangan teratas")
    axis.set_xlim(-0.7, next_slot[0] - 0.3)
    axis.set_ylim(-depth - 0.5, 0.5)
    axis.axis("off")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure
