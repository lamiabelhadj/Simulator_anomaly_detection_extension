"""Stage 5 — figures. Deterministic PNGs (no software/timestamp metadata).

Same palette and style as `ml_pipeline/baselines/plots.py`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import CONDITIONS, MODELS, ROLE_LABELS  # noqa: E402

CONDITION_COLORS = {"C0": "#2a78d6", "C1": "#eb6834"}
INK, INK_2, MUTED, SHADE = "#0b0b0b", "#52514e", "#898781", "#f2f1ed"
SEQUENTIAL = ["#fcfcfb", "#fde0cc", "#f8b48c", "#eb6834", "#a8401a"]

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "font.size": 9.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK_2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "legend.frameon": False,
})

SHORT_ROLES = ["normal", "tricky\ntiming", "tricky\nnonce\n(same)", "tricky\nnonce\n(new)",
               "ANOMALY\ntiming", "ANOMALY\nnonce"]


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=130, metadata={"Software": None})
    plt.close(fig)
    return path.name


def f1_by_condition(per_run: pd.DataFrame, baselines: pd.DataFrame | None, path: Path) -> str:
    """Sequence models: one dot per repetition, tick = median. Baselines (if any): median only, hollow."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    offsets = {"C0": -0.15, "C1": 0.15}
    groups = []
    if baselines is not None:
        feature_models = list(dict.fromkeys(baselines.loc["features (ml_pipeline)"].index.get_level_values("model")))
        for model in feature_models:
            i = len(groups)
            groups.append(f"{model}\n(features)")
            for condition in CONDITIONS:
                ax.scatter(i + offsets[condition], baselines.loc[("features (ml_pipeline)", model, condition), "f1_median"],
                           s=40, facecolor="none", edgecolor=CONDITION_COLORS[condition], linewidth=1.4, zorder=3)
    first = len(groups)
    for model in MODELS:
        i = len(groups)
        groups.append(f"{model}\n(raw sequence)")
        for condition in CONDITIONS:
            values = per_run[(per_run["model"] == model) & (per_run["condition"] == condition)]["f1"].to_numpy()
            x = i + offsets[condition] + np.linspace(-0.05, 0.05, len(values))
            ax.scatter(x, values, s=28, color=CONDITION_COLORS[condition], edgecolor="white",
                       linewidth=1, zorder=3, label=condition if i == first else None)
            ax.hlines(np.median(values), i + offsets[condition] - 0.09, i + offsets[condition] + 0.09,
                      color=INK, linewidth=1.5, zorder=4)
    if first:
        ax.axvline(first - 0.5, color="#c3c2b7", linewidth=0.8)
    ax.set_xticks(range(len(groups)), groups, fontsize=8.5)
    ax.set_ylim(min(0.5, per_run["f1"].min() - 0.03), 1.03)
    ax.set_ylabel("anomaly F1")
    ax.set_title("F1 per run (dot = repetition, tick = median; hollow = feature-baseline median)")
    ax.legend(title="condition", loc="lower right")
    return _save(fig, path)


def flag_rate_by_role(flag_rate: pd.DataFrame, path: Path) -> str:
    """% of each trace type flagged as anomaly. Normal: lower is better; anomalies (shaded): higher."""
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 3.8), sharey=True)
    x = np.arange(len(ROLE_LABELS))
    for ax, model in zip(axes, MODELS):
        for i, condition in enumerate(CONDITIONS):
            ax.bar(x + (i - 0.5) * 0.36, flag_rate.loc[(model, condition), ROLE_LABELS].to_numpy(),
                   width=0.34, color=CONDITION_COLORS[condition], label=condition)
        ax.axvspan(3.5, 5.5, color=SHADE, zorder=0)
        ax.set_xticks(x, SHORT_ROLES, fontsize=8)
        ax.set_title(model)
    axes[0].set_ylabel("% flagged as anomaly")
    axes[0].legend()
    return _save(fig, path)


def saliency_heatmap(by_type: pd.DataFrame, condition: str, path: Path, top: int = 10) -> str:
    """Mean attribution share per event type for the anomaly roles of one condition."""
    from matplotlib.colors import LinearSegmentedColormap

    table = by_type[(by_type["condition"] == condition) & by_type["role"].str.startswith("ANOMALY")]
    pivot = table.pivot_table(index=["model", "role"], columns="event_type", values="mean_share", fill_value=0)
    pivot = pivot.reindex([(m, r) for m in MODELS for r in ROLE_LABELS[4:]])
    pivot = pivot[pivot.mean().sort_values(ascending=False).index[:top]]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    cmap = LinearSegmentedColormap.from_list("seq", SEQUENTIAL)
    image = ax.imshow(pivot.to_numpy(), cmap=cmap, aspect="auto", vmin=0)
    for (i, j), v in np.ndenumerate(pivot.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if v > 0.6 * pivot.to_numpy().max() else INK)
    labels = [c.replace("authentication", "auth.").replace("_", "\n", 1) for c in pivot.columns]
    ax.set_xticks(range(pivot.shape[1]), labels, fontsize=7.5)
    ax.set_yticks(range(len(pivot)), [f"{m} · {r.replace('ANOMALY - ', '')}" for m, r in pivot.index])
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="mean attribution share", shrink=0.85)
    ax.set_title(f"Where the models look on anomaly traces ({condition}, top {top} event types)")
    return _save(fig, path)
