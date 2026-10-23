"""Stage 6 — figures. Deterministic PNGs (no software/timestamp metadata)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import CONDITIONS, MODELS, REPETITIONS, ROLE_LABELS, feature_names  # noqa: E402

# Validated reference palette, fixed slot order: C0 / C1 / C2.
CONDITION_COLORS = {"C0": "#2a78d6", "C1": "#eb6834", "C2": "#1baf7a"}
INK, INK_2, MUTED, SHADE = "#0b0b0b", "#52514e", "#898781", "#f2f1ed"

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


def f1_by_condition(per_run: pd.DataFrame, path: Path) -> str:
    """One dot per repetition, black tick = median."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    offsets = {"C0": -0.22, "C1": 0.0, "C2": 0.22}
    for i, model in enumerate(MODELS):
        for condition in CONDITIONS:
            values = per_run[(per_run["model"] == model) & (per_run["condition"] == condition)]["f1"].to_numpy()
            x = i + offsets[condition] + np.linspace(-0.05, 0.05, len(values))
            ax.scatter(x, values, s=28, color=CONDITION_COLORS[condition], edgecolor="white",
                       linewidth=1, zorder=3, label=condition if i == 0 else None)
            ax.hlines(np.median(values), i + offsets[condition] - 0.09, i + offsets[condition] + 0.09,
                      color=INK, linewidth=1.5, zorder=4)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylim(0.5, 1.03)
    ax.set_ylabel("anomaly F1")
    ax.set_title("F1 per run (dot = repetition, tick = median)")
    ax.legend(title="condition", loc="lower right")
    return _save(fig, path)


def flag_rate_by_role(flag_rate: pd.DataFrame, path: Path) -> str:
    """% of each trace type flagged as anomaly. Normal: lower is better; anomalies (shaded): higher."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    x = np.arange(len(ROLE_LABELS))
    for ax, model in zip(axes, MODELS):
        for i, condition in enumerate(CONDITIONS):
            ax.bar(x + (i - 1) * 0.27, flag_rate.loc[(model, condition), ROLE_LABELS].to_numpy(),
                   width=0.25, color=CONDITION_COLORS[condition], label=condition)
        ax.axvspan(3.5, 5.5, color=SHADE, zorder=0)
        ax.set_xticks(x, SHORT_ROLES, fontsize=8)
        ax.set_title(model)
    axes[0].set_ylabel("% flagged as anomaly")
    axes[0].legend()
    return _save(fig, path)


def timing_margin(data: pd.DataFrame, fitted_models: dict, path: Path) -> str:
    """Causal margin of the three timing-related roles, with the C0 tree cuts."""
    feature = "semantic_timing_min_signed_causal_margin"
    roles = [("anomaly:timestamp_inconsistency", "ANOMALY - timing"),
             ("hard_negative:small_positive_causal_margin", "normal - tricky timing"),
             ("ordinary_normal", "normal")]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    rng = np.random.default_rng(0)
    for y, (role, label) in enumerate(roles):
        values = data.loc[data["role"] == role, feature].to_numpy()
        ax.scatter(values, y + rng.uniform(-0.15, 0.15, len(values)), s=14, color=INK_2, alpha=0.7,
                   edgecolor="none")
    feature_index = feature_names("C0").index(feature)
    cuts = []
    for repetition in REPETITIONS:
        tree = fitted_models[("DT", "C0", repetition)].tree_
        cuts += [t for f, t in zip(tree.feature, tree.threshold) if f == feature_index]
    for cut in sorted(set(round(c, 4) for c in cuts)):
        ax.axvline(cut, color=CONDITION_COLORS["C0"], linestyle="--", linewidth=1.2)
    if cuts:
        ax.text(min(cuts) * 0.97, 2.4, f"C0 tree cuts ({min(cuts):.3f}–{max(cuts):.3f})",
                ha="right", fontsize=8, color=INK_2)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_yticks(range(len(roles)), [label for _, label in roles])
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlabel("causal margin in seconds (symlog scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Timing anomalies just below 0, tricky timing just above, normals far above")
    return _save(fig, path)
