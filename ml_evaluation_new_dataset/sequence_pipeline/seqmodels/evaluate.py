"""Stage 3 — scores per run, median summaries, per-role flag rate, baseline comparison.

Anomaly is the positive class. "Flag rate" = share of a role's test traces
predicted as anomaly: the false-alarm rate for normal roles, the detection rate
for anomaly roles. Same definitions as `ml_pipeline/baselines/evaluate.py`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .config import CONDITIONS, MODELS, ROLE_NAMES, ROLE_ORDER

RUN_KEYS = ["model", "condition", "repetition"]
SCORES = ["f1", "balanced_accuracy", "precision", "recall", "roc_auc"]


def metrics_per_run(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, condition, repetition), run in predictions.groupby(RUN_KEYS, sort=False):
        y, p = run["label"], run["predicted"]
        row = {
            "model": model, "condition": condition, "repetition": repetition,
            "f1": f1_score(y, p, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "roc_auc": roc_auc_score(y, run["probability"]),
            "tn": int(((y == 0) & (p == 0)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()), "tp": int(((y == 1) & (p == 1)).sum()),
        }
        for role in ROLE_ORDER:
            row[f"flag_rate:{role}"] = run.loc[run["role"] == role, "predicted"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def _ordered(table: pd.DataFrame) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([MODELS, CONDITIONS], names=["model", "condition"])
    return table.reindex(index)


def score_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    """Median, Q1 and Q3 over the 5 repetitions for each score."""
    grouped = per_run.groupby(["model", "condition"])[SCORES]
    parts = {"median": grouped.median(), "q1": grouped.quantile(0.25), "q3": grouped.quantile(0.75)}
    table = pd.concat(parts, axis=1)
    table.columns = [f"{score}_{stat}" for stat, score in table.columns]
    return _ordered(table[[f"{s}_{stat}" for s in SCORES for stat in ("median", "q1", "q3")]])


def flag_rate_by_role(per_run: pd.DataFrame) -> pd.DataFrame:
    """Median (over repetitions) % of each role flagged as anomaly."""
    columns = [f"flag_rate:{role}" for role in ROLE_ORDER]
    table = per_run.groupby(["model", "condition"])[columns].median() * 100
    table.columns = [ROLE_NAMES[c.split(":", 1)[1]] for c in table.columns]
    return _ordered(table)


def with_baselines(summary: pd.DataFrame, baselines_csv: Path) -> pd.DataFrame | None:
    """Median F1 / balanced accuracy next to the LR/DT/RF results (read-only), if present."""
    if not Path(baselines_csv).is_file():
        return None
    baselines = pd.read_csv(baselines_csv).set_index(["model", "condition"])
    columns = ["f1_median", "f1_q1", "f1_q3", "balanced_accuracy_median"]
    table = pd.concat({"features (ml_pipeline)": baselines[columns],
                       "raw sequence (this pipeline)": summary[columns]}, names=["input"])
    return table.reset_index().set_index(["input", "model", "condition"])
