"""Stage 4 — what the models learned: tree rules and feature weights.

* Decision trees: size and root rule of every tree, plus the full rule text of
  repetition 1 for each condition.
* All models: the most important features, averaged over the 5 repetitions
  (DT/RF impurity importance; LR standardized coefficient, signed).
"""
from __future__ import annotations

import pandas as pd
from sklearn.tree import export_text

from .config import CONDITIONS, MODELS, REPETITIONS, feature_names


def tree_rules(fitted_models: dict) -> tuple[pd.DataFrame, str]:
    rows, text = [], []
    for condition in CONDITIONS:
        columns = feature_names(condition)
        for repetition in REPETITIONS:
            tree = fitted_models[("DT", condition, repetition)]
            root = tree.tree_
            rows.append({
                "condition": condition, "repetition": repetition,
                "depth": tree.get_depth(), "leaves": tree.get_n_leaves(),
                "root_feature": columns[root.feature[0]], "root_threshold": round(float(root.threshold[0]), 4),
            })
        rules = export_text(fitted_models[("DT", condition, 1)], feature_names=columns, decimals=4)
        text.append(f"=== Decision tree, condition {condition}, repetition 1 ===\n{rules}")
    return pd.DataFrame(rows), "\n".join(text)


def feature_importance(fitted_models: dict, top: int = 8) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for condition in CONDITIONS:
            columns = feature_names(condition)
            per_rep = []
            for repetition in REPETITIONS:
                fitted = fitted_models[(model, condition, repetition)]
                if model == "LR":
                    weights = fitted[-1].coef_[0]
                else:
                    weights = fitted.feature_importances_
                per_rep.append(pd.Series(weights, index=columns))
            mean = pd.concat(per_rep, axis=1).mean(axis=1)
            ranked = mean.reindex(mean.abs().sort_values(ascending=False, kind="stable").index).head(top)
            for rank, (feature, value) in enumerate(ranked.items(), start=1):
                rows.append({
                    "model": model, "condition": condition, "rank": rank, "feature": feature,
                    "weight": float(value),
                    "kind": "standardized coefficient" if model == "LR" else "impurity importance",
                })
    return pd.DataFrame(rows)
