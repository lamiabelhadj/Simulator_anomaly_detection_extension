"""Stage 2 — train every (repetition, condition, model) run and predict its test set.

Each run fits a fresh model on its training traces only (scaling for LR is
fitted inside the pipeline, on training data only). Rows and columns are passed
in the manifest/feature-spec order so results match the frozen Phase 4 runs.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CONDITIONS, DT_PARAMETERS, LR_PARAMETERS, MODEL_SEED_BASE, MODELS, REPETITIONS,
    RF_PARAMETERS, THRESHOLD, feature_names,
)


def make_model(model: str, repetition: int):
    seed = MODEL_SEED_BASE[model] + repetition
    if model == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **LR_PARAMETERS))
    if model == "DT":
        return DecisionTreeClassifier(random_state=seed, **DT_PARAMETERS)
    if model == "RF":
        return RandomForestClassifier(random_state=seed, **RF_PARAMETERS)
    raise ValueError(f"unknown model {model!r}")


def run_one(data: pd.DataFrame, splits: dict, model: str, condition: str, repetition: int):
    """Fit one model; return (fitted model, test predictions table)."""
    train, test = splits[(repetition, condition)]
    columns = feature_names(condition)
    fitted = make_model(model, repetition)
    fitted.fit(data.loc[train, columns].to_numpy(dtype=float), data.loc[train, "label"].to_numpy())
    probability = fitted.predict_proba(data.loc[test, columns].to_numpy(dtype=float))[:, 1]
    predictions = pd.DataFrame({
        "model": model,
        "condition": condition,
        "repetition": repetition,
        "trace_id": test,
        "role": data.loc[test, "role"].to_numpy(),
        "label": data.loc[test, "label"].to_numpy(),
        "probability": probability,
        "predicted": (probability >= THRESHOLD).astype(int),
    })
    return fitted, predictions


def run_all(data: pd.DataFrame, splits: dict):
    """All 5 × 3 × 3 = 45 runs. Returns (all predictions, {run key: fitted model})."""
    fitted_models, tables = {}, []
    for repetition in REPETITIONS:
        for condition in CONDITIONS:
            for model in MODELS:
                fitted, predictions = run_one(data, splits, model, condition, repetition)
                fitted_models[(model, condition, repetition)] = fitted
                tables.append(predictions)
    return pd.concat(tables, ignore_index=True), fitted_models
