"""Stage 2b — train every (repetition, condition, model) run and predict its test set.

Each run uses only its training traces: ~20 % of them (one device-grouped,
role-stratified fold) become an inner validation set for early stopping, the
rest are fitted full-batch with AdamW. The best-validation weights are kept;
the test traces are never seen before the final prediction.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from .config import CONDITIONS, MODEL_SEED_BASE, MODELS, REPETITIONS, THRESHOLD, TRAINING
from .data import subset
from .models import make_model


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def inner_split(traces: pd.DataFrame, train: list, seed: int):
    """(fit ids, validation ids): one fold, grouped by device, stratified by role."""
    folds = StratifiedGroupKFold(n_splits=TRAINING["validation_folds"], shuffle=True, random_state=seed)
    roles, devices = traces.loc[train, "role"].to_numpy(), traces.loc[train, "device"].to_numpy()
    fit_rows, val_rows = next(folds.split(np.zeros(len(train)), roles, devices))
    return [train[i] for i in fit_rows], [train[i] for i in val_rows]


def _logits(model, batch):
    return model(model.embed(batch), batch["mask"], batch["relations"])


def run_one(traces, tensors, splits, model_name: str, condition: str, repetition: int):
    """Fit one model; return (fitted model, test predictions, history row)."""
    seed = MODEL_SEED_BASE[model_name] + repetition
    set_determinism(seed)
    train, test = splits[(repetition, condition)]
    fit_ids, val_ids = inner_split(traces, train, seed)
    fit, val, test_batch = subset(tensors, fit_ids), subset(tensors, val_ids), subset(tensors, test)

    model = make_model(model_name, len(tensors["vocabulary"]), tensors["max_len"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"],
                                  weight_decay=TRAINING["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    best = (float("inf"), 0, copy.deepcopy(model.state_dict()))
    for epoch in range(1, TRAINING["max_epochs"] + 1):
        model.train()
        optimiser.zero_grad()
        loss = loss_fn(_logits(model, fit), fit["label"])
        loss.backward()
        optimiser.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(_logits(model, val), val["label"]).item()
        if val_loss < best[0] - 1e-6:
            best = (val_loss, epoch, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= TRAINING["patience"]:
            break
    model.load_state_dict(best[2])
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(_logits(model, test_batch)).numpy().astype(float)

    predictions = pd.DataFrame({
        "model": model_name, "condition": condition, "repetition": repetition,
        "trace_id": test,
        "role": traces.loc[test, "role"].to_numpy(),
        "label": traces.loc[test, "label"].to_numpy(),
        "probability": probability,
        "predicted": (probability >= THRESHOLD).astype(int),
    })
    history = {"model": model_name, "condition": condition, "repetition": repetition,
               "n_fit": len(fit_ids), "n_validation": len(val_ids),
               "epochs_run": epoch, "best_epoch": best[1], "best_validation_loss": best[0],
               "final_fit_loss": loss.item(),
               "parameters": sum(p.numel() for p in model.parameters())}
    return model, predictions, history


def run_all(traces, tensors, splits, log=print):
    """All 5 × 2 × 3 = 30 runs. Returns (predictions, history, {run key: fitted model})."""
    fitted, tables, history = {}, [], []
    for repetition in REPETITIONS:
        for condition in CONDITIONS:
            for model_name in MODELS:
                model, predictions, row = run_one(traces, tensors, splits, model_name, condition, repetition)
                fitted[(model_name, condition, repetition)] = model
                tables.append(predictions)
                history.append(row)
                log(f"      rep {repetition} {condition} {model_name}: best epoch {row['best_epoch']:>3}, "
                    f"val loss {row['best_validation_loss']:.4f}")
    return pd.concat(tables, ignore_index=True), pd.DataFrame(history), fitted
