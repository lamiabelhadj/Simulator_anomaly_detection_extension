"""Stage 1 — load the candidate into one feature table and load the fixed splits.

Features come from the official O03 extractor (`extract_trace_features`), i.e.
only from detector observations. The role is kept as a separate column for
evaluation and is never used as a model input.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.icds.trace_features import C1_FEATURE_NAMES, extract_trace_features

from .config import CONDITIONS, ROLE_NAMES


def sha256_file(path: Path) -> str:
    """Hash with LF line endings so Windows (CRLF) checkouts hash the same."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_features(input_json: Path) -> pd.DataFrame:
    """One row per trace: role, label (1 = anomaly) and the 90 C1 features."""
    candidate = json.loads(Path(input_json).read_text(encoding="utf-8"))
    rows = []
    for trace in candidate["samples"]:
        role = trace["privileged_metadata"]["role"]["key"]
        if role not in ROLE_NAMES:
            raise ValueError(f"unknown role {role!r} in {input_json}")
        features = extract_trace_features(trace["detector_observations"], profile="C1")
        rows.append({"trace_id": trace["sample_id"], "role": role, **features})

    data = pd.DataFrame(rows).set_index("trace_id")
    data["label"] = data["role"].str.startswith("anomaly").astype(int)
    values = data[list(C1_FEATURE_NAMES)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("features contain missing or non-finite values")
    return data


def load_splits(splits_json: Path, data: pd.DataFrame) -> dict:
    """{(repetition, condition): (train_ids, test_ids)} from the Phase 2 manifest."""
    manifest = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    splits = {}
    for repetition in manifest["repetitions"]:
        for condition in CONDITIONS:
            record = repetition[condition]
            train, test = record["training_trace_ids"], record["common_test_trace_ids"]
            missing = (set(train) | set(test)) - set(data.index)
            if missing:
                raise ValueError(f"{len(missing)} split trace IDs are not in the input dataset")
            if set(train) & set(test):
                raise ValueError("a test trace appears in the training set")
            splits[(repetition["repetition"], condition)] = (list(train), list(test))
    return splits


def split_composition(data: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Role counts of train/test sets for repetition 1 (same structure in all)."""
    columns = {}
    for condition in CONDITIONS:
        train, test = splits[(1, condition)]
        columns[f"train {condition}"] = data.loc[train, "role"].value_counts()
    columns["test (all conditions)"] = data.loc[splits[(1, "C0")][1], "role"].value_counts()
    table = pd.DataFrame(columns).reindex(list(ROLE_NAMES)).fillna(0).astype(int)
    table.index = [ROLE_NAMES[r] for r in table.index]
    table.index.name = "role"
    return table
