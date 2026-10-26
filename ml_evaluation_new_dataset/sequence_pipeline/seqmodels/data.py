"""Stage 1 — load the raw event logs and the fixed splits; encode them as tensors.

Model inputs come ONLY from `detector_observations`. From `privileged_metadata`
we keep the role (for the label and per-role evaluation) and the device key (to
group the inner validation split, never as an input).

Per-event encoding (no statistics are fitted, so nothing can leak from test):
  * event_type          → integer id for a learned embedding (0 = padding)
  * signed log delay    → sign(d) * log1p(|d| / 1 ms) / 10
  * result / retry / requested_action / has resource / has topic / position
  * nonce slot, token slot → one-hot of the value's first-seen order inside the
    session (sha256 values are meaningless across sessions; identity is not)
Relations (Transformer only): same nonce, same token, same attempt, per event pair.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CONDITIONS, DELAY_UNIT, MAX_SLOTS, ROLE_NAMES

SCALAR_FEATURES = ["delay_signed_log", "is_failure", "retry_count", "action_read", "action_write",
                   "has_resource", "has_topic", "position"]
NUMERIC_FEATURES = (SCALAR_FEATURES + [f"nonce_slot_{k}" for k in range(1, MAX_SLOTS + 1)]
                    + [f"token_slot_{k}" for k in range(1, MAX_SLOTS + 1)])
RELATIONS = ["same_nonce", "same_token", "same_attempt"]


def sha256_file(path: Path) -> str:
    """Hash with LF line endings so Windows (CRLF) checkouts hash the same."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_traces(input_json: Path) -> pd.DataFrame:
    """One row per trace: role, label (1 = anomaly), device, list of observed events."""
    candidate = json.loads(Path(input_json).read_text(encoding="utf-8"))
    rows = []
    for trace in candidate["samples"]:
        meta = trace["privileged_metadata"]
        role = meta["role"]["key"]
        if role not in ROLE_NAMES:
            raise ValueError(f"unknown role {role!r} in {input_json}")
        rows.append({"trace_id": trace["sample_id"], "role": role,
                     "device": meta["device"]["population_device_key"],
                     "events": trace["detector_observations"]})
    traces = pd.DataFrame(rows).set_index("trace_id")
    traces["label"] = traces["role"].str.startswith("anomaly").astype(int)
    traces["length"] = traces["events"].map(len)
    return traces


def load_splits(splits_json: Path, traces: pd.DataFrame) -> dict:
    """{(repetition, condition): (train_ids, test_ids)} from the Phase 2 manifest."""
    manifest = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    splits = {}
    for repetition in manifest["repetitions"]:
        for condition in CONDITIONS:
            record = repetition[condition]
            train, test = record["training_trace_ids"], record["common_test_trace_ids"]
            missing = (set(train) | set(test)) - set(traces.index)
            if missing:
                raise ValueError(f"{len(missing)} split trace IDs are not in the input dataset")
            if set(train) & set(test):
                raise ValueError("a test trace appears in the training set")
            splits[(repetition["repetition"], condition)] = (list(train), list(test))
    return splits


def split_composition(traces: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Role counts of train/test sets for repetition 1 (same structure in all)."""
    columns = {f"train {c}": traces.loc[splits[(1, c)][0], "role"].value_counts() for c in CONDITIONS}
    columns["test (all conditions)"] = traces.loc[splits[(1, "C0")][1], "role"].value_counts()
    table = pd.DataFrame(columns).reindex(list(ROLE_NAMES)).fillna(0).astype(int)
    table.index = [ROLE_NAMES[r] for r in table.index]
    table.index.name = "role"
    return table


def _slot(value, slots: dict) -> int:
    """First-seen order of an identifier inside one session (0 = absent)."""
    if value is None:
        return 0
    if value not in slots:
        slots[value] = len(slots) + 1
    return slots[value]


def _encode_trace(events: list, vocab: dict, max_len: int):
    n = len(events)
    ids = np.zeros(max_len, dtype=np.int64)
    numeric = np.zeros((max_len, len(NUMERIC_FEATURES)), dtype=np.float32)
    nonce_slots, token_slots = {}, {}
    nonce, token, attempt = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    current_attempt = 0
    for j, ev in enumerate(events):
        if ev["event_type"] == "challenge_sent":
            current_attempt += 1
        ids[j] = vocab.get(ev["event_type"], len(vocab) + 1)
        delay = float(ev["observed_delay_since_previous_event"])
        nonce[j], token[j], attempt[j] = _slot(ev["nonce"], nonce_slots), _slot(ev["token_id"], token_slots), current_attempt
        numeric[j, :len(SCALAR_FEATURES)] = [
            np.sign(delay) * np.log1p(abs(delay) / DELAY_UNIT) / 10,
            ev["result"] != "success",
            ev["retry_count"],
            ev["requested_action"] == "read",
            ev["requested_action"] == "write",
            ev["resource_id"] is not None,
            ev["topic"] is not None,
            j / max_len,
        ]
        offset = len(SCALAR_FEATURES)
        if 0 < nonce[j] <= MAX_SLOTS:
            numeric[j, offset + nonce[j] - 1] = 1
        if 0 < token[j] <= MAX_SLOTS:
            numeric[j, offset + MAX_SLOTS + token[j] - 1] = 1

    relations = np.zeros((len(RELATIONS), max_len, max_len), dtype=np.float32)
    for r, slot in enumerate([nonce, token, attempt]):
        same = (slot[:, None] == slot[None, :]) & (slot[:, None] > 0)
        relations[r, :n, :n] = same
    mask = np.zeros(max_len, dtype=bool)
    mask[:n] = True
    return ids, numeric, relations, mask


def mechanism_events(events: list) -> np.ndarray:
    """EVALUATION ONLY (never a model input): events that carry the anomaly evidence.

    A response_sent with a negative delay (timing), or a nonce-bearing event whose
    nonce was first seen in an earlier attempt (cross-attempt nonce reuse).
    """
    flags, first_attempt, attempt = np.zeros(len(events), dtype=bool), {}, 0
    for j, ev in enumerate(events):
        if ev["event_type"] == "challenge_sent":
            attempt += 1
        if ev["event_type"] == "response_sent" and ev["observed_delay_since_previous_event"] < 0:
            flags[j] = True
        if ev["nonce"] is not None:
            first_attempt.setdefault(ev["nonce"], attempt)
            flags[j] |= first_attempt[ev["nonce"]] < attempt
    return flags


def encode(traces: pd.DataFrame) -> dict:
    """Tensors for all traces, rows in `traces` order, plus the event vocabulary."""
    vocabulary = sorted({ev["event_type"] for events in traces["events"] for ev in events})
    vocab = {name: i + 1 for i, name in enumerate(vocabulary)}
    max_len = int(traces["length"].max())
    parts = [_encode_trace(events, vocab, max_len) for events in traces["events"]]
    ids, numeric, relations, mask = (np.stack(p) for p in zip(*parts))
    numeric[~mask] = 0
    return {
        "index": {trace_id: i for i, trace_id in enumerate(traces.index)},
        "ids": torch.from_numpy(ids), "numeric": torch.from_numpy(numeric),
        "relations": torch.from_numpy(relations), "mask": torch.from_numpy(mask),
        "label": torch.tensor(traces["label"].to_numpy(), dtype=torch.float32),
        "vocabulary": vocabulary, "max_len": max_len,
    }


def subset(tensors: dict, trace_ids: list) -> dict:
    rows = torch.tensor([tensors["index"][t] for t in trace_ids])
    return {k: tensors[k][rows] for k in ("ids", "numeric", "relations", "mask", "label")}
