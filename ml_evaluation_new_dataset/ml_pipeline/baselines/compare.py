"""Stage 5 — compare our predictions with the frozen Phase 4 predictions.

The frozen file is authoritative and is only read here, never written. Every
test prediction is matched by (model, condition, repetition, trace_id).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import BORDERLINE_TOLERANCE, THRESHOLD
from .evaluate import RUN_KEYS


def compare_with_frozen(predictions: pd.DataFrame, frozen_path: Path) -> dict:
    if not Path(frozen_path).is_file():
        return {"status": "SKIPPED", "reason": f"frozen predictions not found: {frozen_path}"}

    frozen = pd.read_json(frozen_path, lines=True)[
        RUN_KEYS + ["trace_id", "predicted_class", "predicted_anomaly_probability"]
    ]
    merged = predictions.merge(frozen, on=RUN_KEYS + ["trace_id"], how="outer", indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    both = merged[merged["_merge"] == "both"].copy()
    both["class_differs"] = both["predicted"] != both["predicted_class"]
    both["probability_diff"] = (both["probability"] - both["predicted_anomaly_probability"]).abs()
    near_threshold = lambda p: (p - THRESHOLD).abs() <= BORDERLINE_TOLERANCE  # noqa: E731
    both["borderline"] = (both["class_differs"] & near_threshold(both["probability"])
                          & near_threshold(both["predicted_anomaly_probability"]))
    both["real_mismatch"] = both["class_differs"] & ~both["borderline"]

    by_model = (both.groupby(["model", "condition"])
                .agg(predictions=("trace_id", "size"), class_mismatches=("class_differs", "sum"),
                     real_mismatches=("real_mismatch", "sum"), max_probability_diff=("probability_diff", "max"))
                .reset_index())
    mismatches = both.loc[both["class_differs"],
                          RUN_KEYS + ["trace_id", "role", "predicted_class", "predicted_anomaly_probability",
                                      "predicted", "probability", "borderline"]]
    mismatches = mismatches.rename(columns={"predicted_class": "frozen_class",
                                            "predicted_anomaly_probability": "frozen_probability",
                                            "predicted": "our_class", "probability": "our_probability"})
    return {
        "status": "COMPARED",
        "compared": int(len(both)),
        "unmatched": unmatched,
        "class_mismatches": int(both["class_differs"].sum()),
        "real_mismatches": int(both["real_mismatch"].sum()),
        "borderline_mismatches": int(both["borderline"].sum()),
        "max_probability_diff": float(both["probability_diff"].max()),
        "by_model": by_model,
        "mismatches": mismatches,
    }
