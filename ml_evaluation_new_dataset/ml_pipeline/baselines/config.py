"""Central configuration: paths, conditions, models and readable role names.

Model hyperparameters, seeds and the decision threshold are imported from the
frozen ICDS pipeline (`ml.icds.pipeline`) so this pipeline can never drift
from the configuration that produced the official Phase 4 results.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT / "IoT_auth_simulator"))

from ml.icds.pipeline import (  # noqa: E402
    DT_PARAMETERS,
    LR_PARAMETERS,
    MODEL_SEED_BASE,
    PREDICTION_THRESHOLD,
    RF_PARAMETERS,
)
from ml.icds.trace_features import C1_FEATURE_NAMES, C2_FEATURE_NAMES  # noqa: E402

DEFAULT_INPUT = PIPELINE_DIR.parent / "scientific-candidate.json"
DEFAULT_SPLITS = REPO_ROOT / "artifacts/icds-ml-phase2/icds_experiment_manifest_v1.json"
DEFAULT_FROZEN = REPO_ROOT / "artifacts/icds-ml-phase4/primary/predictions.jsonl"
DEFAULT_OUTPUT = PIPELINE_DIR / "outputs"

MODELS = ["LR", "DT", "RF"]
CONDITIONS = ["C0", "C1", "C2"]
REPETITIONS = [1, 2, 3, 4, 5]
THRESHOLD = PREDICTION_THRESHOLD

# A class difference against the frozen predictions counts as "borderline" (a
# coin-flip vote, e.g. 0.495 vs 0.505 = one Random-Forest tree out of 200) when
# BOTH probabilities lie within this distance of the threshold. Borderline
# differences are reported but tolerated; any other difference fails the check.
# Even the official ICDS code gives 2 borderline RF differences outside the
# frozen platform, so an exact match cannot be required everywhere.
BORDERLINE_TOLERANCE = 0.02


def feature_names(condition: str) -> list[str]:
    """C0/C1 use all 90 features; C2 drops the three rule features."""
    return list(C2_FEATURE_NAMES if condition == "C2" else C1_FEATURE_NAMES)


RULE_FEATURES = [f for f in C1_FEATURE_NAMES if f not in C2_FEATURE_NAMES]

# Fixed role order (normal types first, anomalies last) and readable names.
ROLE_ORDER = [
    "ordinary_normal",
    "hard_negative:small_positive_causal_margin",
    "hard_negative:legitimate_same_attempt_nonce_recurrence",
    "hard_negative:fresh_nonce_cross_attempt",
    "anomaly:timestamp_inconsistency",
    "anomaly:nonce_reuse",
]
ROLE_NAMES = {
    "ordinary_normal": "normal",
    "hard_negative:small_positive_causal_margin": "normal - tricky timing",
    "hard_negative:legitimate_same_attempt_nonce_recurrence": "normal - tricky nonce (same attempt)",
    "hard_negative:fresh_nonce_cross_attempt": "normal - tricky nonce (new attempt)",
    "anomaly:timestamp_inconsistency": "ANOMALY - timing",
    "anomaly:nonce_reuse": "ANOMALY - nonce reuse",
}
ROLE_LABELS = [ROLE_NAMES[r] for r in ROLE_ORDER]


@dataclass(frozen=True)
class Paths:
    input_json: Path
    splits: Path
    frozen: Path
    out: Path

    @property
    def tables(self) -> Path:
        return self.out / "tables"

    @property
    def figures(self) -> Path:
        return self.out / "figures"

    def make(self) -> None:
        for p in (self.out, self.tables, self.figures):
            p.mkdir(parents=True, exist_ok=True)
