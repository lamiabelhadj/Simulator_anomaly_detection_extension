"""Central configuration: paths, conditions, models, training settings, role names.

The pipeline is self-contained: it needs only the candidate JSON and the Phase 2
split manifest, never the engineered O03 features or the frozen ICDS code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent.parent

DEFAULT_INPUT = PIPELINE_DIR.parent / "scientific-candidate.json"
DEFAULT_SPLITS = REPO_ROOT / "artifacts/icds-ml-phase2/icds_experiment_manifest_v1.json"
DEFAULT_BASELINES = PIPELINE_DIR.parent / "ml_pipeline/outputs/tables/metrics_summary.csv"
DEFAULT_OUTPUT = PIPELINE_DIR / "outputs"

MODELS = ["CNN", "GRU", "RAT"]
MODEL_NAMES = {
    "CNN": "dilated 1D-CNN (TCN-style)",
    "GRU": "bidirectional GRU",
    "RAT": "relation-aware Transformer",
}
# C2 only removes engineered rule features; raw sequences have none, so C2 would
# repeat C1 exactly. The sequence models therefore run C0 and C1.
CONDITIONS = ["C0", "C1"]
REPETITIONS = [1, 2, 3, 4, 5]
THRESHOLD = 0.5
MODEL_SEED_BASE = {"CNN": 7100, "GRU": 7200, "RAT": 7300}

# Shared training settings (full-batch AdamW, early stopping on an inner,
# device-grouped validation split of the training traces).
TRAINING = {
    "learning_rate": 3e-3,
    "weight_decay": 1e-3,
    "max_epochs": 400,
    "patience": 40,
    "validation_folds": 5,   # 1 of 5 device-grouped folds (~20 %) is held out
}
HIDDEN = 32
DROPOUT = 0.1

# Signed log scale for delays: sign(d) * log1p(|d| / DELAY_UNIT). With a 1 ms
# unit the -1.00 ms anomalies and the +2.24 ms tricky normals stay far apart,
# while 300 s delays still fit in ~[-1, 13].
DELAY_UNIT = 1e-3
MAX_SLOTS = 8   # per-session identity slots for nonces / tokens / attempts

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
    baselines: Path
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
