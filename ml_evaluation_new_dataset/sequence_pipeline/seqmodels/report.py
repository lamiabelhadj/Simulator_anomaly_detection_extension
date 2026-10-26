"""Stage 6 — `report.md`: every number is read from the tables of earlier stages.

Interpretation sentences are generated from the numbers (not hard-coded), so
the report stays correct if the data or code changes.
"""
from __future__ import annotations

import pandas as pd

from .config import (
    DELAY_UNIT, HIDDEN, MAX_SLOTS, MODEL_NAMES, MODELS, ROLE_LABELS, THRESHOLD, TRAINING, Paths,
)
from .data import NUMERIC_FEATURES, RELATIONS

NORMAL_LABELS = ROLE_LABELS[:4]


def md_table(table: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Plain markdown table (no extra dependency)."""
    table = table.reset_index() if table.index.name or any(table.index.names) else table
    cells = [[fmt.format(v) if isinstance(v, float) else str(v) for v in row] for row in table.to_numpy()]
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    return "\n".join([header, rule] + ["| " + " | ".join(row) + " |" for row in cells])


def _findings(flag_rate, summary, baselines, hit_rate) -> list[str]:
    lines = []
    for model in MODELS:
        c0, c1 = flag_rate.loc[(model, "C0")], flag_rate.loc[(model, "C1")]
        worst = c0[NORMAL_LABELS].idxmax()
        lines.append(
            f"- **{model}, C0 → C1:** F1 {summary.loc[(model, 'C0'), 'f1_median']:.3f} → "
            f"{summary.loc[(model, 'C1'), 'f1_median']:.3f}; worst C0 false-alarm type *{worst}* "
            f"{c0[worst]:.0f}% → {c1[worst]:.0f}%; detection timing {c1['ANOMALY - timing']:.0f}%, "
            f"nonce reuse {c1['ANOMALY - nonce reuse']:.0f}% (C1)."
        )
    if baselines is not None:
        feature_c1 = baselines.loc["features (ml_pipeline)"].xs("C1", level="condition")["f1_median"]
        best_feature = feature_c1.idxmax()
        best_seq = summary.xs("C1", level="condition")["f1_median"].idxmax()
        lines.append(
            f"- **Versus engineered features (C1):** best feature model {best_feature} "
            f"F1 {feature_c1[best_feature]:.3f}; best raw-sequence model {best_seq} "
            f"F1 {summary.loc[(best_seq, 'C1'), 'f1_median']:.3f}."
        )
    c1_hits = hit_rate[hit_rate["condition"] == "C1"]
    for row in c1_hits.itertuples():
        lines.append(
            f"- **{row.model} saliency, {row.role} (C1):** top event is an evidence event in "
            f"{row.top_event_is_evidence_pct:.0f}% of traces; {100 * row.mean_share_on_evidence:.0f}% of the "
            f"attribution falls on evidence events (uniform attention would give "
            f"{100 * row.uniform_share_on_evidence:.0f}%)."
        )
    return lines


def build(paths: Paths, facts: dict) -> str:
    summary, flag_rate, baselines = facts["summary"], facts["flag_rate"], facts["baselines"]
    hit_rate, history = facts["hit_rate"], facts["history"]

    scores = pd.DataFrame({
        "F1 median [Q1-Q3]": [f"{r.f1_median:.3f} [{r.f1_q1:.3f}-{r.f1_q3:.3f}]" for r in summary.itertuples()],
        "balanced acc. median": [f"{v:.3f}" for v in summary["balanced_accuracy_median"]],
        "precision median": [f"{v:.3f}" for v in summary["precision_median"]],
        "recall median": [f"{v:.3f}" for v in summary["recall_median"]],
        "ROC-AUC median": [f"{v:.3f}" for v in summary["roc_auc_median"]],
    }, index=summary.index)
    training = history.groupby(["model", "condition"]).agg(
        parameters=("parameters", "first"),
        best_epoch_median=("best_epoch", "median"),
        runs_hitting_epoch_cap=("epochs_run", lambda s: int((s >= TRAINING["max_epochs"]).sum())),
        best_validation_loss_median=("best_validation_loss", "median"),
    ).reindex(summary.index)

    lines = [
        "# Sequence-model pipeline — report",
        "",
        f"Input: `{paths.input_json.name}` (sha256 `{facts['input_sha256'][:16]}…`, {facts['n_traces']} traces, "
        f"{facts['max_len']} events max). Splits: `{paths.splits.name}`. "
        f"Models: {', '.join(f'{m} = {MODEL_NAMES[m]}' for m in MODELS)}; threshold {THRESHOLD}.",
        "",
        "## 1. Design",
        "",
        "The models read the **raw event log** of each session, not the engineered O03 features used by "
        "`ml_pipeline` (LR / DT / RF). Splits and test sets are the frozen ICDS ones. C2 only removes "
        "engineered rule features, so for raw sequences it would repeat C1; the runs cover C0 and C1 "
        f"(5 repetitions × 2 conditions × {len(MODELS)} models = {5 * 2 * len(MODELS)} runs).",
        "",
        md_table(facts["composition"], "{}"),
        "",
        "### Input encoding (from `detector_observations` only)",
        "",
        f"- `event_type` → learned 16-d embedding ({len(facts['vocabulary'])} types).",
        f"- {len(NUMERIC_FEATURES)} numeric features per event: signed log delay "
        f"`sign(d)·log1p(|d|/{DELAY_UNIT * 1000:g} ms)/10`, failure, retry count, read / write, has resource, "
        f"has topic, position; one-hot **nonce slot** and **token slot** (first-seen order of the value inside "
        f"the session, up to {MAX_SLOTS}). Hash values themselves are discarded.",
        f"- RAT additionally receives pairwise relations ({', '.join(RELATIONS)}) as attention biases.",
        "- No statistic is fitted on the data, so nothing from the test traces reaches the encoding. "
        "No input encodes \"nonce seen in an earlier attempt\" or \"negative delay\"; the models must learn both.",
        "",
        f"Training: full-batch AdamW (lr {TRAINING['learning_rate']}, weight decay {TRAINING['weight_decay']}), "
        f"hidden size {HIDDEN}, early stopping (patience {TRAINING['patience']}, max {TRAINING['max_epochs']} epochs) "
        f"on 1 of {TRAINING['validation_folds']} device-grouped, role-stratified folds of the training traces. "
        "Best-validation weights are kept; test traces are used once, for the final prediction.",
        "",
        md_table(training, "{:.4g}"),
        "",
        "## 2. Overall scores (5 repetitions)",
        "",
        md_table(scores, "{}"),
        "",
    ]
    if baselines is not None:
        lines += [
            "### Comparison with the feature baselines (`ml_pipeline`, read-only)",
            "",
            md_table(baselines, "{:.3f}"),
            "",
        ]
    lines += [
        "![F1 per run](figures/01_f1_by_condition.png)",
        "",
        "## 3. % of each trace type flagged as anomaly (median over repetitions)",
        "",
        "Normal types: lower is better (false alarms). Anomaly types: higher is better (detection).",
        "",
        md_table(flag_rate.round(0), "{:.0f}"),
        "",
        "![Flag rate by role](figures/02_flag_rate_by_role.png)",
        "",
        "## 4. What the models look at",
        "",
        "Saliency = |gradient × input| per event, normalised to sum to 1 per trace, on every test trace. "
        "*Evidence events* (used here only, never as input): `response_sent` with a negative delay, or a "
        "nonce-bearing event whose nonce first appeared in an earlier attempt.",
        "",
        md_table(hit_rate.set_index(["model", "condition", "role"]), "{:.3f}"),
        "",
        "![Saliency C1](figures/03_saliency_C1.png)",
        "",
    ]
    if facts["relation_bias"] is not None and not facts["relation_bias"].empty:
        lines += [
            "RAT learned attention bias (strongest head per layer, median over repetitions; > 0 means the "
            "model attends more to events sharing that identifier):",
            "",
            md_table(facts["relation_bias"], "{:.3f}"),
            "",
        ]
    lines += [
        "### Findings (generated from the numbers above)",
        "",
        *_findings(flag_rate, summary, baselines, hit_rate),
        "",
        "## 5. Environment",
        "",
        md_table(pd.DataFrame({"version": facts["versions"]}).rename_axis("package"), "{}"),
        "",
        "Limits: synthetic data, Timing/Nonce anomalies only, complete-trace offline classification, "
        "12 test traces per type per repetition (one trace = 8 percentage points), 144 training traces per "
        "run (small for neural models: expect run-to-run variance). Hyperparameters were set once and not "
        "tuned on test results.",
        "",
    ]
    text = "\n".join(lines)
    (paths.out / "report.md").write_text(text, encoding="utf-8", newline="\n")
    return text
