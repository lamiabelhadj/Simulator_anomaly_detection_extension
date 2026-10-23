"""Stage 7 — `report.md`: every number is read from the tables of earlier stages.

Interpretation sentences are generated from the numbers (not hard-coded), so
the report stays correct if the data or code changes.
"""
from __future__ import annotations

import pandas as pd

from .config import BORDERLINE_TOLERANCE, MODELS, ROLE_LABELS, RULE_FEATURES, THRESHOLD, Paths

NORMAL_LABELS = ROLE_LABELS[:4]
ANOMALY_LABELS = ROLE_LABELS[4:]


def md_table(table: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Plain markdown table (no extra dependency)."""
    table = table.reset_index() if table.index.name or any(table.index.names) else table
    cells = [[fmt.format(v) if isinstance(v, float) else str(v) for v in row] for row in table.to_numpy()]
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "|" + "|".join("---" for _ in table.columns) + "|"
    return "\n".join([header, rule] + ["| " + " | ".join(row) + " |" for row in cells])


def _findings(flag_rate: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    lines = []
    for model in MODELS:
        c0 = flag_rate.loc[(model, "C0")]
        worst_role = c0[NORMAL_LABELS].idxmax()
        lines.append(
            f"- **{model}, C0:** anomaly recall {summary.loc[(model, 'C0'), 'recall_median']:.2f}; "
            f"highest false-alarm rate on *{worst_role}* ({c0[worst_role]:.0f}%)."
        )
        c1 = flag_rate.loc[(model, "C1")]
        lines.append(
            f"- **{model}, C0 → C1:** *{worst_role}* false alarms {c0[worst_role]:.0f}% → {c1[worst_role]:.0f}%; "
            f"F1 {summary.loc[(model, 'C0'), 'f1_median']:.3f} → {summary.loc[(model, 'C1'), 'f1_median']:.3f}."
        )
        c2 = flag_rate.loc[(model, "C2")]
        lines.append(
            f"- **{model}, C1 → C2:** F1 {summary.loc[(model, 'C1'), 'f1_median']:.3f} → "
            f"{summary.loc[(model, 'C2'), 'f1_median']:.3f}; timing-anomaly detection "
            f"{c1['ANOMALY - timing']:.0f}% → {c2['ANOMALY - timing']:.0f}%."
        )
    return lines


def build(paths: Paths, facts: dict) -> str:
    summary, flag_rate = facts["summary"], facts["flag_rate"]
    comparison = facts["comparison"]

    scores = pd.DataFrame({
        "F1 median [Q1-Q3]": [f"{r.f1_median:.3f} [{r.f1_q1:.3f}-{r.f1_q3:.3f}]" for r in summary.itertuples()],
        "balanced acc. median": [f"{v:.3f}" for v in summary["balanced_accuracy_median"]],
        "precision median": [f"{v:.3f}" for v in summary["precision_median"]],
        "recall median": [f"{v:.3f}" for v in summary["recall_median"]],
    }, index=summary.index)

    lines = [
        "# Baseline ML pipeline — report",
        "",
        f"Input: `{paths.input_json.name}` (sha256 `{facts['input_sha256'][:16]}…`, {facts['n_traces']} traces, "
        f"{facts['n_features']} features). Splits: `{paths.splits.name}`. "
        f"Models: LR, DT, RF with the frozen ICDS configuration; threshold {THRESHOLD}.",
        "",
        "## 1. Design",
        "",
        "Training/test composition, repetition 1 (same structure in all 5 repetitions):",
        "",
        md_table(facts["composition"], "{}"),
        "",
        f"C2 removes the rule features: {', '.join(f'`{f}`' for f in RULE_FEATURES)}.",
        "",
        "## 2. Overall scores (5 repetitions)",
        "",
        md_table(scores, "{}"),
        "",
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
        "### Findings (generated from the numbers above)",
        "",
        *_findings(flag_rate, summary),
        "",
        "## 4. What the models learned",
        "",
        "Decision tree size and first rule, every repetition:",
        "",
        md_table(facts["tree_rules"].set_index(["condition", "repetition"]), "{}"),
        "",
        "Full tree rules (repetition 1): `tables/tree_rules.txt`. "
        "Top features per model and condition: `tables/feature_importance.csv`.",
        "",
        "![Timing margin](figures/03_timing_margin.png)",
        "",
        "## 5. Check against the frozen Phase 4 predictions",
        "",
    ]
    if comparison["status"] == "COMPARED":
        lines += [
            f"- Predictions compared: **{comparison['compared']}** (unmatched: {comparison['unmatched']})",
            f"- Class differences: **{comparison['class_mismatches']}** = "
            f"{comparison['borderline_mismatches']} borderline + **{comparison['real_mismatches']} real** "
            f"(real allowed: {facts['max_mismatches']}) → **{facts['frozen_check']}**",
            f"- Largest probability difference: {comparison['max_probability_diff']:.3g}",
            "",
            md_table(comparison["by_model"].set_index(["model", "condition"]), "{:.3g}"),
            "",
            f"*Borderline* = both probabilities within ±{BORDERLINE_TOLERANCE} of the threshold "
            "(a coin-flip Random-Forest vote, e.g. 0.495 vs 0.505). These depend on the platform: even the "
            "official ICDS code gives 2 borderline RF differences outside the frozen environment. "
            "Any *real* difference means the pipeline, data or configuration changed. "
            "Details: `tables/frozen_mismatches.csv`.",
        ]
    else:
        lines.append(f"- {comparison['status']}: {comparison['reason']}")
    lines += [
        "",
        "## 6. Environment",
        "",
        md_table(pd.DataFrame({"version": facts["versions"]}).rename_axis("package"), "{}"),
        "",
        "Limits: synthetic data, Timing/Nonce anomalies only, complete-trace offline classification, "
        "12 test traces per type per repetition (one trace = 8 percentage points).",
        "",
    ]
    text = "\n".join(lines)
    (paths.out / "report.md").write_text(text, encoding="utf-8", newline="\n")
    return text
