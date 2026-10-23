"""Run the baseline ML pipeline (LR / DT / RF) end to end.

    python run_pipeline.py                         # default input / outputs/
    python run_pipeline.py --out other_outputs/    # any output folder
    python run_pipeline.py --max-mismatches 3      # tolerate a few real differences

Stages: load data → train 45 runs → evaluate → explain → compare with frozen
Phase 4 → figures → report → manifest.

Exit code is non-zero if our predictions differ from the frozen Phase 4
predictions in more than --max-mismatches test traces (default 0). Borderline
differences (both probabilities within BORDERLINE_TOLERANCE of the threshold,
i.e. a Random-Forest coin-flip vote) are reported but not counted. The frozen
artifacts are only read, never written.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import compare, data, evaluate, explain, plots, report, train  # noqa: E402
from baselines.config import (  # noqa: E402
    DEFAULT_FROZEN, DEFAULT_INPUT, DEFAULT_OUTPUT, DEFAULT_SPLITS, Paths, feature_names,
)


def _versions() -> dict:
    import matplotlib, numpy, pandas, sklearn  # noqa: E401
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__}


def _write_csv(table, path: Path, index: bool = False) -> None:
    table.to_csv(path, index=index, lineterminator="\n", float_format="%.10g")


def write_manifest(paths: Paths, facts: dict) -> None:
    files = sorted(p for p in paths.out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        "input": {"path": paths.input_json.name, "sha256": facts["input_sha256"]},
        "splits": {"path": paths.splits.name, "sha256": data.sha256_file(paths.splits)},
        "frozen_check": {"result": facts["frozen_check"],
                         "real_mismatches": facts["comparison"].get("real_mismatches"),
                         "borderline_mismatches": facts["comparison"].get("borderline_mismatches"),
                         "max_mismatches_allowed": facts["max_mismatches"]},
        "environment": facts["versions"],
        "outputs": {p.relative_to(paths.out).as_posix(): data.sha256_file(p) for p in files},
    }
    (paths.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="scientific candidate JSON")
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS, help="Phase 2 experiment manifest")
    ap.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN, help="frozen Phase 4 predictions.jsonl")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--max-mismatches", type=int, default=0,
                    help="allowed non-borderline class differences vs the frozen predictions (default 0)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    paths = Paths(args.input.resolve(), args.splits.resolve(), args.frozen.resolve(), args.out.resolve())
    paths.make()

    def step(name):
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)

    step("1/7 load data and splits")
    table = data.load_features(paths.input_json)
    splits = data.load_splits(paths.splits, table)
    composition = data.split_composition(table, splits)
    _write_csv(composition, paths.tables / "split_composition.csv", index=True)
    print(f"      {len(table)} traces, {len(feature_names('C1'))} features, {len(splits)} train/test splits")

    step("2/7 train 45 runs (5 repetitions x 3 conditions x 3 models)")
    predictions, fitted_models = train.run_all(table, splits)
    _write_csv(predictions, paths.out / "predictions.csv")

    step("3/7 evaluate")
    per_run = evaluate.metrics_per_run(predictions)
    summary = evaluate.score_summary(per_run)
    flag_rate = evaluate.flag_rate_by_role(per_run)
    _write_csv(per_run, paths.tables / "metrics_per_run.csv")
    _write_csv(summary, paths.tables / "metrics_summary.csv", index=True)
    _write_csv(flag_rate, paths.tables / "flag_rate_by_role.csv", index=True)
    print(summary[["f1_median", "recall_median"]].round(3).to_string())

    step("4/7 explain models")
    tree_rules, tree_text = explain.tree_rules(fitted_models)
    importance = explain.feature_importance(fitted_models)
    _write_csv(tree_rules, paths.tables / "tree_rules.csv")
    (paths.tables / "tree_rules.txt").write_text(tree_text, encoding="utf-8", newline="\n")
    _write_csv(importance, paths.tables / "feature_importance.csv")

    step("5/7 compare with frozen Phase 4 predictions")
    comparison = compare.compare_with_frozen(predictions, paths.frozen)
    if comparison["status"] == "COMPARED":
        _write_csv(comparison["by_model"], paths.tables / "frozen_comparison.csv")
        _write_csv(comparison["mismatches"], paths.tables / "frozen_mismatches.csv")
        ok = comparison["unmatched"] == 0 and comparison["real_mismatches"] <= args.max_mismatches
        frozen_check = "PASS" if ok else "FAIL"
        print(f"      {comparison['compared']} predictions compared, {comparison['unmatched']} unmatched, "
              f"{comparison['borderline_mismatches']} borderline + {comparison['real_mismatches']} real "
              f"class differences (real allowed: {args.max_mismatches}) → {frozen_check}")
    else:
        frozen_check = "SKIPPED"
        print(f"      {comparison['reason']}")

    step("6/7 figures")
    plots.f1_by_condition(per_run, paths.figures / "01_f1_by_condition.png")
    plots.flag_rate_by_role(flag_rate, paths.figures / "02_flag_rate_by_role.png")
    plots.timing_margin(table, fitted_models, paths.figures / "03_timing_margin.png")

    step("7/7 report + manifest")
    facts = {
        "input_sha256": data.sha256_file(paths.input_json), "n_traces": len(table),
        "n_features": len(feature_names("C1")), "composition": composition, "summary": summary,
        "flag_rate": flag_rate, "tree_rules": tree_rules, "comparison": comparison,
        "frozen_check": frozen_check, "max_mismatches": args.max_mismatches, "versions": _versions(),
    }
    report.build(paths, facts)
    write_manifest(paths, facts)
    print(f"done → {paths.out / 'report.md'}")
    return 1 if frozen_check == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
