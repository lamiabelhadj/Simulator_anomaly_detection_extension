"""Run the sequence-model pipeline (CNN / GRU / relation-aware Transformer) end to end.

    python run_pipeline.py                         # default input / outputs/
    python run_pipeline.py --out other_outputs/    # any output folder

Stages: load + encode raw event logs → train 30 runs → evaluate → explain →
figures → report → manifest. Only the candidate JSON and the Phase 2 split
manifest are needed; `ml_pipeline` results are read (if present) for comparison.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from seqmodels import data, evaluate, explain, plots, report, train  # noqa: E402
from seqmodels.config import (  # noqa: E402
    CONDITIONS, DEFAULT_BASELINES, DEFAULT_INPUT, DEFAULT_OUTPUT, DEFAULT_SPLITS, MODELS, REPETITIONS, Paths,
)


def _versions() -> dict:
    import matplotlib, numpy, pandas, sklearn, torch  # noqa: E401
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__, "torch": torch.__version__, "matplotlib": matplotlib.__version__}


def _write_csv(table, path: Path, index: bool = False) -> None:
    table.to_csv(path, index=index, lineterminator="\n", float_format="%.10g")


def write_manifest(paths: Paths, facts: dict) -> None:
    files = sorted(p for p in paths.out.rglob("*") if p.is_file() and p.name != "manifest.json")
    manifest = {
        "input": {"path": paths.input_json.name, "sha256": facts["input_sha256"]},
        "splits": {"path": paths.splits.name, "sha256": data.sha256_file(paths.splits)},
        "baselines": ({"path": paths.baselines.name, "sha256": data.sha256_file(paths.baselines)}
                      if paths.baselines.is_file() else None),
        "environment": facts["versions"],
        "outputs": {p.relative_to(paths.out).as_posix(): data.sha256_file(p) for p in files},
    }
    (paths.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="scientific candidate JSON")
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS, help="Phase 2 experiment manifest")
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES,
                    help="ml_pipeline metrics_summary.csv for comparison (optional)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    paths = Paths(args.input.resolve(), args.splits.resolve(), args.baselines.resolve(), args.out.resolve())
    paths.make()

    def step(name):
        print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)

    step("1/6 load and encode raw event logs")
    traces = data.load_traces(paths.input_json)
    splits = data.load_splits(paths.splits, traces)
    tensors = data.encode(traces)
    composition = data.split_composition(traces, splits)
    _write_csv(composition, paths.tables / "split_composition.csv", index=True)
    print(f"      {len(traces)} traces, ≤{tensors['max_len']} events, {len(tensors['vocabulary'])} event types, "
          f"{len(data.NUMERIC_FEATURES)} numeric features per event")

    n_runs = len(REPETITIONS) * len(CONDITIONS) * len(MODELS)
    step(f"2/6 train {n_runs} runs ({len(REPETITIONS)} repetitions x {len(CONDITIONS)} conditions x {len(MODELS)} models)")
    predictions, history, fitted = train.run_all(traces, tensors, splits)
    _write_csv(predictions, paths.out / "predictions.csv")
    _write_csv(history, paths.tables / "training_history.csv")

    step("3/6 evaluate")
    per_run = evaluate.metrics_per_run(predictions)
    summary = evaluate.score_summary(per_run)
    flag_rate = evaluate.flag_rate_by_role(per_run)
    baselines = evaluate.with_baselines(summary, paths.baselines)
    _write_csv(per_run, paths.tables / "metrics_per_run.csv")
    _write_csv(summary, paths.tables / "metrics_summary.csv", index=True)
    _write_csv(flag_rate, paths.tables / "flag_rate_by_role.csv", index=True)
    if baselines is not None:
        _write_csv(baselines, paths.tables / "comparison_with_baselines.csv", index=True)
    else:
        print(f"      no baseline table at {paths.baselines} — comparison skipped")
    print(summary[["f1_median", "recall_median", "roc_auc_median"]].round(3).to_string())

    step("4/6 explain models (saliency, RAT relation bias)")
    by_type, hit_rate, bias = explain.explain(traces, tensors, splits, fitted)
    bias_summary = explain.relation_bias_summary(bias)
    _write_csv(by_type, paths.tables / "saliency_by_event_type.csv")
    _write_csv(hit_rate, paths.tables / "mechanism_hit_rate.csv")
    _write_csv(bias, paths.tables / "relation_bias.csv")

    step("5/6 figures")
    plots.f1_by_condition(per_run, baselines, paths.figures / "01_f1_by_condition.png")
    plots.flag_rate_by_role(flag_rate, paths.figures / "02_flag_rate_by_role.png")
    plots.saliency_heatmap(by_type, "C1", paths.figures / "03_saliency_C1.png")

    step("6/6 report + manifest")
    facts = {
        "input_sha256": data.sha256_file(paths.input_json), "n_traces": len(traces),
        "max_len": tensors["max_len"], "vocabulary": tensors["vocabulary"], "composition": composition,
        "summary": summary, "flag_rate": flag_rate, "baselines": baselines, "history": history,
        "hit_rate": hit_rate, "relation_bias": bias_summary, "versions": _versions(),
    }
    report.build(paths, facts)
    write_manifest(paths, facts)
    print(f"done → {paths.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
