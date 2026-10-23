# Baseline ML pipeline: LR / DT / RF

An automated pipeline that trains the three ICDS baseline models (Logistic
Regression, Decision Tree, Random Forest) on the scientific candidate, evaluates
them per trace type, explains what they learned, and checks the results against
the frozen Phase 4 predictions. It writes a report (`outputs/report.md`).

It is the ML counterpart of `../analysis_pipeline/` (data analysis). It
never writes to `artifacts/`; the frozen Phase 4 files are only read.

## Run

```bash
pip install -r requirements.txt
python run_pipeline.py                        # default inputs → outputs/
python run_pipeline.py --out other_outputs/   # any output folder
python run_pipeline.py --max-mismatches 3     # tolerate a few real differences
```

A full run takes about 15 seconds.
Exit code 1 means our predictions differ from the frozen Phase 4 predictions
(see "Frozen check" below).

Default inputs:

| Input | Default |
|---|---|
| `--input` dataset | `../scientific-candidate.json` |
| `--splits` train/test splits | `artifacts/icds-ml-phase2/icds_experiment_manifest_v1.json` |
| `--frozen` official predictions | `artifacts/icds-ml-phase4/primary/predictions.jsonl` |

## What it does

The experiment is the frozen ICDS design: 5 repetitions × 3 conditions × 3
models = 45 runs, each trained on 144 traces and tested on 84.

| Condition | Training normals | Features |
|---|---|---|
| C0 | 72 ordinary normals | 90 |
| C1 | 36 ordinary + 36 tricky normals (hard negatives) | 90 |
| C2 | same as C1 | 87 (3 rule features removed) |

| # | module | what it does | main outputs |
|---|---|---|---|
| 1 | `baselines/data.py` | candidate JSON → one feature table (official O03 extractor); load the fixed splits | `tables/split_composition.csv` |
| 2 | `baselines/train.py` | fit a fresh model per run on its training traces; predict its test traces | `predictions.csv` |
| 3 | `baselines/evaluate.py` | F1, balanced accuracy, precision, recall per run; medians; % of each trace type flagged as anomaly | `tables/metrics_*.csv`, `tables/flag_rate_by_role.csv` |
| 4 | `baselines/explain.py` | decision-tree rules, feature importances / LR coefficients | `tables/tree_rules.*`, `tables/feature_importance.csv` |
| 5 | `baselines/compare.py` | compare every prediction with the frozen Phase 4 predictions | `tables/frozen_comparison.csv`, `tables/frozen_mismatches.csv` |
| 6 | `baselines/plots.py` | F1 per run, flag rate by trace type, timing margin with tree cuts | `figures/01–03` |
| 7 | `baselines/report.py` | report; every number comes from the tables above | `report.md` |
| – | `run_pipeline.py` | orchestration + `manifest.json` (input hashes, check result, versions, sha256 of each output) | `manifest.json` |

Model settings, seeds and the 0.5 threshold are imported from the frozen
`ml.icds.pipeline`, so they cannot drift from the official configuration.

## Frozen check

Each of the 3,780 test predictions is matched with the frozen prediction for
the same model, condition, repetition and trace.

- **Borderline difference:** both probabilities are within ±0.02 of the
  threshold, i.e. a coin-flip Random-Forest vote such as 0.495 vs 0.505.
  These depend on the platform. Even the official ICDS code gives 2 of them
  outside the frozen environment, so they are reported but tolerated.
- **Real difference:** any other changed prediction. It means the data, the
  feature extraction, the splits or the model configuration changed. More real
  differences than `--max-mismatches` (default 0) → exit code 1.

## Reproducibility

- Fixed seeds per model and repetition; fixed row/column order.
- CSVs written with `\n` line endings; PNGs without software metadata.
- Two runs give byte-identical outputs (compare `manifest.json`).
