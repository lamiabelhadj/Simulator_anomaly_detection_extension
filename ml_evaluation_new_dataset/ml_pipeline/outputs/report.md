# Baseline ML pipeline — report

Input: `scientific-candidate.json` (sha256 `fa22706b090bedf9…`, 336 traces, 90 features). Splits: `icds_experiment_manifest_v1.json`. Models: LR, DT, RF with the frozen ICDS configuration; threshold 0.5.

## 1. Design

Training/test composition, repetition 1 (same structure in all 5 repetitions):

| role | train C0 | train C1 | train C2 | test (all conditions) |
|---|---|---|---|---|
| normal | 72 | 36 | 36 | 24 |
| normal - tricky timing | 0 | 12 | 12 | 12 |
| normal - tricky nonce (same attempt) | 0 | 12 | 12 | 12 |
| normal - tricky nonce (new attempt) | 0 | 12 | 12 | 12 |
| ANOMALY - timing | 36 | 36 | 36 | 12 |
| ANOMALY - nonce reuse | 36 | 36 | 36 | 12 |

C2 removes the rule features: `semantic_timing_min_signed_causal_margin`, `semantic_nonce_cross_attempt_value_count`, `semantic_nonce_max_attempt_sharing_count`.

## 2. Overall scores (5 repetitions)

| model | condition | F1 median [Q1-Q3] | balanced acc. median | precision median | recall median |
|---|---|---|---|---|---|
| LR | C0 | 0.787 [0.787-0.800] | 0.892 | 0.649 | 1.000 |
| LR | C1 | 0.814 [0.800-0.821] | 0.904 | 0.710 | 0.958 |
| LR | C2 | 0.750 [0.690-0.830] | 0.846 | 0.656 | 0.875 |
| DT | C0 | 0.800 [0.787-0.800] | 0.900 | 0.667 | 1.000 |
| DT | C1 | 1.000 [0.941-1.000] | 1.000 | 1.000 | 1.000 |
| DT | C2 | 1.000 [0.889-1.000] | 1.000 | 1.000 | 1.000 |
| RF | C0 | 0.842 [0.842-0.857] | 0.925 | 0.727 | 1.000 |
| RF | C1 | 0.980 [0.980-1.000] | 0.992 | 0.960 | 1.000 |
| RF | C2 | 0.880 [0.857-0.889] | 0.908 | 0.846 | 0.875 |

![F1 per run](figures/01_f1_by_condition.png)

## 3. % of each trace type flagged as anomaly (median over repetitions)

Normal types: lower is better (false alarms). Anomaly types: higher is better (detection).

| model | condition | normal | normal - tricky timing | normal - tricky nonce (same attempt) | normal - tricky nonce (new attempt) | ANOMALY - timing | ANOMALY - nonce reuse |
|---|---|---|---|---|---|---|---|
| LR | C0 | 0 | 100 | 0 | 0 | 100 | 100 |
| LR | C1 | 0 | 75 | 0 | 0 | 92 | 100 |
| LR | C2 | 4 | 42 | 17 | 17 | 75 | 100 |
| DT | C0 | 0 | 100 | 0 | 0 | 100 | 100 |
| DT | C1 | 0 | 0 | 0 | 0 | 100 | 100 |
| DT | C2 | 0 | 0 | 0 | 0 | 100 | 100 |
| RF | C0 | 0 | 75 | 0 | 0 | 100 | 100 |
| RF | C1 | 0 | 0 | 0 | 0 | 100 | 100 |
| RF | C2 | 4 | 8 | 0 | 0 | 75 | 100 |

![Flag rate by role](figures/02_flag_rate_by_role.png)

### Findings (generated from the numbers above)

- **LR, C0:** anomaly recall 1.00; highest false-alarm rate on *normal - tricky timing* (100%).
- **LR, C0 → C1:** *normal - tricky timing* false alarms 100% → 75%; F1 0.787 → 0.814.
- **LR, C1 → C2:** F1 0.814 → 0.750; timing-anomaly detection 92% → 75%.
- **DT, C0:** anomaly recall 1.00; highest false-alarm rate on *normal - tricky timing* (100%).
- **DT, C0 → C1:** *normal - tricky timing* false alarms 100% → 0%; F1 0.800 → 1.000.
- **DT, C1 → C2:** F1 1.000 → 1.000; timing-anomaly detection 100% → 100%.
- **RF, C0:** anomaly recall 1.00; highest false-alarm rate on *normal - tricky timing* (75%).
- **RF, C0 → C1:** *normal - tricky timing* false alarms 75% → 0%; F1 0.842 → 0.980.
- **RF, C1 → C2:** F1 0.980 → 0.880; timing-anomaly detection 100% → 75%.

## 4. What the models learned

Decision tree size and first rule, every repetition:

| condition | repetition | depth | leaves | root_feature | root_threshold |
|---|---|---|---|---|---|
| C0 | 1 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.0587 |
| C0 | 2 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.0594 |
| C0 | 3 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.0525 |
| C0 | 4 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.0587 |
| C0 | 5 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.0525 |
| C1 | 1 | 4 | 6 | observed_inter_event_delay_min | 0.0009 |
| C1 | 2 | 2 | 3 | semantic_nonce_cross_attempt_value_count | 0.5 |
| C1 | 3 | 2 | 3 | semantic_nonce_cross_attempt_value_count | 0.5 |
| C1 | 4 | 2 | 3 | semantic_timing_min_signed_causal_margin | 0.001 |
| C1 | 5 | 3 | 5 | observed_inter_event_delay_min | 0.0005 |
| C2 | 1 | 4 | 8 | observed_inter_event_delay_min | 0.0009 |
| C2 | 2 | 2 | 3 | observed_inter_event_delay_min | -0.0005 |
| C2 | 3 | 2 | 3 | nonce_max_multiplicity | 4.5 |
| C2 | 4 | 2 | 3 | observed_inter_event_delay_min | -0.0005 |
| C2 | 5 | 4 | 7 | observed_inter_event_delay_min | 0.0005 |

Full tree rules (repetition 1): `tables/tree_rules.txt`. Top features per model and condition: `tables/feature_importance.csv`.

![Timing margin](figures/03_timing_margin.png)

## 5. Check against the frozen Phase 4 predictions

- Predictions compared: **3780** (unmatched: 0)
- Class differences: **2** = 2 borderline + **0 real** (real allowed: 0) → **PASS**
- Largest probability difference: 0.015

| model | condition | predictions | class_mismatches | real_mismatches | max_probability_diff |
|---|---|---|---|---|---|
| DT | C0 | 420 | 0 | 0 | 0 |
| DT | C1 | 420 | 0 | 0 | 0 |
| DT | C2 | 420 | 0 | 0 | 0 |
| LR | C0 | 420 | 0 | 0 | 2.55e-15 |
| LR | C1 | 420 | 0 | 0 | 3.13e-13 |
| LR | C2 | 420 | 0 | 0 | 2.26e-11 |
| RF | C0 | 420 | 0 | 0 | 0.015 |
| RF | C1 | 420 | 0 | 0 | 0.015 |
| RF | C2 | 420 | 2 | 0 | 0.015 |

*Borderline* = both probabilities within ±0.02 of the threshold (a coin-flip Random-Forest vote, e.g. 0.495 vs 0.505). These depend on the platform: even the official ICDS code gives 2 borderline RF differences outside the frozen environment. Any *real* difference means the pipeline, data or configuration changed. Details: `tables/frozen_mismatches.csv`.

## 6. Environment

| package | version |
|---|---|
| python | 3.12.2 |
| numpy | 2.2.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.7 |

Limits: synthetic data, Timing/Nonce anomalies only, complete-trace offline classification, 12 test traces per type per repetition (one trace = 8 percentage points).
