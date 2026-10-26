# Sequence-model pipeline — report

Input: `scientific-candidate.json` (sha256 `fa22706b090bedf9…`, 336 traces, 37 events max). Splits: `icds_experiment_manifest_v1.json`. Models: CNN = dilated 1D-CNN (TCN-style), GRU = bidirectional GRU, RAT = relation-aware Transformer; threshold 0.5.

## 1. Design

The models read the **raw event log** of each session, not the engineered O03 features used by `ml_pipeline` (LR / DT / RF). Splits and test sets are the frozen ICDS ones. C2 only removes engineered rule features, so for raw sequences it would repeat C1; the runs cover C0 and C1 (5 repetitions × 2 conditions × 3 models = 30 runs).

| role | train C0 | train C1 | test (all conditions) |
|---|---|---|---|
| normal | 72 | 36 | 24 |
| normal - tricky timing | 0 | 12 | 12 |
| normal - tricky nonce (same attempt) | 0 | 12 | 12 |
| normal - tricky nonce (new attempt) | 0 | 12 | 12 |
| ANOMALY - timing | 36 | 36 | 12 |
| ANOMALY - nonce reuse | 36 | 36 | 12 |

### Input encoding (from `detector_observations` only)

- `event_type` → learned 16-d embedding (21 types).
- 24 numeric features per event: signed log delay `sign(d)·log1p(|d|/1 ms)/10`, failure, retry count, read / write, has resource, has topic, position; one-hot **nonce slot** and **token slot** (first-seen order of the value inside the session, up to 8). Hash values themselves are discarded.
- RAT additionally receives pairwise relations (same_nonce, same_token, same_attempt) as attention biases.
- No statistic is fitted on the data, so nothing from the test traces reaches the encoding. No input encodes "nonce seen in an earlier attempt" or "negative delay"; the models must learn both.

Training: full-batch AdamW (lr 0.003, weight decay 0.001), hidden size 32, early stopping (patience 40, max 400 epochs) on 1 of 5 device-grouped, role-stratified folds of the training traces. Best-validation weights are kept; test traces are used once, for the final prediction.

| model | condition | parameters | best_epoch_median | runs_hitting_epoch_cap | best_validation_loss_median |
|---|---|---|---|---|---|
| CNN | C0 | 10513 | 378 | 4 | 0.0001199 |
| CNN | C1 | 10513 | 293 | 2 | 0.001711 |
| GRU | C0 | 6001 | 400 | 4 | 0.001657 |
| GRU | C1 | 6001 | 179 | 2 | 0.01962 |
| RAT | C0 | 20105 | 144 | 0 | 0.003539 |
| RAT | C1 | 20105 | 97 | 0 | 0.005487 |

## 2. Overall scores (5 repetitions)

| model | condition | F1 median [Q1-Q3] | balanced acc. median | precision median | recall median | ROC-AUC median |
|---|---|---|---|---|---|---|
| CNN | C0 | 0.873 [0.842-0.889] | 0.942 | 0.774 | 1.000 | 1.000 |
| CNN | C1 | 1.000 [1.000-1.000] | 1.000 | 1.000 | 1.000 | 1.000 |
| GRU | C0 | 0.828 [0.828-0.842] | 0.917 | 0.706 | 1.000 | 0.994 |
| GRU | C1 | 0.960 [0.913-0.980] | 0.983 | 0.955 | 1.000 | 0.996 |
| RAT | C0 | 0.821 [0.772-0.873] | 0.904 | 0.719 | 0.917 | 0.980 |
| RAT | C1 | 0.923 [0.857-0.957] | 0.958 | 0.857 | 0.958 | 0.997 |

### Comparison with the feature baselines (`ml_pipeline`, read-only)

| input | model | condition | f1_median | f1_q1 | f1_q3 | balanced_accuracy_median |
|---|---|---|---|---|---|---|
| features (ml_pipeline) | LR | C0 | 0.787 | 0.787 | 0.800 | 0.892 |
| features (ml_pipeline) | LR | C1 | 0.814 | 0.800 | 0.821 | 0.904 |
| features (ml_pipeline) | LR | C2 | 0.750 | 0.690 | 0.830 | 0.846 |
| features (ml_pipeline) | DT | C0 | 0.800 | 0.787 | 0.800 | 0.900 |
| features (ml_pipeline) | DT | C1 | 1.000 | 0.941 | 1.000 | 1.000 |
| features (ml_pipeline) | DT | C2 | 1.000 | 0.889 | 1.000 | 1.000 |
| features (ml_pipeline) | RF | C0 | 0.842 | 0.842 | 0.857 | 0.925 |
| features (ml_pipeline) | RF | C1 | 0.980 | 0.980 | 1.000 | 0.992 |
| features (ml_pipeline) | RF | C2 | 0.880 | 0.857 | 0.889 | 0.908 |
| raw sequence (this pipeline) | CNN | C0 | 0.873 | 0.842 | 0.889 | 0.942 |
| raw sequence (this pipeline) | CNN | C1 | 1.000 | 1.000 | 1.000 | 1.000 |
| raw sequence (this pipeline) | GRU | C0 | 0.828 | 0.828 | 0.842 | 0.917 |
| raw sequence (this pipeline) | GRU | C1 | 0.960 | 0.913 | 0.980 | 0.983 |
| raw sequence (this pipeline) | RAT | C0 | 0.821 | 0.772 | 0.873 | 0.904 |
| raw sequence (this pipeline) | RAT | C1 | 0.923 | 0.857 | 0.957 | 0.958 |

![F1 per run](figures/01_f1_by_condition.png)

## 3. % of each trace type flagged as anomaly (median over repetitions)

Normal types: lower is better (false alarms). Anomaly types: higher is better (detection).

| model | condition | normal | normal - tricky timing | normal - tricky nonce (same attempt) | normal - tricky nonce (new attempt) | ANOMALY - timing | ANOMALY - nonce reuse |
|---|---|---|---|---|---|---|---|
| CNN | C0 | 0 | 58 | 0 | 0 | 100 | 100 |
| CNN | C1 | 0 | 0 | 0 | 0 | 100 | 100 |
| GRU | C0 | 0 | 83 | 0 | 0 | 100 | 100 |
| GRU | C1 | 0 | 8 | 0 | 0 | 100 | 100 |
| RAT | C0 | 0 | 75 | 0 | 0 | 92 | 100 |
| RAT | C1 | 0 | 17 | 0 | 0 | 92 | 100 |

![Flag rate by role](figures/02_flag_rate_by_role.png)

## 4. What the models look at

Saliency = |gradient × input| per event, normalised to sum to 1 per trace, on every test trace. *Evidence events* (used here only, never as input): `response_sent` with a negative delay, or a nonce-bearing event whose nonce first appeared in an earlier attempt.

| model | condition | role | traces | top_event_is_evidence_pct | mean_share_on_evidence | uniform_share_on_evidence |
|---|---|---|---|---|---|---|
| CNN | C0 | ANOMALY - nonce reuse | 60 | 78.333 | 0.477 | 0.192 |
| CNN | C0 | ANOMALY - timing | 60 | 60.000 | 0.258 | 0.104 |
| GRU | C0 | ANOMALY - nonce reuse | 60 | 20.000 | 0.183 | 0.192 |
| GRU | C0 | ANOMALY - timing | 60 | 88.333 | 0.259 | 0.104 |
| RAT | C0 | ANOMALY - nonce reuse | 60 | 38.333 | 0.347 | 0.192 |
| RAT | C0 | ANOMALY - timing | 60 | 83.333 | 0.419 | 0.104 |
| CNN | C1 | ANOMALY - nonce reuse | 60 | 80.000 | 0.488 | 0.192 |
| CNN | C1 | ANOMALY - timing | 60 | 81.667 | 0.275 | 0.104 |
| GRU | C1 | ANOMALY - nonce reuse | 60 | 23.333 | 0.239 | 0.192 |
| GRU | C1 | ANOMALY - timing | 60 | 98.333 | 0.327 | 0.104 |
| RAT | C1 | ANOMALY - nonce reuse | 60 | 33.333 | 0.357 | 0.192 |
| RAT | C1 | ANOMALY - timing | 60 | 91.667 | 0.498 | 0.104 |

![Saliency C1](figures/03_saliency_C1.png)

RAT learned attention bias (strongest head per layer, median over repetitions; > 0 means the model attends more to events sharing that identifier):

| condition | layer | same_attempt | same_nonce | same_token |
|---|---|---|---|---|
| C0 | 1 | 0.009 | 0.153 | -0.058 |
| C0 | 2 | 0.064 | 0.107 | -0.049 |
| C1 | 1 | 0.070 | 0.160 | 0.032 |
| C1 | 2 | 0.082 | 0.134 | -0.091 |

### Findings (generated from the numbers above)

- **CNN, C0 → C1:** F1 0.873 → 1.000; worst C0 false-alarm type *normal - tricky timing* 58% → 0%; detection timing 100%, nonce reuse 100% (C1).
- **GRU, C0 → C1:** F1 0.828 → 0.960; worst C0 false-alarm type *normal - tricky timing* 83% → 8%; detection timing 100%, nonce reuse 100% (C1).
- **RAT, C0 → C1:** F1 0.821 → 0.923; worst C0 false-alarm type *normal - tricky timing* 75% → 17%; detection timing 92%, nonce reuse 100% (C1).
- **Versus engineered features (C1):** best feature model DT F1 1.000; best raw-sequence model CNN F1 1.000.
- **CNN saliency, ANOMALY - nonce reuse (C1):** top event is an evidence event in 80% of traces; 49% of the attribution falls on evidence events (uniform attention would give 19%).
- **CNN saliency, ANOMALY - timing (C1):** top event is an evidence event in 82% of traces; 27% of the attribution falls on evidence events (uniform attention would give 10%).
- **GRU saliency, ANOMALY - nonce reuse (C1):** top event is an evidence event in 23% of traces; 24% of the attribution falls on evidence events (uniform attention would give 19%).
- **GRU saliency, ANOMALY - timing (C1):** top event is an evidence event in 98% of traces; 33% of the attribution falls on evidence events (uniform attention would give 10%).
- **RAT saliency, ANOMALY - nonce reuse (C1):** top event is an evidence event in 33% of traces; 36% of the attribution falls on evidence events (uniform attention would give 19%).
- **RAT saliency, ANOMALY - timing (C1):** top event is an evidence event in 92% of traces; 50% of the attribution falls on evidence events (uniform attention would give 10%).

## 5. Environment

| package | version |
|---|---|
| python | 3.12.2 |
| numpy | 2.2.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.7.2 |
| torch | 2.14.1+cpu |
| matplotlib | 3.10.7 |

Limits: synthetic data, Timing/Nonce anomalies only, complete-trace offline classification, 12 test traces per type per repetition (one trace = 8 percentage points), 144 training traces per run (small for neural models: expect run-to-run variance). Hyperparameters were set once and not tuned on test results.
