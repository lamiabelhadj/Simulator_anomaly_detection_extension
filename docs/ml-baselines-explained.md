# How the baseline models work — an explanation of the ICDS ML results

This document explains, for the frozen ICDS Timing/Nonce experiment:

1. what the task and the data look like to a model,
2. how each baseline (Logistic Regression, Decision Tree, Random Forest) works and what it actually learned,
3. how they classified the test traces and where they went wrong,
4. why the errors happen,
5. what already works and what could be improved.

All numbers come from the frozen Phase 4 predictions
(`artifacts/icds-ml-phase4/primary/predictions.jsonl`) or from refitting the
models with the frozen configuration and splits (which reproduces 3,778 of the
3,780 frozen predictions; the 2 differences are Random-Forest votes caused by a
different scikit-learn version). Model internals (tree rules, importances,
coefficients) come from those refits, averaged over the 5 repetitions unless a
specific repetition is named. The step-by-step code is in
`notebooks/ml_pipeline_01_baselines.ipynb`.

---

## 1. The task

**Input.** 336 synthetic IoT authentication traces generated from 64 device
profiles. Each trace is one authentication session (discovery, pairing,
challenge, nonce, response, token, access events, …).

**Output.** A binary decision per trace: *normal* (0) or *anomaly* (1). Each
trace is judged as a whole, after it has finished (offline classification).

**What kinds of traces exist.**

| Type | Count | Label | What it is |
|---|---:|---|---|
| Ordinary normal | 96 | normal | Regular legitimate session |
| Tricky timing (hard negative) | 48 | normal | Legitimate, but the response comes only 2–8 ms after the nonce |
| Tricky nonce, same attempt (hard negative) | 48 | normal | Legitimate repetition of a nonce *inside one* attempt |
| Tricky nonce, new attempt (hard negative) | 48 | normal | Legitimate fresh nonce in a new attempt |
| Timing anomaly | 48 | anomaly | Response timestamped *before* the nonce it answers (impossible order) |
| Nonce-reuse anomaly | 48 | anomaly | A nonce reused across *different* attempts |

"Hard negatives" (here called *tricky normals*) are legitimate traces placed
close to the boundary of a validity rule. They exist to test whether a model
learned the real rule or a rough shortcut.

**Splits and conditions.** Five fixed repetitions (Phase 2 manifest). In each
repetition there is one test set of 84 traces (24 ordinary, 12 of each tricky
type, 12 of each anomaly type), shared by all conditions. Only the training data
changes:

| Condition | Training set (144 traces) | Features |
|---|---|---|
| C0 | 72 ordinary normals + 72 anomalies | 90 |
| C1 | 36 ordinary + 36 tricky normals (12 per type) + the same 72 anomalies | 90 |
| C2 | identical to C1 | 87 (3 "rule" features removed) |

C0 → C1 measures the effect of *what normal data the model sees*.
C1 → C2 measures the effect of *how the data is represented*.

---

## 2. How the models "see" the data

A model never sees the raw event sequence. Each trace is reduced to a vector of
**90 numbers** computed only from observable fields (event type, observed
timestamp/delay, result, failure reason, retry count, token id, nonce, topic,
resource, requested action). The trace's type/label, the device profile and the
generation details are never inputs.

### 2.1 The feature groups

| Group | # | Examples |
|---|---:|---|
| Event-type counts and frequencies | 56 | `event_type_challenge_sent_count`, `…_frequency` |
| Result / failure / retry statistics | 12 | `result_failure_count`, `retry_count_max` |
| Observed timing statistics | 7 | `observed_inter_event_delay_min`, `…_mean`, `observed_trace_duration` |
| Nonce statistics | 5 | `nonce_max_multiplicity`, `nonce_distinct_value_count` |
| Other structural | 6 | `trace_event_count`, `topic_distinct_count` |
| Semantic relations | 4 | `semantic_timing_min_signed_causal_margin`, … |

Properties of this representation that matter for the results:

- **17 of the 90 features are constant** (identical for every trace), so they
  carry no information.
- The remaining features are **highly redundant**: there are 91 pairs of
  features with |correlation| > 0.999 (e.g. counts of event types that always
  occur together, `trace_event_count` vs `observed_inter_event_delay_count`).
- There are no missing or non-numeric values, so no imputation or encoding is
  needed.

### 2.2 The "rule" features (removed in C2)

Three features are near-direct encodings of the two validity rules. They are
rebuilt from observations by splitting the trace into attempts (each
`challenge_sent` starts one) and pairing each `nonce_received` with its
`response_sent`:

| Feature | Meaning | Value pattern |
|---|---|---|
| `semantic_timing_min_signed_causal_margin` | smallest (response time − nonce time) | timing anomalies −0.001; tricky timing +0.002…+0.008; everything else ≥ 0.03 |
| `semantic_nonce_cross_attempt_value_count` | number of nonces seen in more than one attempt | 1 for nonce-reuse anomalies, 0 otherwise |
| `semantic_nonce_max_attempt_sharing_count` | max number of attempts sharing one nonce | 2 for nonce-reuse anomalies, 1 otherwise |

These features need the complete trace (the response or reuse happens later),
so they suit offline classification, not real-time detection.

### 2.3 The data is perfectly separable — even without the rule features

Two *raw observation* features (both kept in C2) already separate the classes
perfectly on all 336 traces:

| Feature | Timing anomalies | Nonce anomalies | All normal traces |
|---|---|---|---|
| `observed_inter_event_delay_min` | ≤ 0 (all 48) | > 0 | > 0 (all 240) |
| `nonce_max_multiplicity` | 3 | **6** (all 48) | 3 |

The hand-written rule *"anomaly if `observed_inter_event_delay_min` ≤ 0 or
`nonce_max_multiplicity` ≥ 6"* classifies **336/336 traces correctly**. (It was
read off the full dataset, so it is an oracle reference, not a fair competitor.)

This matters for interpretation: **every error the models make is a learning
problem, not missing information.** The information is always there; the
question is whether the training data and the model's bias lead it to the right
boundary.

Note also that `observed_inter_event_delay_min` is a looser version of the
timing rule: besides timing anomalies (≤ 0), some legitimate traces have tiny
positive delays (6 ordinary, 6 tricky timing and 12 tricky nonce traces are
in (0, 0.0009], together with 9 nonce-reuse anomalies),
so a cut slightly above 0 mixes classes, while a cut *at* 0 is perfect.

---

## 3. How each model works and what it learned

All three use fixed settings (no hyperparameter search), a fixed seed per
repetition, and the same decision rule: *anomaly if predicted probability ≥ 0.5*.

### 3.1 Decision Tree (DT)

**How it works.** It asks a sequence of yes/no questions of the form
*"feature ≤ threshold?"*. At each step it picks the question that best splits
the training set into pure groups (Gini impurity), and keeps going until every
leaf is pure (no depth limit). A threshold is placed halfway between the two
nearest training values on either side of the split.

**What it learned.** The trees are tiny — the data is easy to split.

| Condition | Tree size | First (root) rule, per repetition 1 → 5 |
|---|---|---|
| C0 | depth 2, 3 leaves (all reps) | `causal_margin ≤ 0.0587 / 0.0594 / 0.0525 / 0.0587 / 0.0525` |
| C1 | depth 2–4, 3–6 leaves | rep 1: `delay_min ≤ 0.0009`; reps 2–3: nonce rule first, then `causal_margin ≤ 0.0009 / 0.0007`; rep 4: `causal_margin ≤ 0.0010`; rep 5: `delay_min ≤ 0.0005` |
| C2 | depth 2–4, 3–8 leaves | reps 2–4: `delay_min ≤ −0.0005` and `nonce_max_multiplicity ≤ 4.5`; reps 1, 5: `delay_min ≤ 0.0009 / 0.0005` plus extra splits |

A typical C0 tree is literally:

```
causal_margin ≤ 0.0587                      → ANOMALY
causal_margin >  0.0587
    nonce_cross_attempt_count ≤ 0.5         → normal
    nonce_cross_attempt_count >  0.5        → ANOMALY
```

- **In C0** the timing cut sits at **0.05–0.06**, because the only training
  traces near it are anomalies at −0.001 and the smallest ordinary margins
  (~0.06) — plus a few nonce anomalies with margins of 0.03–0.06, which pull
  the cut right up against the ordinary normals. Every tricky timing trace
  (0.002–0.008) lands on the anomaly side.
- **In C1** tricky timing traces are in training, so the cut is forced down to
  **≈ 0.0005–0.001**, right next to the real rule (margin < 0).
- **In C2** the tree switches to `observed_inter_event_delay_min` and
  `nonce_max_multiplicity`; in three repetitions it finds exactly the oracle
  rule (`≤ −0.0005`, `≤ 4.5`).

Average importances: C0/C1 rely on the causal margin (≈ 0.35) and the nonce rule
features; C2 on `nonce_max_multiplicity` (0.57) and `observed_inter_event_delay_min` (0.41).

**Probabilities.** A pure-leaf tree outputs only 0 or 1, so DT is always fully
confident — right or wrong.

### 3.2 Random Forest (RF)

**How it works.** 200 decision trees, each trained on a bootstrap resample of
the training set and, at each split, allowed to look at only a random subset of
features (√90 ≈ 9). The predicted probability is the share of trees voting
"anomaly".

**What it learned.**

| Condition | Average tree | Top features (mean importance) |
|---|---|---|
| C0 | depth ≈ 7, 16 leaves | causal_margin 0.19, delay_min 0.18, nonce rule features 0.08 each, nonce_max_multiplicity 0.07 |
| C1 | depth ≈ 7, 16 leaves | causal_margin 0.18, delay_min 0.18, nonce rule features 0.08 each |
| C2 | depth ≈ 9, 24 leaves | delay_min 0.24, nonce_max_multiplicity 0.11, nonce_repeated_observation_count 0.08, delay max/stddev, trace duration ≈ 0.05 |

Because each split only sees ~9 random features, most splits in most trees
**cannot** use the one decisive feature and fall back on weaker correlated ones.
The forest is therefore a vote between a few "good" trees and many approximate
ones. In C2 the trees become deeper and larger — a sign that the remaining
signal is spread thinly across many weaker features.

**Probabilities.** Soft and spread out. On tricky timing traces the median
anomaly probability is 0.55 in C0 (range 0.36–0.75), 0.18 in C1 and 0.25 in C2.

### 3.3 Logistic Regression (LR)

**How it works.** Each feature is standardized (mean 0, std 1, fitted on the
training set only); the model then learns one weight per feature and computes
`probability = sigmoid(weights · features + intercept)`. The decision boundary
is a single flat hyperplane. L2 regularization (C = 1) keeps weights moderate.

**What it learned** (mean standardized weights; negative = pushes towards normal):

| Condition | Largest weights |
|---|---|
| C0 | causal_margin −2.29, delay_min −1.57, nonce rule features & nonce_max_multiplicity +1.07 each, nonce_distinct_value_count −0.59 |
| C1 | delay_min −1.76, causal_margin −1.72, nonce features +1.11 each, nonce_distinct_value_count −0.60 |
| C2 | delay_min −2.56, nonce_max_multiplicity +1.96, nonce_distinct/repeated_value_count −1.09, nonce_repeated_observation_count +0.74 |

LR uses sensible features, but the way it uses them is the problem — see §5.2.

**Probabilities.** On tricky timing traces the median anomaly probability is
0.86 in C0, 0.65 in C1 and 0.49 in C2 — high, and never decisively low.

---

## 4. How they classified — results

### 4.1 Overall scores (median over 5 repetitions)

| Model | Condition | F1 | Balanced accuracy | Anomaly recall |
|---|---|---:|---:|---:|
| LR | C0 | 0.787 | 0.892 | 1.000 |
| LR | C1 | 0.814 | 0.904 | 0.958 |
| LR | C2 | 0.750 | 0.846 | 0.875 |
| DT | C0 | 0.800 | 0.900 | 1.000 |
| DT | C1 | 1.000 | 1.000 | 1.000 |
| DT | C2 | 1.000 | 1.000 | 1.000 |
| RF | C0 | 0.842 | 0.925 | 1.000 |
| RF | C1 | 0.980 | 0.992 | 1.000 |
| RF | C2 | 0.880 | 0.913 | 0.875 |

### 4.2 Per trace type: % flagged as anomaly (median over 5 repetitions)

For normal types the ideal is 0%; for anomalies 100%.

| Model | Cond. | Ordinary | Tricky timing | Tricky nonce (same) | Tricky nonce (new) | Timing anomaly | Nonce anomaly |
|---|---|---:|---:|---:|---:|---:|---:|
| LR | C0 | 0% | **100%** | 0% | 0% | 100% | 100% |
| LR | C1 | 0% | **75%** | 0% | 0% | 92% | 100% |
| LR | C2 | 4% | 42% | 17% | 17% | **75%** | 100% |
| DT | C0 | 0% | **100%** | 0% | 0% | 100% | 100% |
| DT | C1 | 0% | 0% | 0% | 0% | 100% | 100% |
| DT | C2 | 0% | 0% | 0% | 0% | 100% | 100% |
| RF | C0 | 0% | **75%** | 0% | 0% | 100% | 100% |
| RF | C1 | 0% | 0% | 0% | 0% | 100% | 100% |
| RF | C2 | 4% | 8% | 0% | 0% | **75%** | 100% |

(Each test type has 12 traces, so one trace = 8 percentage points.)

### 4.3 Reading the results

- **C0 never misses an anomaly.** Its lower F1 (~0.8) comes entirely from false
  alarms, and almost all of them are **tricky timing traces**. Ordinary normals
  and both tricky nonce types are handled correctly. The aggregate score hides
  a single, systematic blind spot.
- **C1 removes the blind spot for DT and RF** without losing any anomaly. LR
  improves only partly (100% → 75% false alarms on tricky timing) and starts
  missing some timing anomalies.
- **C2 hurts LR and RF** (timing-anomaly detection drops to 75%); LR's errors
  also spread to other normal types. **DT is unaffected.**
- **Nonce is easy for every model in every condition.** Its tricky normals are
  not actually close to the boundary in feature space (the cross-attempt
  feature is 0 for them, exactly like ordinary normals), so there is nothing to
  correct.

---

## 5. Why the models behave this way

### 5.1 C0: the boundary is put in the wrong place

Along the timing margin the training data in C0 looks like this:

```
timing anomalies     |               (empty gap)               | ordinary normals
      −0.001         0     0.002–0.008 (tricky, unseen)        ~0.06 ……… 0.37
```

Any boundary inside the gap separates the C0 training data perfectly, so the
training data cannot tell the model where the real rule is. Each model fills
the gap with its own default:

- **DT** puts the cut halfway between neighbouring training values, which ends
  up at 0.05–0.06 → every tricky timing trace is on the anomaly side (100%).
- **RF** averages many such trees, some using other features → 75%.
- **LR** places its boundary according to the overall spread: in standardized
  units the median timing anomaly is at −1.41, the median tricky timing trace
  at −1.35 and the median ordinary trace at +0.63. To LR, tricky timing traces
  look almost identical to anomalies → 100%.

In plain words: the models learned *"a smaller margin than usual is an
anomaly"* instead of the real rule *"a negative margin is an anomaly"*. That is
a reasonable conclusion from ordinary-only data; it is just wrong.

### 5.2 C1: training on tricky normals fixes the boundary — for trees

With tricky timing traces in training, the gap shrinks to −0.001 … +0.002. The
trees put their cut there (≈ 0.0005–0.001) and become perfect.

LR cannot follow, for a geometric reason: the distance between a tricky normal
and an anomaly is ~0.006 s, which is only ~0.06 standard deviations of the
margin feature. To separate them, LR would need a very large weight on this
feature, but L2 regularization and the other 89 features pull in other
directions. The result is a compromise: some tricky normals still flagged
(75%), and some timing anomalies now missed (92% recall). LR's straight
boundary is the wrong shape for a sharp threshold on a feature whose values
span a much wider range.

### 5.3 C2: the information is still there, but harder to reach

Removing the three rule features does **not** remove the information
(§2.3: `observed_inter_event_delay_min` and `nonce_max_multiplicity` still
separate the data perfectly). What changes is how easy it is to find:

- **DT** searches all features at every split, finds the single best cut on
  `observed_inter_event_delay_min` (often at exactly −0.0005) and stays
  perfect.
- **RF** lets each split see only ~9 random features out of 87, so most splits
  cannot use the decisive one; votes from approximate trees dilute the good
  ones → 25% of timing anomalies missed.
- **LR** must express the timing rule through `observed_inter_event_delay_min`,
  where some legitimate traces have tiny positive delays very close to the
  anomalies' −0.001; a linear boundary cannot separate them cleanly, so errors
  appear on both sides.

### 5.4 Device-grouped check (test devices never seen in training)

On the single device-disjoint split (sensitivity analysis, 91 test traces):
DT and RF reproduce the C0 → C1 pattern (tricky timing false alarms 16/16 and
14/16 → 0/16, all anomalies caught). LR is worse than in the primary split: in
C1 it still flags 11/16 tricky timing traces and misses 5/12 timing anomalies,
so its F1 drops from C0 (0.742) to C1 (0.679). In C2, RF's timing-anomaly
detection falls to 7/12 while DT stays perfect.

---

## 6. What already works

- **Leakage-safe, fixed design.** Splits, models, seeds and threshold were all
  fixed before running; preprocessing is fitted on training data only; test
  sets are identical across conditions; the type/label metadata is never an
  input. Differences between conditions can be attributed to the controlled
  change.
- **Reproducibility.** Refitting reproduces the frozen predictions exactly for
  LR and DT, and 3,778/3,780 overall.
- **Anomaly detection itself.** Every model catches 100% of both anomaly types
  in C0 and C1 (except LR in C1), and nonce reuse is caught 100% everywhere.
- **Hard-negative training.** For DT and RF, adding 36 tricky normals
  to training completely removes the timing blind spot at no cost.
- **Interpretability.** DT trees are 2–4 levels deep and can be read as rules;
  they show exactly where the boundary is and why errors occur.
- **Evaluation by trace type.** Breaking errors down per type is what revealed
  that the C0 problem is one specific boundary, not general weakness. A single
  F1 score would have hidden this.

---

## 7. What can be improved

The suggestions below go **beyond the frozen protocol**. They are directions for
follow-up work, not changes to the reported results.

### 7.1 Training data

- **Always include boundary examples.** C0 vs C1 shows that ordinary-only
  normal data leaves the boundary undetermined. Any training set should contain
  legitimate traces near each rule's limit.
- **Cover the boundary more densely.** Tricky timing margins are 0.002–0.008
  and anomalies all sit at −0.001. Adding legitimate margins closer to 0 and
  anomalies with different magnitudes (e.g. −0.0001, −0.5) would test whether
  the learned boundary is really at 0.
- **Make the nonce hard negatives harder.** They are currently trivially
  separable from anomalies by the cross-attempt features; harder variants are
  needed to test the nonce boundary in the same way as timing.

### 7.2 Features

- **Drop the 17 constant features and merge near-duplicates** (91 pairs with
  |r| > 0.999). This barely matters for DT, but it would help RF (fewer useless
  candidates per split) and LR (less weight spread over redundant columns).
- **Give linear models features with the right shape.** LR fails because the
  rule is a sharp threshold at 0 on a feature with a wide range. Sign-based
  features (e.g. *"is the minimum delay ≤ 0?"*) or a non-linear transform of the
  margin would let a linear model express the rule directly.
- **Online/streaming features.** The rule features need the complete trace.
  For real-time detection, they would need to be recomputed on trace prefixes.

### 7.3 Models

- **RF:** a larger `max_features` (e.g. all features, or fewer, cleaner
  features) would let more splits use the decisive feature and should reduce
  the C2 drop.
- **LR:** class balance is already 50/50; the useful change is in the features
  (above) or a non-linear model (e.g. gradient-boosted trees, kernel methods).
- **Simple rule baseline.** Report the oracle rule from §2.3 (or a depth-limited
  tree) as a reference point. It shows how far each model is from what the
  observations allow.
- **Sequence models** (operating on the event sequence instead of aggregated
  counts) are a separate question; the current results do not show they are
  needed, since aggregate features already contain the information.

### 7.4 Decision threshold and calibration

- The threshold is fixed at 0.5. The median anomaly probability on tricky
  timing traces is 0.49–0.86 for LR and 0.18–0.55 for RF depending on the
  condition, so many of them sit close to the threshold. A threshold chosen on a separate
  validation set (never on the test set) could change the
  false-alarm/missed-anomaly trade-off. DT cannot benefit (its outputs are only
  0 or 1).
- Calibration curves would show whether the probabilities can be trusted as
  confidence levels.

### 7.5 Evaluation

- **Small test groups.** Each trace type has 12 test traces, so one error moves
  a rate by 8 points. More repetitions or larger test sets, with uncertainty
  intervals (e.g. bootstrap), would make the per-type comparisons firmer.
- **Unseen-device generalization** rests on a single grouped split; several
  grouped splits would be needed before drawing conclusions (especially for LR,
  which behaves differently there).
- **Other anomaly families** (token, access, identity, binding) exist in the
  simulator but are outside this experiment; the conclusions are only about
  Timing and Nonce.

---

## 8. Limits of these conclusions

- Synthetic data from a controlled simulator, not real IoT traffic.
- Only Timing and Nonce anomalies.
- Whole-trace, offline classification only.
- Three fixed baselines without tuning; they are measurement tools, not
  candidates for "best model".
- Small test groups (12 traces per type per repetition).

These results show how *training composition* and *representation* shape the
errors of standard classifiers near semantic boundaries. They are not evidence
of real-world intrusion-detection performance.

---

## 9. Where to find things

| What | Where |
|---|---|
| Step-by-step code for everything above | `notebooks/ml_pipeline_01_baselines.ipynb` |
| Frozen predictions (authoritative) | `artifacts/icds-ml-phase4/primary/predictions.jsonl` |
| Frozen device-grouped results | `artifacts/icds-ml-phase4/grouped/` |
| Official results write-up | `docs/icds-phase4-scientific-results.md` |
| Feature definitions | `IoT_auth_simulator/ml/icds/feature_spec_icds_v1.json` |
| Train/test splits | `artifacts/icds-ml-phase2/icds_experiment_manifest_v1.json` |
