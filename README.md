# ICDS 2026 IoT Authentication Dataset Artifact

This repository contains the frozen research artifact for a controlled study of
semantic boundaries in synthetic IoT-authentication anomaly detection. It
provides the lifecycle-aware simulator, invariant validation, persistent Device
Profiles, hard-negative construction, the frozen Timing+Nonce candidate,
leakage-safe baseline evaluation, and paper-oriented figures and tables.

The artifact is a controlled synthetic methodology study. It is not a
general-purpose or production intrusion-detection system.

Canonical repository:
<https://gitlab.sorbonne-paris-nord.fr/david.cordovamorales/iot-authentication-simulator>

Software/artifact developers:

- David A. Córdova Morales — primary developer and maintainer;
- Lamia Belhadj Sghaier — developer.

These software credits do not assert the final authorship of the associated
ICDS paper.

## Scientific scope

The generator separates persistent device context, authentication/session
context, semantic ground truth, detector observations, and privileged
provenance. Device Profiles introduce controlled behavioral heterogeneity
without redefining semantic validity. Independently validated hard negatives
exercise legitimate behavior close to invariant boundaries.

The frozen ICDS candidate is limited to two families:

- **Timing:** legitimate small positive causal margins and anomalous timestamp
  inconsistency;
- **Nonce:** legitimate same-attempt recurrence, fresh cross-attempt nonce use,
  and anomalous cross-attempt nonce reuse.

Token, access, identity, and binding transformations exist in the simulator but
are outside the frozen ICDS candidate and reported evaluation.

## Frozen candidate

The candidate contains 336 canonical scientific traces generated from 64
persistent Device Profiles.

| Scientific role | Count | Semantic truth |
|---|---:|---|
| Ordinary normal | 96 | Normal |
| `small_positive_causal_margin` | 48 | Normal / hard negative |
| `timestamp_inconsistency` | 48 | Anomaly |
| `legitimate_same_attempt_nonce_recurrence` | 48 | Normal / hard negative |
| `fresh_nonce_cross_attempt` | 48 | Normal / hard negative |
| `nonce_reuse` | 48 | Anomaly |
| **Total** | **336** | **240 normal / 96 anomaly** |

The authoritative candidate and build manifest are in
[`artifacts/icds-timing-nonce-candidate/`](artifacts/icds-timing-nonce-candidate/).
The manifest records all seeds, admission results, validation evidence, and
fingerprints. Two of 512 attempted base opportunities were canonically rejected
without replacement or resampling; 336/336 scheduled scientific samples were
admitted.

## Observation boundary

The frozen O03 detector-observation contract exposes only:

```text
event_type
observed_timestamp
observed_delay_since_previous_event
result
failure_reason
retry_count
token_id
nonce
topic
resource_id
requested_action
```

Scientific role, ground truth, invariant results, hard-negative qualification,
applicability/control membership, Device Profile parameters, scheduler state,
and transformation provenance remain privileged. The authoritative feature
manifest is
[`IoT_auth_simulator/ml/icds/feature_spec_icds_v1.json`](IoT_auth_simulator/ml/icds/feature_spec_icds_v1.json).

## Frozen evaluation

The complete-trace offline task compares three fixed training conditions:

- **C0:** ordinary-normal-only normal training data;
- **C1:** the same training size, class balance, anomalies, test set, and model
  settings, with 36 ordinary normals replaced by semantic hard negatives;
- **C2:** C1 membership with three predicate-equivalent semantic-relation
  features removed.

Five frozen trace-level repetitions evaluate Logistic Regression, Decision
Tree, and Random Forest. One controlled device-grouped partition is retained as
a sensitivity analysis, not as proof of population-level unseen-device
generalization. Exact cohorts, preprocessing, models, seeds, thresholds, and
metrics are machine-readable in the Phase 2–4 manifests.

The central frozen result is semantic rather than a model leaderboard:
ordinary-normal-only training can appear strong while systematically
misclassifying legitimate near-boundary Timing behavior. Nonce provides a
contrasting family where hard negatives were already largely handled.

## Repository structure

```text
IoT_auth_simulator/
  simulator/                 lifecycle generation, profiles, transformations,
                             composition, serialization, and validation
  ml/icds/                   O03 features, frozen manifests, baseline pipeline,
                             Phase 4 orchestration, and paper derivation
artifacts/
  icds-timing-nonce-candidate/  frozen candidate and build manifest
  icds-ml-phase1/               structural extraction audit
  icds-ml-phase2/               experimental manifest and persisted splits
  icds-ml-phase3/               device-grouped cohort definition
  icds-ml-phase4/               predictions, provenance, metrics, and summaries
  icds-paper-figures/            derived publication figures and tables
docs/                        public reproducibility/schema/artifact guides,
                             incl. ml-baselines-explained.md
ml_evaluation_new_dataset/   automated analysis and ML pipelines on the candidate
  scientific-candidate.json     copy of the frozen candidate (same sha256)
  analysis_pipeline/            data analysis: integrity, EDA, separability
  ml_pipeline/                  LR / DT / RF baselines + frozen Phase 4 check
  sequence_pipeline/            CNN / GRU / Transformer on raw event logs
  run_all_pipelines.ipynb       runs all three and shows the results
notebooks/                   executable paper-artifact notebook and the
                             step-by-step baseline notebook
scripts/                     frozen verification and public-snapshot tooling
tests/                       semantic, generation, dataset, and ML tests
.gitlab-ci.yml               CI jobs for the three ml_evaluation pipelines
```

Historical ML notebooks, legacy generated datasets, internal handover notes,
and milestone diaries are deliberately excluded from the publication snapshot.

## Installation

The frozen environment was verified with Python 3.14.2. From a clean checkout:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-publication.txt
export PYTHONPATH="$PWD/IoT_auth_simulator"
```

Windows PowerShell users should activate with `.venv\Scripts\Activate.ps1` and
set `$env:PYTHONPATH="$PWD\IoT_auth_simulator"`.

## Quick reproducibility path

All commands below run from the repository root.

```bash
# 1. Verify checked-in candidate, Phase 1–4, and paper-artifact hashes/counts.
python scripts/verify_publication.py --verify-only

# 2. Run the complete test suite.
python -m unittest discover -s tests

# 3. Regenerate the candidate in a temporary directory and compare it exactly.
python scripts/verify_publication.py --reproduce-candidate

# 4. Rerun the frozen 45+9 Phase 4 runs in a temporary directory and compare
#    predictions, metrics, and normalized provenance.
python scripts/verify_publication.py --reproduce-phase4

# 5. Regenerate publication figures/tables from verified frozen Phase 4 data.
python -m jupyter nbconvert --to notebook --execute --inplace \
  notebooks/icds_phase4_paper_artifacts.ipynb
python scripts/verify_publication.py --verify-only
```

Candidate regeneration takes several minutes because the complete build is
performed twice to assert canonical equality. Phase 4 provenance includes new
execution timestamps and the current repository commit on every rerun.
Scientific outputs are compared exactly after normalizing only those provenance
fields; all non-provenance result files remain byte-identical. The original
frozen Phase 4 artifact-tree fingerprint remains unchanged and is never
replaced by a rerun fingerprint.

See [the reproducibility guide](docs/reproducibility.md) for expected
fingerprints and detailed commands.

## ML evaluation pipelines

`ml_evaluation_new_dataset/` holds three automated pipelines that analyse the
frozen candidate and train detectors on it. They only **read** the frozen
artifacts (candidate, Phase 2 splits, Phase 4 predictions) and never write to
`artifacts/`. Each one writes `outputs/` with a `report.md`, figures, tables
and a `manifest.json` (input hashes, library versions, sha256 of every output),
and is byte-reproducible on the same machine.

| Pipeline | Question | Models / content | Python | Time |
|---|---|---|---|---|
| [`analysis_pipeline/`](ml_evaluation_new_dataset/analysis_pipeline/README.md) | What is in the dataset, is it consistent, how separable are the classes? | JSON → tidy CSVs, 26 integrity checks, EDA, leakage audit, device-grouped CV baselines | 3.12 | ~2–5 min |
| [`ml_pipeline/`](ml_evaluation_new_dataset/ml_pipeline/README.md) | How do the frozen ICDS baselines behave per trace type? | LR / DT / RF on the 90 O03 features, 5 repetitions × C0/C1/C2 = 45 runs; every prediction checked against the frozen Phase 4 predictions | 3.14 (frozen versions) | ~15 s |
| [`sequence_pipeline/`](ml_evaluation_new_dataset/sequence_pipeline/README.md) | Can neural models find the anomalies from the **raw event log**, without engineered features? | dilated 1D-CNN, bidirectional GRU, relation-aware Transformer (nonce/token/attempt attention bias), same splits, C0/C1 = 30 runs; gradient saliency | 3.12 + CPU torch | ~5 min |

Run them from the repository root (each folder has its own `requirements.txt`):

```bash
python ml_evaluation_new_dataset/analysis_pipeline/run_pipeline.py   # exit 1 if an integrity check fails
python ml_evaluation_new_dataset/ml_pipeline/run_pipeline.py         # exit 1 if a prediction differs from Phase 4
pip install torch --index-url https://download.pytorch.org/whl/cpu
python ml_evaluation_new_dataset/sequence_pipeline/run_pipeline.py   # reads ml_pipeline results for comparison
```

`ml_pipeline` imports the frozen models, seeds and feature extractor from
`IoT_auth_simulator/ml/icds` (it adds that folder to its import path itself);
the other two need only the candidate JSON and the Phase 2 split manifest. Run `ml_pipeline` before
`sequence_pipeline` so its comparison table exists.

**All in one notebook.** [`run_all_pipelines.ipynb`](ml_evaluation_new_dataset/run_all_pipelines.ipynb)
runs the three pipelines in order (each as its own process, so outputs equal
a command-line run) and shows their key findings, scores, per-trace-type flag
rates, figures, a side-by-side comparison of all six models and a run-status
table. `RUN = {...}` in its setup cell skips a pipeline and shows its existing
outputs; `PYTHON` (or the `PIPELINE_PYTHON` environment variable) selects the
interpreter that runs the pipelines when the kernel lacks their packages.

**Main results** (median F1 over 5 repetitions on the same test traces):

| Input | Model | C0 | C1 (with hard negatives) | C2 (no rule features) |
|---|---|---|---|---|
| O03 features | LR / DT / RF | 0.787 / 0.800 / 0.842 | 0.814 / 1.000 / 0.980 | 0.750 / 1.000 / 0.880 |
| raw sequence | CNN / GRU / Transformer | 0.873 / 0.828 / 0.821 | 1.000 / 0.960 / 0.923 | — |

The labels are a deterministic function of two observable signatures (negative
`nonce_received → response_sent` delay; nonce shared across handshakes). All
models detect the anomalies; the errors are false alarms on the near-boundary
Timing hard negatives, which training with hard negatives (C1) largely removes.
The CNN reaches the decision tree's score from raw events alone. Model
behaviour is explained in [`docs/ml-baselines-explained.md`](docs/ml-baselines-explained.md)
and, step by step, in [`notebooks/ml_pipeline_01_baselines.ipynb`](notebooks/ml_pipeline_01_baselines.ipynb).

### Continuous integration

[`.gitlab-ci.yml`](.gitlab-ci.yml) defines one job per pipeline:

| Job | Stage | Image | Starts |
|---|---|---|---|
| `ml-analysis` | analysis | python:3.12-slim | immediately |
| `ml-baselines` | ml | python:3.14-slim | immediately (`needs: []`) |
| `ml-sequence` | ml | python:3.12-slim, CPU torch | after `ml-baselines`, using its artifacts for the comparison (`*.csv` is git-ignored); also runs if the frozen check fails |

**Triggers.** Every push to `feature/ml-pipeline` runs all three jobs. On
other branches a job runs only when its inputs change (dataset, its own
pipeline folder, and for `ml-baselines` the ICDS ML code, Phase 2 splits and
Phase 4 predictions). Each job keeps its `outputs/` as artifacts for 30 days,
also when it fails. A job fails when its pipeline exits non-zero: an integrity
check (analysis), a real Phase 4 prediction difference (baselines) or a crash.
Sequence-model probabilities can differ slightly across CPUs or torch versions;
this does not fail the job.

## Data and manifests

The candidate JSON keeps detector observations, semantic truth, qualification,
and privileged provenance distinct. A field is not detector-eligible merely
because it appears in the same serialized package. See:

- [dataset and manifest guide](docs/dataset-and-manifests.md);
- [paper artifact map](docs/paper-artifact-map.md);
- [frozen Phase 4 results](docs/icds-phase4-scientific-results.md).

## Frozen fingerprints

| Artifact | Fingerprint |
|---|---|
| Population | `sha256:ec38b07c7b1831a4e4e2daec1d63fb73adae17aadfd442d22032cdb9c255cb6f` |
| Opportunity pool | `sha256:09a0554012f77f3da8e5c4ec3766d56e0fa9cfd8504239447c9ce255b6945504` |
| Applicability | `sha256:a66eae00676dba4fd303b553e5a486c568124c87341a3f30fb8e049421529904` |
| Composition plan | `sha256:fdb19b628bd511a2415e2eb745637e81c6ef28b60d996b0f4c0023867d5dd154` |
| Candidate rows | `sha256:be34fcbce532d4791cf3f27f056146215fdd255d1e28415e00e3e77f248d3f5c` |
| Candidate manifest | `sha256:bc80a1a261cd095c1b2f02b499e816577e69fa581310316a225f3c0c4b1d737c` |
| Phase 2 experiment manifest | `sha256:8e11d3a31dec7d9ad57fe59a6a658f58bfb7919e7bd744fb1600b594bcf0b8ed` |
| Grouped cohort | `sha256:b111c2710848bda6e3e1cfec2b9a018b65e95b7276116490a2e41599446bdf53` |
| Phase 4 frozen tree | `sha256:cc100d1e234d8c0605639def25351d4c756e99a9b7b99acf3639c03065a97c11` |

## Limitations

This artifact does not establish:

- empirical realism or calibrated real-world Device Profile distributions;
- representativeness of real IoT populations or networks;
- operational IDS validity or production deployment readiness;
- universal observability or anomaly detectability;
- universal benefit from hard-negative training;
- generalization beyond the controlled Timing and Nonce families;
- comprehensive authentication-anomaly coverage.

The reported ML evidence is family-specific and restricted to O03,
complete-trace offline classification, and the frozen LR/DT/RF baselines.

## Citation

Software citation metadata is provided in [`CITATION.cff`](CITATION.cff).
It identifies the repository artifact and its software developers; it does not
fabricate the associated paper citation. The final paper citation and DOI will
be added when authoritative bibliographic metadata is available.

## Licensing

This repository uses a dual-license boundary:

- software and source code developed for this repository are licensed under
  the [Apache License 2.0](LICENSE) (`Apache-2.0`);
- repository-generated scientific datasets, frozen candidate data, experiment
  artifacts, figures, tables, and scientific documentation are licensed, where
  legally applicable, under the
  [Creative Commons Attribution 4.0 International license](LICENSE-DATA)
  (`CC-BY-4.0`).

This licensing statement does not relicense third-party dependencies or
materials. Each third-party component remains subject to its own license. The
repository-level notice defines the boundary without modifying frozen generated
files or their scientific fingerprints.
