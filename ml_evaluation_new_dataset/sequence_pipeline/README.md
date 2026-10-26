# Sequence-model pipeline: CNN / GRU / relation-aware Transformer

An automated pipeline that trains three small neural sequence models on the
**raw event log** of each authentication session, evaluates them per trace type
with the same metrics as `../ml_pipeline/`, explains what they look at, and
compares them with the LR / DT / RF feature baselines. It writes a report
(`outputs/report.md`).

The question it answers: *can a model find the anomaly mechanism from the raw
events, without the engineered O03 features?* It needs only the candidate
JSON and the Phase 2 split manifest — not the frozen ICDS code. It never writes
to `artifacts/` or to `../ml_pipeline/`.

## Run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run_pipeline.py                        # default inputs → outputs/
python run_pipeline.py --out other_outputs/   # any output folder
```

A full run takes about 4 minutes on CPU.

Default inputs:

| Input | Default |
|---|---|
| `--input` dataset | `../scientific-candidate.json` |
| `--splits` train/test splits | `artifacts/icds-ml-phase2/icds_experiment_manifest_v1.json` |
| `--baselines` feature-model results (optional) | `../ml_pipeline/outputs/tables/metrics_summary.csv` |

## Models

| Model | Architecture | Why |
|---|---|---|
| CNN | 3 dilated 1D convolutions (dilation 1/2/4, receptive field 15 events), residual | local motifs, e.g. `nonce_received → response_sent` with a negative delay |
| GRU | bidirectional GRU | standard recurrent sequence classifier |
| RAT | 2-layer Transformer; attention logits get a learned per-head bias for event pairs with the same nonce / token / attempt | makes "this nonce appeared elsewhere in the session" one attention hop away |

All three share the input layer (event-type embedding + 24 numeric event
features) and a masked mean+max pooling head; hidden size 32, 6k–20k parameters.

## Input encoding

Only `detector_observations` are used. `privileged_metadata` provides the label,
the role (evaluation only) and the device (to group the inner validation split).

- `event_type` → learned embedding.
- Delay → `sign(d)·log1p(|d| / 1 ms) / 10`. The sign is kept and the 1 ms unit
  keeps the −1.00 ms anomalies apart from the +2.24 ms tricky normals.
- Result, retry count, read/write, has resource, has topic, position.
- Nonce and token → one-hot *slot* = first-seen order of the value inside the
  session. Hash values are discarded; identity is kept.
- RAT only: pairwise same-nonce / same-token / same-attempt matrices.

No input encodes "negative delay" or "nonce from an earlier attempt" directly;
the models must learn both. No statistic is fitted on the data.

## Experiment

Same splits and test sets as `ml_pipeline`: 5 repetitions × C0/C1 × 3 models =
30 runs, 144 training / 84 test traces each. C2 is omitted: it only removes
engineered rule features, so for raw sequences it would repeat C1.

Each run: ~20 % of the training traces (one device-grouped, role-stratified
fold) become an inner validation set; full-batch AdamW with early stopping on
validation loss; best weights kept; test traces predicted once; threshold 0.5.

| # | module | what it does | main outputs |
|---|---|---|---|
| 1 | `seqmodels/data.py` | JSON → padded tensors (ids, numeric, relations, mask); load splits | `tables/split_composition.csv` |
| 2 | `seqmodels/models.py`, `train.py` | the three models; train 30 runs | `predictions.csv`, `tables/training_history.csv` |
| 3 | `seqmodels/evaluate.py` | F1, balanced accuracy, precision, recall, ROC-AUC; flag rate per trace type; baseline comparison | `tables/metrics_*.csv`, `tables/flag_rate_by_role.csv`, `tables/comparison_with_baselines.csv` |
| 4 | `seqmodels/explain.py` | gradient×input saliency per event; share on evidence events; RAT relation biases | `tables/saliency_by_event_type.csv`, `tables/mechanism_hit_rate.csv`, `tables/relation_bias.csv` |
| 5 | `seqmodels/plots.py` | F1 per run vs baselines, flag rate by type, saliency heatmap | `figures/01–03` |
| 6 | `seqmodels/report.py` | report; every number comes from the tables above | `report.md` |
| – | `run_pipeline.py` | orchestration + `manifest.json` (input hashes, versions, sha256 of each output) | `manifest.json` |

## Reproducibility

Fixed seeds per model and repetition, `torch.use_deterministic_algorithms(True)`,
one CPU thread, full-batch training. Two runs on the same machine give
byte-identical outputs (compare `manifest.json`). Other torch versions or CPUs
may change probabilities slightly.
