"""Stage 4 — what the sequence models look at.

Saliency = |gradient × input| of the anomaly logit, L2-normed per event and
normalised to sum to 1 per trace (share of attribution per event). Computed on
the test traces of every run.

  * saliency_by_event_type — mean attribution share per event type and role.
  * mechanism_hit_rate     — for anomaly traces: how often the single most
    salient event is an evidence event (negative-delay response_sent, or a
    nonce reused from an earlier attempt), and the total share on those events.
    Evidence flags come from `data.mechanism_events` and are used ONLY here.
  * relation_bias          — RAT's learned attention bias per layer/head/relation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import ROLE_NAMES
from .data import RELATIONS, mechanism_events, subset
from .models import relation_bias


def saliency(model, batch) -> np.ndarray:
    """[B, L] attribution share per event (0 on padding)."""
    x = model.embed(batch).detach().requires_grad_(True)
    model(x, batch["mask"], batch["relations"]).sum().backward()
    per_event = (x.grad * x).detach().norm(dim=-1) * batch["mask"]
    return (per_event / per_event.sum(1, keepdim=True).clamp(min=1e-12)).numpy()


def explain(traces, tensors, splits, fitted: dict):
    sal_rows, hit_rows, bias_rows = [], [], []
    for (model_name, condition, repetition), model in fitted.items():
        test = splits[(repetition, condition)][1]
        shares = saliency(model, subset(tensors, test))
        for trace_id, share in zip(test, shares):
            events, role = traces.at[trace_id, "events"], traces.at[trace_id, "role"]
            share = share[:len(events)]
            for event_type in sorted({ev["event_type"] for ev in events}):
                on_type = sum(s for s, ev in zip(share, events) if ev["event_type"] == event_type)
                sal_rows.append({"model": model_name, "condition": condition, "repetition": repetition,
                                 "role": role, "trace_id": trace_id, "event_type": event_type, "share": on_type})
            if role.startswith("anomaly"):
                evidence = mechanism_events(events)
                hit_rows.append({"model": model_name, "condition": condition, "repetition": repetition,
                                 "role": role, "trace_id": trace_id,
                                 "top_event_is_evidence": bool(evidence[int(np.argmax(share))]),
                                 "share_on_evidence": float(share[evidence].sum()),
                                 "evidence_events": int(evidence.sum()), "events": len(events)})
        bias = relation_bias(model)
        if bias is not None:
            for layer, head, r in np.ndindex(bias.shape):
                bias_rows.append({"model": model_name, "condition": condition, "repetition": repetition,
                                  "layer": layer + 1, "head": head + 1, "relation": RELATIONS[r],
                                  "bias": float(bias[layer, head, r])})

    per_trace = pd.DataFrame(sal_rows)
    # Average over traces of a role; event types absent from a trace count as 0.
    group = ["model", "condition", "role"]
    totals = per_trace.groupby(group + ["event_type"])["share"].sum().reset_index()
    n_traces = per_trace.drop_duplicates(group + ["repetition", "trace_id"]).groupby(group).size().rename("n")
    by_type = totals.join(n_traces, on=group)
    by_type["mean_share"] = by_type.pop("share") / by_type.pop("n")
    by_type["role"] = by_type["role"].map(ROLE_NAMES)

    hits = pd.DataFrame(hit_rows)
    hits["evidence_fraction"] = hits["evidence_events"] / hits["events"]
    hit_rate = hits.groupby(group, sort=False).agg(
        traces=("trace_id", "size"),
        top_event_is_evidence_pct=("top_event_is_evidence", lambda s: 100 * s.mean()),
        mean_share_on_evidence=("share_on_evidence", "mean"),
        # Share a model would put on evidence by attending uniformly (chance level).
        uniform_share_on_evidence=("evidence_fraction", "mean"),
    ).reset_index()
    hit_rate["role"] = hit_rate["role"].map(ROLE_NAMES)
    return by_type, hit_rate, pd.DataFrame(bias_rows)


def relation_bias_summary(bias: pd.DataFrame) -> pd.DataFrame:
    """Median over repetitions of the strongest head's bias, per layer and relation."""
    if bias.empty:
        return bias
    strongest = bias.groupby(["condition", "repetition", "layer", "relation"])["bias"].max()
    return strongest.groupby(["condition", "layer", "relation"]).median().unstack("relation")
