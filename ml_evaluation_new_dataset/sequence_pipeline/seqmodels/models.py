"""Stage 2a — the three sequence classifiers.

All share one input layer (event-type embedding ‖ numeric event features) and a
masked mean+max pooling head; they differ in how events exchange information:

  * CNN — dilated 1D convolutions (receptive field 15 events): local motifs such
          as nonce_received → response_sent with a negative delay.
  * GRU — bidirectional recurrent state over the whole session.
  * RAT — Transformer encoder whose attention logits get a learned per-head
          bias for event pairs sharing a nonce / token / attempt, so "this nonce
          appeared elsewhere" is one attention hop away regardless of distance.

`forward(x, mask, relations)` takes the already-embedded input so the
explanation stage can take gradients with respect to it.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .config import DROPOUT, HIDDEN
from .data import NUMERIC_FEATURES, RELATIONS

EMBEDDING_DIM = 16


class InputLayer(nn.Module):
    def __init__(self, n_event_types: int):
        super().__init__()
        # +2: index 0 = padding, last index = event type unseen at encoding time.
        self.embedding = nn.Embedding(n_event_types + 2, EMBEDDING_DIM, padding_idx=0)
        self.dim = EMBEDDING_DIM + len(NUMERIC_FEATURES)

    def forward(self, ids, numeric):
        return torch.cat([self.embedding(ids), numeric], dim=-1)


def masked_pool(h, mask):
    """[B, L, H] → [B, 2H]: mean and max over real (unpadded) events."""
    m = mask.unsqueeze(-1).to(h.dtype)
    mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
    maximum = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
    return torch.cat([mean, maximum], dim=-1)


class SequenceClassifier(nn.Module):
    def __init__(self, n_event_types: int):
        super().__init__()
        self.inputs = InputLayer(n_event_types)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2 * HIDDEN, 1))

    def embed(self, batch):
        return self.inputs(batch["ids"], batch["numeric"])

    def encode(self, x, mask, relations):
        raise NotImplementedError

    def forward(self, x, mask, relations):
        return self.head(masked_pool(self.encode(x, mask, relations), mask)).squeeze(-1)


class CNN(SequenceClassifier):
    def __init__(self, n_event_types: int):
        super().__init__(n_event_types)
        dims = [self.inputs.dim, HIDDEN, HIDDEN, HIDDEN]
        self.convs = nn.ModuleList(
            nn.Conv1d(dims[i], dims[i + 1], kernel_size=3, dilation=d, padding=d)
            for i, d in enumerate([1, 2, 4])
        )
        self.dropout = nn.Dropout(DROPOUT)

    def encode(self, x, mask, relations):
        keep = mask.unsqueeze(1).to(x.dtype)
        h = x.transpose(1, 2) * keep
        for i, conv in enumerate(self.convs):
            out = torch.relu(conv(h)) * keep           # zero padding after every layer
            h = self.dropout(out + h if i else out)    # residual from layer 2 on
        return h.transpose(1, 2)


class GRU(SequenceClassifier):
    def __init__(self, n_event_types: int):
        super().__init__(n_event_types)
        self.gru = nn.GRU(self.inputs.dim, HIDDEN // 2, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(DROPOUT)

    def encode(self, x, mask, relations):
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.dropout(out)


class RelationAttention(nn.Module):
    def __init__(self, heads: int = 4):
        super().__init__()
        self.heads, self.head_dim = heads, HIDDEN // heads
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN)
        self.out = nn.Linear(HIDDEN, HIDDEN)
        self.relation_bias = nn.Parameter(torch.zeros(heads, len(RELATIONS)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, h, mask, relations):
        b, n, _ = h.shape
        q, k, v = self.qkv(h).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        scores = scores + torch.einsum("hr,brij->bhij", self.relation_bias, relations)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        attention = self.dropout(torch.softmax(scores, dim=-1))
        return self.out((attention @ v).transpose(1, 2).reshape(b, n, HIDDEN))


class RAT(SequenceClassifier):
    def __init__(self, n_event_types: int, max_len: int, layers: int = 2):
        super().__init__(n_event_types)
        self.project = nn.Linear(self.inputs.dim, HIDDEN)
        self.position = nn.Embedding(max_len, HIDDEN)
        self.attention = nn.ModuleList(RelationAttention() for _ in range(layers))
        self.feed_forward = nn.ModuleList(
            nn.Sequential(nn.Linear(HIDDEN, 2 * HIDDEN), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(2 * HIDDEN, HIDDEN))
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(HIDDEN) for _ in range(2 * layers + 1))

    def encode(self, x, mask, relations):
        positions = torch.arange(x.shape[1], device=x.device)
        h = self.project(x) + self.position(positions)
        for i, (attend, ff) in enumerate(zip(self.attention, self.feed_forward)):
            h = h + attend(self.norms[2 * i](h), mask, relations)
            h = h + ff(self.norms[2 * i + 1](h))
        return self.norms[-1](h)


def make_model(model: str, n_event_types: int, max_len: int) -> SequenceClassifier:
    if model == "CNN":
        return CNN(n_event_types)
    if model == "GRU":
        return GRU(n_event_types)
    if model == "RAT":
        return RAT(n_event_types, max_len)
    raise ValueError(f"unknown model {model!r}")


def relation_bias(model: SequenceClassifier):
    """Learned attention bias per (layer, head, relation) — RAT only."""
    if not isinstance(model, RAT):
        return None
    return torch.stack([a.relation_bias.detach() for a in model.attention]).numpy()
