"""
Your three architectures, plus the variants used to test your conclusions.

Every model scores the five options of a question and is trained with
cross-entropy over those five scores. The training epoch is chosen on an inner
split of the training rows, never on the rows being scored.

Each public function takes (rows, train indices, validation indices) and returns
(n_validation, 5) scores.
"""
import re

import numpy as np
import torch
from torch import nn

from .data import OPTIONS, answers, folds, normalise, question_groups
from .features import eighteen_features, roberta_outputs
from .metrics import map_at_3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


class EmbeddingNN(nn.Module):
    """From scratch: an MLP over the 18 features of each option."""

    def __init__(self, in_dim=18, hidden=(128, 64), dropout=0.30):
        super().__init__()
        layers, previous = [], in_dim
        for i, size in enumerate(hidden):
            layers.append(nn.Linear(previous, size))
            if i == 0:
                layers.append(nn.BatchNorm1d(size))
            layers += [nn.ReLU(), nn.Dropout(dropout * (1 - 0.25 * i))]
            previous = size
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # (batch, 5, features)
        batch = x.shape[0]
        return self.net(x.reshape(batch * 5, -1)).reshape(batch, 5)


class CrossOptionAttentionHead(nn.Module):
    """Each option's RoBERTa vector attends to the other four before scoring."""

    def __init__(self, hidden=768, heads=8, dropout=0.20, attend=True):
        super().__init__()
        self.attend = attend
        self.proj = nn.Linear(hidden, 512)
        self.pnorm = nn.LayerNorm(512)
        self.attn = nn.MultiheadAttention(512, heads, dropout=dropout, batch_first=True)
        self.anorm = nn.LayerNorm(512)
        self.scorer = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 128), nn.GELU(),
                                    nn.Dropout(dropout * 0.5), nn.Linear(128, 1))

    def forward(self, x):  # (batch, 5, 768)
        x = self.pnorm(self.proj(x))
        if self.attend:
            mixed, _ = self.attn(x, x, x, need_weights=False)
            x = self.anorm(x + mixed)
        return self.scorer(x).squeeze(-1)


class BiLSTMAttnPool(nn.Module):
    """Two-layer BiLSTM with attention pooling over token vectors."""

    def __init__(self, input_dim=768, hidden=256, layers=2, dropout=0.40):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.ReLU(),
                                        nn.Dropout(dropout * 0.5))
        self.lstm = nn.LSTM(256, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.attn_vec = nn.Linear(hidden * 2, 1, bias=False)
        self.fc = nn.Linear(hidden * 2, 1)

    def pool(self, x, mask):  # (sequences, tokens, input_dim)
        out, _ = self.lstm(self.input_proj(x))
        weight = self.attn_vec(out).squeeze(-1).masked_fill(mask == 0, -1e4)  # ignore padding
        weight = torch.softmax(weight, dim=1).unsqueeze(-1)
        return self.fc(self.drop((weight * out).sum(dim=1))).squeeze(-1)

    def forward(self, x, mask):  # (batch, 5, tokens, input_dim), (batch, 5, tokens)
        batch = x.shape[0]
        return self.pool(x.flatten(0, 1).float(), mask.flatten(0, 1)).reshape(batch, 5)


class ScratchBiLSTM(nn.Module):
    """The same BiLSTM with its own word vectors: nothing pretrained."""

    def __init__(self, vocabulary, width=128):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, width, padding_idx=0)
        self.body = BiLSTMAttnPool(input_dim=width, hidden=128, layers=2, dropout=0.40)

    def forward(self, ids):  # (batch, 5, tokens)
        batch = ids.shape[0]
        flat = ids.flatten(0, 1).long()
        return self.body.pool(self.embed(flat), (flat != 0).long()).reshape(batch, 5)


def inner_split(rows, train, kind):
    """Hold out about a seventh of the training rows to choose the epoch."""
    subset = [rows[i] for i in train]
    fit, stop = folds(subset, kind, n=7, seed=SEED)[0]
    return train[fit], train[stop]


def fit(model, inputs, target, fit_index, stop_index, epochs, lr, batch, weight_decay=0.0):
    """inputs: tuple of arrays indexed by row. Returns the model at its best epoch."""
    torch.manual_seed(SEED)
    model.to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs, eta_min=lr / 100)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        order = rng.permutation(fit_index)
        for start in range(0, len(order), batch):
            index = order[start:start + batch]
            if len(index) < 2:
                continue
            tensors = [torch.from_numpy(a[index]).to(DEVICE) for a in inputs]
            loss = loss_fn(model(*tensors), torch.from_numpy(target[index]).to(DEVICE))
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        schedule.step()
        score = map_at_3(predict(model, inputs, stop_index), target[stop_index])
        if score > best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


def predict(model, inputs, index, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(index), batch):
            part = index[start:start + batch]
            out.append(model(*[torch.from_numpy(a[part]).to(DEVICE) for a in inputs]).float().cpu().numpy())
    return np.concatenate(out)


class DeepModel:
    """Bundles input preparation, training settings and the split used to stop."""

    def __init__(self, build_inputs, build_model, kind="grouped", **settings):
        self.build_inputs, self.build_model, self.kind, self.settings = build_inputs, build_model, kind, settings

    def __call__(self, rows, train, val):
        torch.manual_seed(SEED)
        fit_index, stop_index = inner_split(rows, np.asarray(train), self.kind)
        inputs, extra = self.build_inputs(rows, fit_index)
        model = fit(self.build_model(extra), inputs, answers(rows), fit_index, stop_index, **self.settings)
        scores = predict(model, inputs, np.asarray(val))
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return scores


def feature_inputs(rows, fit_index):
    x = eighteen_features(rows, fit_index)
    mean = x[fit_index].mean(axis=(0, 1))
    spread = x[fit_index].std(axis=(0, 1)) + 1e-6
    return (((x - mean) / spread).astype(np.float32),), None


def cls_inputs(rows, fit_index):
    return (roberta_outputs(rows)["cls"],), None


def token_inputs(rows, fit_index):
    out = roberta_outputs(rows)
    return (out["tokens"], out["mask"]), None


def word_inputs(rows, fit_index, length=80):
    words = lambda text: re.findall(r"[a-z0-9]+", text)
    vocabulary = {}
    for i in fit_index:
        for key in ("prompt",) + OPTIONS:
            for w in words(normalise(rows[i][key])):
                vocabulary.setdefault(w, len(vocabulary) + 3)  # 0 pad, 1 unknown, 2 separator
    ids = np.zeros((len(rows), 5, length), np.int64)
    for n, row in enumerate(rows):
        question = [vocabulary.get(w, 1) for w in words(normalise(row["prompt"]))][:30]
        for j, c in enumerate(OPTIONS):
            sequence = (question + [2] + [vocabulary.get(w, 1) for w in words(normalise(row[c]))])[:length]
            ids[n, j, :len(sequence)] = sequence
    return (ids,), len(vocabulary) + 3


def make_models(kind):
    """`kind` is the split the evaluation uses, so the inner split matches it."""
    return {
        "EmbeddingNN (18 features, from scratch)": DeepModel(
            feature_inputs, lambda _: EmbeddingNN(), kind, epochs=60, lr=1e-3, batch=128, weight_decay=1e-4),
        "BiLSTM, own word vectors (from scratch)": DeepModel(
            word_inputs, ScratchBiLSTM, kind, epochs=12, lr=1e-3, batch=48, weight_decay=1e-4),
        "RoBERTa vectors + option scorer": DeepModel(
            cls_inputs, lambda _: CrossOptionAttentionHead(attend=False), kind,
            epochs=12, lr=2e-4, batch=32, weight_decay=1e-2),
        "RoBERTa vectors + cross-option attention": DeepModel(
            cls_inputs, lambda _: CrossOptionAttentionHead(), kind,
            epochs=12, lr=2e-4, batch=32, weight_decay=1e-2),
        "BiLSTM on RoBERTa tokens + attention pooling": DeepModel(
            token_inputs, lambda _: BiLSTMAttnPool(), kind, epochs=10, lr=5e-4, batch=48, weight_decay=1e-4),
    }


__all__ = ["EmbeddingNN", "CrossOptionAttentionHead", "BiLSTMAttnPool", "ScratchBiLSTM", "make_models",
           "inner_split", "question_groups"]
