"""
A second try at the from-scratch network, and what it was missing.

    python -m smartmcq.improved       # writes results/improved.json

The first network (EmbeddingNN) saw 18 numbers per option, scored each option
on its own and relied on one training run. Changes, tested one at a time:

  richer inputs   more kinds of match, writing-style clues, how each option
                  differs from the other four, and a pretrained cross-encoder
  linear path     a plain linear score runs beside the hidden layer
  context         the hidden layer also sees the average and maximum of the
                  five options, so it can compare them
  smaller, calmer one layer of 32, strong dropout and weight decay, fixed epochs
  five seeds      average five training runs

Settings were fixed before running and are not tuned on the scored rows.
"""
import json
from functools import lru_cache

import numpy as np
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from torch import nn

from .baselines import surface_table
from .data import OPTIONS, answers, folds, load, normalise, strip_instructions
from .evaluate import RESULTS
from .features import sbert_similarity
from .metrics import accuracy, map_at_3
from .text_experiments import VARIANTS, _logistic, bm25_match, cross_encoder, tfidf_match

DEVICE = "cpu"  # these networks are tiny; the graphics card is not needed


@lru_cache(maxsize=1)
def _pretrained(key):
    rows = load("train")
    everything = np.arange(len(rows))
    return sbert_similarity(rows), cross_encoder(rows)(rows, everything, everything)


def _per_question(scores):
    """Each score as it is, relative to the other options, and as a rank."""
    relative = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)
    rank = (-scores).argsort(1, kind="stable").argsort(1, kind="stable")
    return [scores, relative, rank.astype(float)]


def style_table(rows, index):
    """Writing-style clues per option: (questions, 5, 6)."""
    table = []
    for i in index:
        raw = []
        for c in OPTIONS:
            text, words = rows[i][c], normalise(rows[i][c]).split()
            count = max(len(words), 1)
            raw.append([sum(w in ENGLISH_STOP_WORDS for w in words) / count, len(set(words)) / count,
                        sum(len(w) for w in words) / count, text.count(","),
                        int(any(w in ("not", "no", "only", "never", "all") for w in words)),
                        int(text.rstrip().endswith("."))])
        raw = np.array(raw)
        table.append(np.hstack([raw, raw - raw.mean(0)]))
    return np.array(table)


def agreement_table(rows, train, index):
    """How alike each option is to the other four: (questions, 5, 2)."""
    vectoriser = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vectoriser.fit([normalise(rows[i][c]) for i in train for c in OPTIONS])
    table = []
    for i in index:
        x = vectoriser.transform([normalise(rows[i][c]) for c in OPTIONS])
        similarity = (x @ x.T).toarray()
        np.fill_diagonal(similarity, 0)
        table.append(np.stack([similarity.sum(1) / 4, similarity.max(1)], axis=1))
    return np.array(table)


def rich_features(rows, train, index, groups=("match", "shape", "style", "agreement", "pretrained")):
    """(questions, 5, features). Vocabularies come from the training rows only."""
    columns = []
    if "match" in groups:
        matchers = [tfidf_match(s) for name, s in VARIANTS.items()] + [bm25_match]
        for matcher in matchers:
            columns += _per_question(matcher(rows, train, index))
    parts = [np.stack(columns, axis=2)] if columns else []
    if "shape" in groups:
        parts.append(surface_table(rows, index))
    if "style" in groups:
        parts.append(style_table(rows, index))
    if "agreement" in groups:
        parts.append(agreement_table(rows, train, index))
    if "pretrained" in groups:
        sentence, cross = _pretrained(0)
        parts.append(np.stack(_per_question(sentence[index]) + _per_question(cross[index]), axis=2))
    return np.concatenate(parts, axis=2).astype(np.float32)


_built = {}


def standardised(rows, train, val, extra=None, groups=("match", "shape", "style", "agreement", "pretrained")):
    key = (len(rows), train.tobytes(), val.tobytes(), groups)
    if key not in _built:
        _built[key] = (rich_features(rows, train, train, groups), rich_features(rows, train, val, groups))
    train_x, val_x = _built[key]
    if extra is not None:  # (all rows, 5) scores that were computed without labels
        train_x = np.concatenate([train_x, np.stack(_per_question(extra[train]), axis=2)], axis=2)
        val_x = np.concatenate([val_x, np.stack(_per_question(extra[val]), axis=2)], axis=2)
    mean, spread = train_x.mean((0, 1)), train_x.std((0, 1)) + 1e-6
    return ((train_x - mean) / spread).astype(np.float32), ((val_x - mean) / spread).astype(np.float32)


class ContextNet(nn.Module):
    def __init__(self, width, hidden=32, linear=True, context=True, dropout=0.5):
        super().__init__()
        self.context = context
        self.line = nn.Linear(width, 1) if linear else None
        self.deep = nn.Sequential(nn.Dropout(dropout * 0.4), nn.Linear(width * (3 if context else 1), hidden),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):  # (batch, 5, width)
        seen = x
        if self.context:
            seen = torch.cat([x, x.mean(1, keepdim=True).expand_as(x), x.amax(1, keepdim=True).expand_as(x)], dim=2)
        score = self.deep(seen)
        if self.line is not None:
            score = score + self.line(x)
        return score.squeeze(-1)


def train_net(train_x, target, val_x, seed, epochs=40, **settings):
    torch.manual_seed(seed)
    model = ContextNet(train_x.shape[2], **settings)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=3e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    x, y = torch.from_numpy(train_x), torch.from_numpy(target)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        for part in np.array_split(rng.permutation(len(y)), max(1, len(y) // 64)):
            loss = nn.functional.cross_entropy(model(x[part]), y[part])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(val_x)), dim=1).numpy()


def network(seeds=5, extra=None, groups=("match", "shape", "style", "agreement", "pretrained"), **settings):
    def model(rows, train, val):
        train_x, val_x = standardised(rows, train, val, extra=extra, groups=groups)
        target = answers([rows[i] for i in train])
        return np.mean([train_net(train_x, target, val_x, 42 + s, **settings) for s in range(seeds)], axis=0)
    return model


def linear_model(rows, train, val):
    train_x, val_x = standardised(rows, train, val)
    width = train_x.shape[2]
    return _logistic(rows, train, val, train_x.reshape(-1, width), val_x.reshape(-1, width), C=0.03)


ALL = ("match", "shape", "style", "agreement", "pretrained")
LADDER = {
    "linear model on rich inputs": linear_model,
    "network, no linear path, no context, 1 seed": network(seeds=1, linear=False, context=False),
    "network, linear path, no context, 1 seed": network(seeds=1, context=False),
    "network, linear path and context, 1 seed": network(seeds=1),
    "improved network (all changes, 5 seeds)": network(),
    "linear path, no context, 5 seeds": network(context=False),
    **{f"improved network without {g} inputs": network(groups=tuple(k for k in ALL if k != g)) for g in ALL},
}


def score(rows, model, seed):
    out = []
    for train, val in folds(rows, "grouped", seed=seed):
        predicted, truth = model(rows, train, val), answers([rows[i] for i in val])
        out.append((map_at_3(predicted, truth), accuracy(predicted, truth)))
    return {"map3_mean": round(float(np.mean([m for m, _ in out])), 4),
            "map3_std": round(float(np.std([m for m, _ in out])), 4),
            "accuracy_mean": round(float(np.mean([a for _, a in out])), 4)}


def main():
    torch.set_num_threads(4)
    rows = load("train")
    report = {}
    output = RESULTS / "improved.json"
    if output.exists():
        report = json.loads(output.read_text(encoding="utf-8"))
    for name, model in LADDER.items():
        if name in report:
            continue
        report[name] = score(rows, model, seed=42)
        print(f"{name:52} grouped {report[name]['map3_mean']:.3f} ± {report[name]['map3_std']:.3f}", flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
