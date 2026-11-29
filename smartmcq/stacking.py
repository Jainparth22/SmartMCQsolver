"""
Your stacking idea, done two ways.

    python -m smartmcq.stacking

"in-sample": the second-level model learns from base-model scores on the very
rows those models were trained on (as in the original notebook).
"out-of-fold": it learns from scores on rows each base model did not see.

Grouped folds only.
"""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import answers, folds, load
from .deep import make_models
from .evaluate import RESULTS
from .features import eighteen_features
from .metrics import accuracy, map_at_3

BASE = ("EmbeddingNN (18 features, from scratch)", "RoBERTa vectors + cross-option attention",
        "BiLSTM on RoBERTa tokens + attention pooling")


def meta_table(rows, fit_index, index, scores):
    """Per option: each model's min-max score and rank, plus the 18 features."""
    columns = []
    for s in scores:
        low, high = s.min(1, keepdims=True), s.max(1, keepdims=True)
        columns.append((s - low) / (high - low + 1e-8))
        columns.append((-s).argsort(1).argsort(1) + 1)
    return np.concatenate([np.stack(columns, axis=2), eighteen_features(rows, fit_index)[index]], axis=2)


def second_level(table, rows, index):
    target = np.zeros((len(index), 5), int)
    target[np.arange(len(index)), answers([rows[i] for i in index])] = 1
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=200, random_state=42)
    model.fit(table.reshape(-1, table.shape[2]), target.ravel())
    return lambda t: model.predict_proba(t.reshape(-1, t.shape[2]))[:, 1].reshape(len(t), 5)


def main():
    rows = load("train")
    results = {k: [] for k in ("average of the three", "stack, in-sample", "stack, out-of-fold")}
    for number, (train, val) in enumerate(folds(rows, "grouped"), 1):
        subset = [rows[i] for i in train]
        both = np.concatenate([train, val])
        # Base models trained on all of `train`, scored on train (in-sample) and val.
        full = [make_models("grouped")[name](rows, train, both) for name in BASE]
        in_sample = [s[:len(train)] for s in full]
        on_val = [s[len(train):] for s in full]
        # Out-of-fold scores for the training rows.
        out_of_fold = [np.zeros((len(train), 5)) for _ in BASE]
        for inner_fit, inner_hold in folds(subset, "grouped", n=3):
            for k, name in enumerate(BASE):
                out_of_fold[k][inner_hold] = make_models("grouped")[name](rows, train[inner_fit], train[inner_hold])

        truth = answers([rows[i] for i in val])
        val_table = meta_table(rows, train, val, on_val)
        scaled = [(s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-8) for s in on_val]
        predicted = {
            "average of the three": sum(scaled),
            "stack, in-sample": second_level(meta_table(rows, train, train, in_sample), rows, train)(val_table),
            "stack, out-of-fold": second_level(meta_table(rows, train, train, out_of_fold), rows, train)(val_table),
        }
        for name, scores in predicted.items():
            results[name].append((map_at_3(scores, truth), accuracy(scores, truth)))
        print(f"fold {number} done: " + ", ".join(f"{n} {v[-1][0]:.3f}" for n, v in results.items()), flush=True)

    report = {name: {"map3_mean": round(float(np.mean([m for m, _ in v])), 4),
                     "map3_std": round(float(np.std([m for m, _ in v])), 4),
                     "accuracy_mean": round(float(np.mean([a for _, a in v])), 4)} for name, v in results.items()}
    (RESULTS / "stacking.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, r in report.items():
        print(f"RESULT {name:24} MAP@3 {r['map3_mean']:.3f} ± {r['map3_std']:.3f}", flush=True)


if __name__ == "__main__":
    main()
