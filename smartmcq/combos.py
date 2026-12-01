"""
Every combination of the approaches, and an honest check of the winner.

    python -m smartmcq.combos          # writes results/combos.json

A combination is the average of its members' scores, standardised per question.
With over a hundred combinations on the same folds, the best one looks better
than it is. So the winner is chosen on one set of folds (seed 42) and then
measured on three other fold assignments (seeds 1, 2, 3) that played no part.

If `llm_all` has been run, Qwen joins the combinations, and also becomes an
extra input of the improved network.
"""
import json
from itertools import combinations

import numpy as np
import torch

from .baselines import longest_option
from .data import answers, folds, load
from .deep import make_models
from .evaluate import RESULTS
from .improved import network
from .llm_all import SCORES
from .metrics import map_at_3
from .text_experiments import VARIANTS, cross_encoder, match_and_shape, option_words, sentence_embeddings

SELECT_SEED, CHECK_SEEDS = 42, (1, 2, 3)


def standard(scores):
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)


def members(rows):
    models = {
        "longest option": longest_option,
        "word pairs": option_words(VARIANTS["word pairs"]),
        "classic features": match_and_shape,
        "sentence embeddings": sentence_embeddings(rows),
        "cross-encoder": cross_encoder(rows),
        "original network": make_models("grouped")["EmbeddingNN (18 features, from scratch)"],
        "improved network": network(context=False),
    }
    if SCORES.exists() and not np.isnan(np.load(SCORES)).any():
        qwen = np.load(SCORES)
        models["Qwen letters"] = lambda _, train, val: qwen[val]
        models["improved network + Qwen input"] = network(context=False, extra=qwen)
    return models


def predictions(rows, models, seed):
    """[(truth, {name: scores})] for each fold."""
    out = []
    for train, val in folds(rows, "grouped", seed=seed):
        out.append((answers([rows[i] for i in val]),
                    {name: standard(model(rows, train, val)) for name, model in models.items()}))
        print(f"  seed {seed}: fold {len(out)} done", flush=True)
    return out


def evaluate(folded, chosen):
    return [map_at_3(sum(scores[name] for name in chosen), truth) for truth, scores in folded]


def summary(values):
    return {"map3_mean": round(float(np.mean(values)), 4), "map3_std": round(float(np.std(values)), 4)}


def main():
    torch.set_num_threads(4)
    rows = load("train")
    models = members(rows)
    names = list(models)
    selection = predictions(rows, models, SELECT_SEED)
    every = {chosen: float(np.mean(evaluate(selection, chosen)))
             for size in range(1, len(names) + 1) for chosen in combinations(names, size)}
    ranked = sorted(every, key=every.get, reverse=True)
    best = ranked[0]
    without_qwen = next(c for c in ranked if not any("Qwen" in n for n in c))

    checks = []
    for seed in CHECK_SEEDS:
        checks += predictions(rows, models, seed)
    wanted = {" + ".join(c): c for c in [(n,) for n in names] + [best, without_qwen]}
    report = {"combinations_tried": len(every),
              "best": " + ".join(best), "best_without_qwen": " + ".join(without_qwen),
              "selection_folds": {label: summary(evaluate(selection, c)) for label, c in wanted.items()},
              "fresh_folds": {label: summary(evaluate(checks, c)) for label, c in wanted.items()},
              "top_ten_on_selection_folds": {" + ".join(c): round(every[c], 4) for c in ranked[:10]}}
    (RESULTS / "combos.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"tried {len(every)}; best: {report['best']}; best without Qwen: {report['best_without_qwen']}")
    for label in wanted:
        print(f"RESULT {label[:90]:90} chosen-on {report['selection_folds'][label]['map3_mean']:.3f}"
              f"  fresh {report['fresh_folds'][label]['map3_mean']:.3f}", flush=True)


if __name__ == "__main__":
    main()
