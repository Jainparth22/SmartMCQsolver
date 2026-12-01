"""
More ways of asking the same small language model, on the same 500 questions.

    python -m smartmcq.llm_variants       # writes results/llm_variants.json

letters, one order      logits of A-E, as in llm.py (no examples)
letters, five orders    the same, averaged over five rotations of the options
perplexity              how likely the model finds each option's own text
blend                   letters (five orders) plus the classic-feature model

Scores per question are saved as they are computed, so a stopped run resumes.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .data import OPTIONS, answers, folds, load, strip_instructions
from .evaluate import RESULTS
from .llm import PER_FOLD, SEED, Scorer, block
from .metrics import accuracy, map_at_3
from .text_experiments import match_and_shape

PROGRESS = Path.home() / ".cache" / "smartmcq" / "llm_variants.json"


def rotated(row, shift):
    """The same question with the options moved `shift` places."""
    texts = [row[c] for c in OPTIONS]
    return {**row, **{c: texts[(i + shift) % 5] for i, c in enumerate(OPTIONS)}}


def letters(scorer, row, shift):
    """Probabilities for the original options A-E when shown rotated by `shift`."""
    shown = scorer([rotated(row, shift)], np.array([0]))[0]
    probability = np.exp(shown - shown.max())
    probability /= probability.sum()
    return np.roll(probability, shift)


def option_likelihood(scorer, row):
    """(mean, total) log-probability of each option's text after the question."""
    tokenizer, model = scorer.tokenizer, scorer.model
    head = tokenizer(f"Question: {strip_instructions(row['prompt'])}\nAnswer:", return_tensors="pt").input_ids[0]
    mean, total = [], []
    for letter in OPTIONS:
        tail = tokenizer(" " + row[letter], add_special_tokens=False, return_tensors="pt").input_ids[0][:400]
        ids = torch.cat([head, tail]).unsqueeze(0).to("cuda")
        with torch.no_grad():
            logits = model(ids, use_cache=False, logits_to_keep=len(tail) + 1).logits[0, :-1]
        chosen = torch.log_softmax(logits.float(), dim=-1).gather(1, tail.to("cuda").unsqueeze(1))
        mean.append(chosen.mean().item())
        total.append(chosen.sum().item())
    return mean, total


def standard(scores):
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)


def main():
    rows = load("train")
    done = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    splits = [(train, np.sort(np.random.default_rng(SEED).choice(val, min(PER_FOLD, len(val)), replace=False)))
              for train, val in folds(rows, "grouped")]
    scorer = Scorer()
    results = {}
    for number, (train, val) in enumerate(splits, 1):
        for count, i in enumerate(val, 1):
            key = rows[i]["id"]
            if key not in done:
                mean, total = option_likelihood(scorer, rows[i])
                done[key] = {"letters": [letters(scorer, rows[i], s).tolist() for s in range(5)],
                             "mean": mean, "total": total}
                if count % 20 == 0:
                    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
                    PROGRESS.write_text(json.dumps(done), encoding="utf-8")
                    print(f"fold {number}: {count}/{len(val)} questions", flush=True)
        PROGRESS.write_text(json.dumps(done), encoding="utf-8")
        saved = [done[rows[i]["id"]] for i in val]
        single = np.array([s["letters"][0] for s in saved])
        five = np.array([np.mean(s["letters"], axis=0) for s in saved])
        features = match_and_shape(rows, train, val)
        variants = {
            "letters, one order": single,
            "letters, five orders": five,
            "perplexity, mean per token": np.array([s["mean"] for s in saved]),
            "perplexity, total": np.array([s["total"] for s in saved]),
            "blend: letters (five orders) + classic features": standard(five) + 0.5 * standard(features),
            "classic features alone (same questions)": features,
        }
        truth = answers([rows[i] for i in val])
        for name, scores in variants.items():
            results.setdefault(name, []).append((map_at_3(scores, truth), accuracy(scores, truth)))
        print(f"fold {number} done: " + ", ".join(f"{n} {v[-1][0]:.3f}" for n, v in results.items()), flush=True)
    report = {name: {"map3_mean": round(float(np.mean([m for m, _ in v])), 4),
                     "map3_std": round(float(np.std([m for m, _ in v])), 4),
                     "accuracy_mean": round(float(np.mean([a for _, a in v])), 4),
                     "questions_per_fold": PER_FOLD} for name, v in results.items()}
    (RESULTS / "llm_variants.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, r in report.items():
        print(f"RESULT {name:48} MAP@3 {r['map3_mean']:.3f} ± {r['map3_std']:.3f}", flush=True)


if __name__ == "__main__":
    main()
