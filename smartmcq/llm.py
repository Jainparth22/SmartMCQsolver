"""
Your "read the logits" idea with a model that fits a 4 GB graphics card.

    python -m smartmcq.llm

Qwen2.5-1.5B-Instruct sees the question and five options; the scores are its
next-token logits for the letters A to E. No training. Few-shot examples come
only from the training part of each grouped fold.

On a 4 GB card a question takes seconds, so each fold is scored on a fixed random
sample of 100 held-out questions (500 in total), not on all 2,000.
"""
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import OPTIONS, answers, folds, load, strip_instructions
from .evaluate import RESULTS
from .metrics import accuracy, map_at_3

NAME = "Qwen/Qwen2.5-1.5B-Instruct"
PER_FOLD, SEED = 100, 42


def block(row, answer=""):
    lines = [f"Question: {strip_instructions(row['prompt'])}"]
    lines += [f"{c}. {row[c]}" for c in OPTIONS]
    lines.append(f"Answer: {answer}".rstrip())
    return "\n".join(lines)


def shots_for(rows, train, per_label=1):
    """The shortest training question for each answer letter (your selection rule)."""
    chosen = []
    for letter in OPTIONS:
        candidates = sorted((i for i in train if rows[i]["answer"] == letter),
                            key=lambda i: sum(len(rows[i][c]) for c in ("prompt",) + OPTIONS))
        chosen += candidates[:per_label]
    return "".join(block(rows[i], rows[i]["answer"]) + "\n\n" for i in chosen)


class Scorer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(NAME)
        self.model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to("cuda").eval()
        self.letters = [self.tokenizer.encode(f" {c}", add_special_tokens=False)[0] for c in OPTIONS]

    def __call__(self, rows, index, shots=""):
        out = np.zeros((len(index), 5))
        for n, i in enumerate(index):
            text = ("The following are multiple choice questions with their correct answers.\n\n"
                    + shots + block(rows[i]))
            ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=3072).input_ids.to("cuda")
            with torch.no_grad():
                logits = self.model(ids, logits_to_keep=1, use_cache=False).logits[0, -1]
            out[n] = logits[self.letters].float().cpu().numpy()
        return out


def main():
    rows = load("train")
    scorer = Scorer()
    results = {"Qwen2.5-1.5B logits, zero-shot": [], "Qwen2.5-1.5B logits, 5-shot": []}
    for number, (train, val) in enumerate(folds(rows, "grouped"), 1):
        val = np.sort(np.random.default_rng(SEED).choice(val, min(PER_FOLD, len(val)), replace=False))
        truth = answers([rows[i] for i in val])
        for name, shots in zip(results, ("", shots_for(rows, train))):
            scores = scorer(rows, val, shots)
            results[name].append((map_at_3(scores, truth), accuracy(scores, truth)))
        print(f"fold {number} done: " + ", ".join(f"{n} {v[-1][0]:.3f}" for n, v in results.items()), flush=True)
    report = {name: {"map3_mean": round(float(np.mean([m for m, _ in v])), 4),
                     "map3_std": round(float(np.std([m for m, _ in v])), 4),
                     "accuracy_mean": round(float(np.mean([a for _, a in v])), 4),
                     "questions_per_fold": PER_FOLD} for name, v in results.items()}
    (RESULTS / "llm.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, r in report.items():
        print(f"RESULT {name:34} MAP@3 {r['map3_mean']:.3f} ± {r['map3_std']:.3f}", flush=True)


if __name__ == "__main__":
    main()
