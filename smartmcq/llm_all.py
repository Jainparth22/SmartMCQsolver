"""
Qwen's letter scores for every training question (no examples, so no labels used).

    python -m smartmcq.llm_all

Saved outside the repository; used to combine Qwen with the small models.
A stopped run resumes where it left off.
"""
from pathlib import Path

import numpy as np

from .data import load

SCORES = Path.home() / ".cache" / "smartmcq" / "qwen_all.npy"


def main():
    from .llm import Scorer
    rows = load("train")
    done = np.load(SCORES) if SCORES.exists() else np.full((len(rows), 5), np.nan)
    scorer = Scorer()
    todo = [i for i in range(len(rows)) if np.isnan(done[i]).any()]
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), 50):
        part = np.array(todo[start:start + 50])
        logits = scorer(rows, part)
        logits -= logits.max(1, keepdims=True)
        done[part] = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        np.save(SCORES, done)
        print(f"{start + len(part)}/{len(todo)} questions", flush=True)
    print("RESULT all questions scored")


if __name__ == "__main__":
    main()
