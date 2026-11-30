"""
Loading, cleaning and splitting the competition data.

The training file repeats itself: the same question reappears with different
instruction wording, shuffled options or a different set of wrong options. A
random split therefore puts near-copies of validation questions in training.
`question_groups` ties such rows together so a split can keep them on one side.
"""
import csv
import re
from pathlib import Path

import numpy as np

OPTIONS = ("A", "B", "C", "D", "E")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Instruction text wrapped around questions; it says nothing about the answer.
_PREFIX = re.compile(r"^\s*(pick the best possible answer|determine the correct option|identify the correct statement|"
                     r"select the most accurate option|choose the correct answer)\s*:\s*", re.IGNORECASE)
_SUFFIX = re.compile(r"\s*(among the listed options|from the following choices|from the options below|carefully)"
                     r"\s*\.?\s*$", re.IGNORECASE)


def strip_instructions(prompt: str) -> str:
    text = _PREFIX.sub("", prompt)
    while True:
        shorter = _SUFFIX.sub("", text)
        if shorter == text:
            return text.strip()
        text = shorter


def normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", strip_instructions(text).lower()))


def load(name: str = "train", folder: Path = DATA_DIR) -> list:
    with open(Path(folder) / f"{name}.csv", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def answers(rows) -> np.ndarray:
    return np.array([OPTIONS.index(r["answer"]) for r in rows])


def question_groups(rows) -> np.ndarray:
    """
    One group id per row. Rows are linked when they have the same question text,
    the same correct answer text or exactly the same five options.
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen = {}
    for i, row in enumerate(rows):
        keys = [("question", normalise(row["prompt"])),
                ("options", tuple(sorted(normalise(row[c]) for c in OPTIONS)))]
        if row.get("answer"):
            keys.append(("answer", normalise(row[row["answer"]])))
        for key in keys:
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i
    return np.array([find(i) for i in range(len(rows))])


def folds(rows, kind: str, n: int = 5, seed: int = 42):
    """
    (train indices, validation indices) pairs.

    kind="grouped": related rows stay together. Use this to judge a model.
    kind="random":  rows split independently, as the original notebooks did.
    """
    rng = np.random.default_rng(seed)
    if kind == "random":
        unit = np.arange(len(rows))
    elif kind == "grouped":
        unit = question_groups(rows)
    else:
        raise ValueError(kind)
    ids, sizes = np.unique(unit, return_counts=True)
    # Largest groups first, each into the fold that is currently smallest.
    order = sorted(range(len(ids)), key=lambda i: (-sizes[i], rng.random()))
    fold_of, load_ = {}, [0] * n
    for i in order:
        target = int(np.argmin(load_))
        fold_of[ids[i]] = target
        load_[target] += sizes[i]
    assigned = np.array([fold_of[u] for u in unit])
    index = np.arange(len(rows))
    return [(index[assigned != f], index[assigned == f]) for f in range(n)]
