import numpy as np

from smartmcq.data import folds, load, normalise, question_groups, strip_instructions
from smartmcq.metrics import map_at_3


def row(prompt, options, answer):
    return {"prompt": prompt, **dict(zip("ABCDE", options)), "answer": answer}


def test_instruction_wording_is_removed():
    assert strip_instructions("Pick the best possible answer: What is DNA? carefully.") == "What is DNA?"
    assert normalise("Determine the correct option: What is DNA?") == normalise("What is DNA?")


def test_related_rows_share_a_group():
    rows = [
        row("What is DNA?", ["acid", "b", "c", "d", "e"], "A"),
        row("Select the most accurate option: What is DNA?", ["f", "g", "h", "i", "j"], "B"),  # same question
        row("Name the molecule of heredity", ["k", "acid", "l", "m", "n"], "B"),               # same answer
        row("Unrelated", ["o", "p", "q", "r", "s"], "C"),
    ]
    groups = question_groups(rows)
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_grouped_folds_never_split_a_group_and_cover_every_row():
    rows = load("train")
    groups = question_groups(rows)
    seen = []
    for train, val in folds(rows, "grouped"):
        assert not set(groups[train]) & set(groups[val])
        seen += list(val)
    assert sorted(seen) == list(range(len(rows)))


def test_map_at_3():
    scores = np.array([[5, 4, 3, 2, 1]] * 4, dtype=float)
    assert map_at_3(scores, np.array([0, 1, 2, 3])) == (1 + 1 / 2 + 1 / 3 + 0) / 4


def test_ties_earn_no_credit():
    assert map_at_3(np.zeros((3, 5)), np.array([0, 1, 2])) == 0.0
