"""MAP@3 for one correct option per question: 1 / rank if it is in the top three."""
import numpy as np


def ranks(scores: np.ndarray, answer: np.ndarray) -> np.ndarray:
    """
    Position of the correct option, 1 to 5. Ties count against the model, so a
    model that gives every option the same score gets no credit for it.
    """
    correct = scores[np.arange(len(answer)), answer][:, None]
    return (scores >= correct).sum(axis=1)


def map_at_3(scores: np.ndarray, answer: np.ndarray) -> float:
    position = ranks(scores, answer)
    return float(np.mean(np.where(position <= 3, 1.0 / position, 0.0)))


def accuracy(scores: np.ndarray, answer: np.ndarray) -> float:
    return float(np.mean(ranks(scores, answer) == 1))


# Expected MAP@3 when the five options are ranked at random.
CHANCE = (1 + 1 / 2 + 1 / 3) / 5
