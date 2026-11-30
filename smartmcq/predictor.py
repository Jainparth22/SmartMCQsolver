"""
Score one new question with the model that did best on unfamiliar questions:
the from-scratch EmbeddingNN over 18 features.
"""
import numpy as np
import torch

from .data import OPTIONS, answers
from .deep import DEVICE, EmbeddingNN, fit, inner_split, predict
from .features import eighteen_features, sbert_similarity


class Predictor:
    def __init__(self, rows):
        torch.manual_seed(42)
        self.rows = rows
        everything = np.arange(len(rows))
        self.fit_index, stop_index = inner_split(rows, everything, "grouped")
        self.similarity = sbert_similarity(rows)
        x = eighteen_features(rows, self.fit_index, self.similarity)
        self.mean = x[self.fit_index].mean(axis=(0, 1))
        self.spread = x[self.fit_index].std(axis=(0, 1)) + 1e-6
        self.model = fit(EmbeddingNN(), (self._scale(x),), answers(rows), self.fit_index, stop_index,
                         epochs=60, lr=1e-3, batch=128, weight_decay=1e-4)

    def _scale(self, x):
        return ((x - self.mean) / self.spread).astype(np.float32)

    def __call__(self, prompt, options):
        """Five probabilities, one per option, in A to E order."""
        if not prompt.strip() or len(options) != 5 or not all(o.strip() for o in options):
            raise ValueError("A question and five non-empty options are needed.")
        row = {"id": "query", "prompt": prompt, **dict(zip(OPTIONS, options))}
        similarity = np.vstack([self.similarity, sbert_similarity([row], cache=False)])
        x = eighteen_features(self.rows + [row], self.fit_index, similarity)
        logits = predict(self.model, (self._scale(x[-1:]),), np.array([0]))[0]
        return torch.softmax(torch.from_numpy(logits), dim=0).numpy()


__all__ = ["Predictor", "DEVICE"]
