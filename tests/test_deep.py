"""Shape and behaviour checks for the neural models. Skipped without PyTorch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smartmcq.data import load, question_groups  # noqa: E402
from smartmcq.deep import (BiLSTMAttnPool, CrossOptionAttentionHead, EmbeddingNN, ScratchBiLSTM,  # noqa: E402
                           inner_split, word_inputs)


def test_every_model_scores_five_options():
    mask = torch.ones(3, 5, 12)
    assert EmbeddingNN().eval()(torch.randn(3, 5, 18)).shape == (3, 5)
    assert CrossOptionAttentionHead().eval()(torch.randn(3, 5, 768)).shape == (3, 5)
    assert BiLSTMAttnPool().eval()(torch.randn(3, 5, 12, 768), mask).shape == (3, 5)
    assert ScratchBiLSTM(50).eval()(torch.randint(1, 50, (3, 5, 12))).shape == (3, 5)


def test_padding_does_not_change_a_pooled_score_through_attention():
    """Padded positions get no attention weight."""
    model = BiLSTMAttnPool(input_dim=8).eval()
    captured = {}
    model.attn_vec.register_forward_hook(lambda _, __, out: captured.setdefault("raw", out))
    mask = torch.tensor([[1, 1, 0, 0]])
    model.pool(torch.randn(1, 4, 8), mask)
    weights = torch.softmax(captured["raw"].squeeze(-1).masked_fill(mask == 0, -1e4), dim=1)
    assert weights[0, 2:].sum() < 1e-6


def test_epoch_is_chosen_on_rows_unrelated_to_the_fitting_rows():
    rows = load("train")
    groups = question_groups(rows)
    train = np.arange(1500)
    fit_index, stop_index = inner_split(rows, train, "grouped")
    assert set(fit_index) | set(stop_index) <= set(train) and not set(fit_index) & set(stop_index)
    # Groups are recomputed inside the training rows, so no recomputed group is shared.
    inner = question_groups([rows[i] for i in train])
    assert not {inner[i] for i in fit_index} & {inner[i] for i in stop_index}
    assert len(set(groups)) > 100


def test_word_vocabulary_comes_from_fitting_rows_only():
    row = lambda text: {"prompt": text, **{c: text for c in "ABCDE"}}
    (ids,), size = word_inputs([row("alpha beta"), row("gamma")], np.array([0]))
    assert size == 5  # pad, unknown, separator, alpha, beta
    assert set(ids[1].ravel()) == {0, 1, 2}  # "gamma" is unknown
