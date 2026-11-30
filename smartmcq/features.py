"""
Inputs for the neural models: your 18 hand-made features and RoBERTa outputs.

Pretrained encoders see no labels, so their outputs are computed once for all
rows and cached outside the repository. Anything fitted (TF-IDF, scaling) uses
training rows only.
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import OPTIONS, normalise, strip_instructions

CACHE = Path(os.environ.get("SMARTMCQ_CACHE", Path.home() / ".cache" / "smartmcq"))
SBERT_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ROBERTA_NAME = "FacebookAI/roberta-base"
TOKENS = 80


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _cached(name, rows, build):
    """Cache by file name and row ids, so a changed dataset is not reused."""
    ids = np.array([str(r["id"]) for r in rows])
    path = CACHE / f"{name}.npz"
    if path.is_file():
        stored = np.load(path)
        if np.array_equal(stored["ids"], ids):
            return {k: stored[k] for k in stored.files if k != "ids"}
    out = build()
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, **out)
    return out


@lru_cache(maxsize=4)
def _sbert_cached(key):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(SBERT_NAME, device=_device())


def sbert_similarity(rows, cache=True):
    """(n, 5) cosine similarity between question and option."""
    def build():
        model = _sbert_cached(0)
        questions = [strip_instructions(r["prompt"]) for r in rows]
        options = [r[c] for r in rows for c in OPTIONS]
        q = model.encode(questions, batch_size=128, normalize_embeddings=True)
        o = model.encode(options, batch_size=128, normalize_embeddings=True).reshape(len(rows), 5, -1)
        return {"sim": np.einsum("nd,nkd->nk", q, o).astype(np.float32)}
    return (_cached(f"sbert_{len(rows)}", rows, build) if cache else build())["sim"]


def roberta_outputs(rows):
    """
    cls    (n, 5, 768)        first-token vector of "question </s> option"
    tokens (n, 5, 80, 768)    every token vector, float16
    mask   (n, 5, 80)         1 for real tokens, 0 for padding
    """
    def build():
        import torch
        from transformers import AutoModel, AutoTokenizer
        device = _device()
        tokenizer = AutoTokenizer.from_pretrained(ROBERTA_NAME)
        encoder = AutoModel.from_pretrained(ROBERTA_NAME, add_pooling_layer=False).to(device).eval()
        pairs = [(strip_instructions(r["prompt"]), r[c]) for r in rows for c in OPTIONS]
        cls = np.zeros((len(pairs), 768), np.float32)
        tokens = np.zeros((len(pairs), TOKENS, 768), np.float16)
        mask = np.zeros((len(pairs), TOKENS), np.uint8)
        for start in range(0, len(pairs), 32):
            batch = pairs[start:start + 32]
            enc = tokenizer([p[0] for p in batch], [p[1] for p in batch], padding="max_length",
                            truncation=True, max_length=TOKENS, return_tensors="pt").to(device)
            with torch.no_grad():
                hidden = encoder(**enc).last_hidden_state
            end = start + len(batch)
            cls[start:end] = hidden[:, 0].float().cpu().numpy()
            tokens[start:end] = hidden.half().cpu().numpy()
            mask[start:end] = enc["attention_mask"].cpu().numpy()
        shape = (len(rows), 5)
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()
        return {"cls": cls.reshape(*shape, 768), "tokens": tokens.reshape(*shape, TOKENS, 768),
                "mask": mask.reshape(*shape, TOKENS)}
    return _cached(f"roberta_{len(rows)}", rows, build)


def _rank(values):
    """1 for the largest value in each row."""
    return (-values).argsort(axis=1, kind="stable").argsort(axis=1, kind="stable") + 1


def eighteen_features(rows, fit_index, similarity=None):
    """
    Your EmbeddingNN inputs, (n, 5, 18): TF-IDF and Sentence-BERT similarity,
    option length and word count, their ranks and z-scores, and row statistics.
    TF-IDF vocabulary comes from `fit_index` rows only. Pass `similarity` to reuse
    Sentence-BERT scores that are already computed.
    """
    corpus = [normalise(rows[i][k]) for i in fit_index for k in ("prompt",) + OPTIONS]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True).fit(corpus)
    questions = vectorizer.transform([normalise(r["prompt"]) for r in rows])
    options = vectorizer.transform([normalise(r[c]) for r in rows for c in OPTIONS])
    repeated = questions[np.repeat(np.arange(len(rows)), 5)]
    tfidf = np.asarray(options.multiply(repeated).sum(axis=1)).reshape(len(rows), 5)

    sbert = sbert_similarity(rows) if similarity is None else similarity
    length = np.array([[len(r[c]) for c in OPTIONS] for r in rows], dtype=np.float32)
    words = np.array([[len(r[c].split()) for c in OPTIONS] for r in rows], dtype=np.float32)
    z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)
    row = lambda a: np.repeat(a[:, None], 5, axis=1)
    columns = [tfidf, sbert, length, words,
               _rank(tfidf), _rank(sbert), _rank(length), _rank(words),
               _rank(tfidf) == 1, _rank(sbert) == 1,
               z(tfidf), z(sbert), z(length), z(words),
               row(tfidf.mean(1)), row(tfidf.std(1)), row(sbert.mean(1)), row(sbert.std(1))]
    return np.stack([np.asarray(c, dtype=np.float32) for c in columns], axis=2)
