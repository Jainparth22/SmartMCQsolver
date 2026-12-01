"""
Does classic text processing help? Every variant on the same five folds.

    python -m smartmcq.text_experiments      # writes results/text.json

"match" scores need no training: how well does the option match the question?
"learned" models train a logistic regression on the training folds.
"pretrained" models were trained elsewhere and are only applied here.
"""
import json

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .baselines import longest_option, surface_table
from .data import OPTIONS, answers, load, normalise, strip_instructions
from .evaluate import RESULTS, run
from .features import sbert_similarity

CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# name -> vectoriser settings. Text is already lower-cased with punctuation removed.
VARIANTS = {
    "words": dict(),
    "words, stop words removed": dict(stop_words=list(ENGLISH_STOP_WORDS)),
    "stop words only": dict(vocabulary=sorted(ENGLISH_STOP_WORDS), token_pattern=r"\b\w+\b"),
    "word pairs": dict(ngram_range=(1, 2)),
    "character 3-5 grams": dict(analyzer="char_wb", ngram_range=(3, 5)),
}


def texts(rows, index, keys):
    return [normalise(rows[i][k]) for i in index for k in keys]


def tfidf_match(settings):
    def model(rows, train, val):
        vectoriser = TfidfVectorizer(sublinear_tf=True, **settings).fit(texts(rows, train, ("prompt",) + OPTIONS))
        question = vectoriser.transform(texts(rows, val, ("prompt",)))
        options = vectoriser.transform(texts(rows, val, OPTIONS))
        repeated = question[np.repeat(np.arange(len(val)), 5)]
        return np.asarray(options.multiply(repeated).sum(axis=1)).reshape(len(val), 5)
    return model


def bm25_match(rows, train, val, k1=1.5, b=0.75):
    """BM25 with the question as the query and each option as a document."""
    vectoriser = CountVectorizer().fit(texts(rows, train, ("prompt",) + OPTIONS))
    seen = vectoriser.transform(texts(rows, train, OPTIONS))
    frequency = np.asarray((seen > 0).sum(axis=0)).ravel()
    idf = np.log(1 + (seen.shape[0] - frequency + 0.5) / (frequency + 0.5))
    average = seen.sum() / seen.shape[0]
    options = vectoriser.transform(texts(rows, val, OPTIONS)).toarray().astype(float)
    queries = vectoriser.transform(texts(rows, val, ("prompt",))).toarray() > 0
    norm = k1 * (1 - b + b * options.sum(axis=1, keepdims=True) / average)
    weight = idf * options * (k1 + 1) / (options + norm)
    return (weight * np.repeat(queries, 5, axis=0)).sum(axis=1).reshape(len(val), 5)


def _logistic(rows, train, val, train_x, val_x, **settings):
    labels = np.array([int(rows[i]["answer"] == c) for i in train for c in OPTIONS])
    model = LogisticRegression(max_iter=5000, **settings).fit(train_x, labels)
    return model.decision_function(val_x).reshape(len(val), 5)


def option_words(settings):
    """Learns from the option text alone; the question is never read."""
    def model(rows, train, val):
        vectoriser = TfidfVectorizer(sublinear_tf=True, **settings)
        train_x = vectoriser.fit_transform(texts(rows, train, OPTIONS))
        return _logistic(rows, train, val, train_x, vectoriser.transform(texts(rows, val, OPTIONS)))
    return model


def match_and_shape(rows, train, val):
    """All match scores plus length and overlap clues, weighted by a logistic regression."""
    matchers = [tfidf_match(s) for name, s in VARIANTS.items() if name != "stop words only"] + [bm25_match]

    def table(index):
        scores = np.stack([m(rows, train, index) for m in matchers], axis=2)
        centred = scores - scores.mean(axis=1, keepdims=True)
        spread = scores.std(axis=1, keepdims=True) + 1e-9
        return np.concatenate([centred / spread, surface_table(rows, index)], axis=2).reshape(len(index) * 5, -1)

    train_x = table(train)
    mean, deviation = train_x.mean(axis=0), train_x.std(axis=0) + 1e-9
    return _logistic(rows, train, val, (train_x - mean) / deviation, (table(val) - mean) / deviation, C=0.1)


def sentence_embeddings(rows):
    similarity = sbert_similarity(rows)
    return lambda _, train, val: similarity[val]


def cross_encoder(rows):
    from sentence_transformers import CrossEncoder
    pairs = [(strip_instructions(r["prompt"]), r[c]) for r in rows for c in OPTIONS]
    scores = CrossEncoder(CROSS_ENCODER).predict(pairs, batch_size=64).reshape(len(rows), 5)
    return lambda _, train, val: scores[val]


def main():
    rows = load("train")
    models = {"Pick the longest option": longest_option}
    models.update({f"match: TF-IDF {name}": tfidf_match(s) for name, s in VARIANTS.items()})
    models["match: BM25"] = bm25_match
    models.update({f"learned: option text, {name}": option_words(s) for name, s in VARIANTS.items()})
    models["learned: match scores + length clues"] = match_and_shape
    models["pretrained: sentence embeddings (MiniLM)"] = sentence_embeddings(rows)
    models["pretrained: cross-encoder (MS MARCO MiniLM)"] = cross_encoder(rows)
    assert answers(rows).shape == (len(rows),)
    report = run(models, rows)
    (RESULTS / "text.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
