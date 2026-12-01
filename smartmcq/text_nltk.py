"""
Do stemming and lemmatization help? The same match and learned tests as
text_experiments.py, with the words reduced first.

    python -c "import nltk; nltk.download('wordnet')"
    python -m smartmcq.text_nltk            # writes results/text_nltk.json
"""
import json
from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import OPTIONS, load, normalise
from .evaluate import RESULTS, run

_porter, _snowball, _wordnet = PorterStemmer(), SnowballStemmer("english"), WordNetLemmatizer()

REDUCERS = {
    "no reduction": lambda word: word,
    "Porter stemming": _porter.stem,
    "Snowball stemming": _snowball.stem,
    # without part-of-speech tags: try the noun form, then the verb form
    "WordNet lemmatization": lambda word: _wordnet.lemmatize(_wordnet.lemmatize(word, "n"), "v"),
}
SPACES = {"words": (1, 1), "word pairs": (1, 2)}


def preparer(reducer):
    reduce_word = lru_cache(maxsize=None)(reducer)
    return lru_cache(maxsize=None)(lambda text: " ".join(reduce_word(w) for w in normalise(text).split()))


def match(prepare, ngrams):
    def model(rows, train, val):
        corpus = [prepare(rows[i][k]) for i in train for k in ("prompt",) + OPTIONS]
        vectoriser = TfidfVectorizer(sublinear_tf=True, ngram_range=ngrams).fit(corpus)
        question = vectoriser.transform([prepare(rows[i]["prompt"]) for i in val])
        options = vectoriser.transform([prepare(rows[i][c]) for i in val for c in OPTIONS])
        repeated = question[np.repeat(np.arange(len(val)), 5)]
        return np.asarray(options.multiply(repeated).sum(axis=1)).reshape(len(val), 5)
    return model


def learned(prepare, ngrams):
    def model(rows, train, val):
        vectoriser = TfidfVectorizer(sublinear_tf=True, ngram_range=ngrams)
        x = vectoriser.fit_transform([prepare(rows[i][c]) for i in train for c in OPTIONS])
        y = [int(rows[i]["answer"] == c) for i in train for c in OPTIONS]
        regression = LogisticRegression(max_iter=5000).fit(x, y)
        flat = vectoriser.transform([prepare(rows[i][c]) for i in val for c in OPTIONS])
        return regression.decision_function(flat).reshape(len(val), 5)
    return model


def main():
    models = {}
    for name, reducer in REDUCERS.items():
        prepare = preparer(reducer)
        for space, ngrams in SPACES.items():
            models[f"match: {space}, {name}"] = match(prepare, ngrams)
            models[f"learned: {space}, {name}"] = learned(prepare, ngrams)
    report = run(dict(sorted(models.items())), load("train"))
    (RESULTS / "text_nltk.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
