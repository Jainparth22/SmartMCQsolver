"""
Models every deep model has to beat.

Each takes (rows, train indices, validation indices) and returns an
(n_validation, 5) array of scores.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import OPTIONS, answers, normalise


def longest_option(rows, train, val):
    return np.array([[len(rows[i][c]) for c in OPTIONS] for i in val], dtype=float)


def tfidf_similarity(rows, train, val):
    """Cosine similarity between question and option (your first approach)."""
    corpus = [normalise(rows[i][k]) for i in train for k in ("prompt",) + OPTIONS]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True).fit(corpus)
    out = []
    for i in val:
        question = vectorizer.transform([normalise(rows[i]["prompt"])])
        options = vectorizer.transform([normalise(rows[i][c]) for c in OPTIONS])
        out.append((options @ question.T).toarray().ravel())
    return np.array(out)


def option_memoriser(rows, train, val):
    """
    Knows no science and never reads the question: it only learns which option
    texts were correct in training. A high score means the split leaks.
    """
    texts = [normalise(rows[i][c]) for i in train for c in OPTIONS]
    labels = [int(rows[i]["answer"] == c) for i in train for c in OPTIONS]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    model = LogisticRegression(C=30, max_iter=3000).fit(vectorizer.fit_transform(texts), labels)
    flat = vectorizer.transform([normalise(rows[i][c]) for i in val for c in OPTIONS])
    return model.predict_proba(flat)[:, 1].reshape(len(val), 5)


def surface_table(rows, index):
    """Length and word-overlap numbers per option, plus each one relative to its row."""
    table = []
    for i in index:
        question = set(normalise(rows[i]["prompt"]).split())
        raw = []
        for c in OPTIONS:
            words = normalise(rows[i][c]).split()
            shared = len(question & set(words))
            union = len(question | set(words))
            raw.append([len(rows[i][c]), len(words), shared / union if union else 0.0,
                        int(any(w.isdigit() for w in words))])
        raw = np.array(raw, dtype=float)
        spread = raw.std(axis=0) + 1e-9
        rank = (-raw).argsort(axis=0).argsort(axis=0) + 1
        table.append(np.hstack([raw, (raw - raw.mean(axis=0)) / spread, rank]))
    return np.array(table)  # (questions, 5, features)


def surface_features(rows, train, val):
    """Gradient boosting on surface clues only (your 'shortcut' experiment)."""
    x = surface_table(rows, train)
    y = np.zeros((len(train), 5), dtype=int)
    y[np.arange(len(train)), answers([rows[i] for i in train])] = 1
    model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(x.reshape(-1, x.shape[2]), y.ravel())
    v = surface_table(rows, val)
    return model.predict_proba(v.reshape(-1, v.shape[2]))[:, 1].reshape(len(val), 5)


BASELINES = {
    "Longest option": longest_option,
    "TF-IDF similarity": tfidf_similarity,
    "Surface clues + gradient boosting": surface_features,
    "Option memoriser (leak detector)": option_memoriser,
}
