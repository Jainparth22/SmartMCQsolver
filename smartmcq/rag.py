"""
Retrieval-augmented answering, measured with a control.

    python -m smartmcq.fetch_wiki      # first
    python -m smartmcq.rag             # writes results/rag.json

Passages (about 100 words) come from the articles found for each question and
are ranked against the question alone. Qwen then scores the letters A to E:

  no passage        as in llm.py
  random passages   same length of text, taken from another question's articles
  BM25 passages     best three by word match
  embedding passages  best three by sentence-embedding similarity

"retrieval alone" skips Qwen: the option closest to any good passage wins.
If random passages help as much as retrieved ones, retrieval is not the reason.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .data import OPTIONS, answers, load, strip_instructions
from .evaluate import RESULTS
from .features import SBERT_NAME
from .fetch_wiki import FOLDER, keywords, sample
from .llm import PER_FOLD, Scorer, block
from .metrics import accuracy, map_at_3

PROGRESS = Path.home() / ".cache" / "smartmcq" / "rag_scores.json"
WORDS, TOP, SEED = 100, 3, 42


def passages(titles, articles):
    out = []
    for title in titles:
        words = articles.get(title, "").split()
        out += [f"{title}: " + " ".join(words[s:s + WORDS]) for s in range(0, len(words), WORDS) if words[s:s + WORDS]]
    return out


def bm25_order(prompt, found, k1=1.5, b=0.75):
    documents = [keywords(p) for p in found]
    average = np.mean([len(d) for d in documents]) or 1
    scores = np.zeros(len(found))
    for word in keywords(prompt):
        frequency = np.array([d.count(word) for d in documents], float)
        having = (frequency > 0).sum()
        idf = np.log(1 + (len(found) - having + 0.5) / (having + 0.5))
        scores += idf * frequency * (k1 + 1) / (frequency + k1 * (1 - b + b * np.array([len(d) for d in documents]) / average))
    return np.argsort(-scores, kind="stable")


def build_contexts(rows, chosen):
    """For every question: the three ways of picking passages, and retrieval-only scores."""
    from sentence_transformers import SentenceTransformer
    titles = json.loads((FOLDER / "titles.json").read_text(encoding="utf-8"))
    articles = json.loads((FOLDER / "articles.json").read_text(encoding="utf-8"))
    encoder = SentenceTransformer(SBERT_NAME, device="cpu")
    embed = lambda texts: encoder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pool = {i: passages(titles[rows[i]["id"]], articles) for i in chosen}
    rng = np.random.default_rng(SEED)
    out = {}
    for count, i in enumerate(chosen, 1):
        row, found = rows[i], pool[i]
        other = pool[i]
        while other is found or not other or set(titles[rows[i]["id"]]) & set(titles[rows[j]["id"]]):
            j = int(rng.choice(chosen))
            other = pool[j]
        entry = {"random": [other[k] for k in rng.choice(len(other), min(TOP, len(other)), replace=False)],
                 "bm25": [], "embedding": [], "alone": [0.0] * 5}
        if found:
            vectors = embed(found)
            order = np.argsort(-(vectors @ embed([strip_instructions(row["prompt"])])[0]), kind="stable")
            entry["embedding"] = [found[k] for k in order[:TOP]]
            entry["bm25"] = [found[k] for k in bm25_order(row["prompt"], found)[:TOP]]
            entry["alone"] = (embed([row[c] for c in OPTIONS]) @ vectors[order[:10]].T).max(axis=1).tolist()
        out[i] = entry
        if count % 100 == 0:
            print(f"retrieval {count}/{len(chosen)}", flush=True)
    return out


def ask(scorer, row, context):
    text = "The following is a multiple choice question with its correct answer.\n\n"
    if context:
        text += "Background:\n" + "\n".join(context) + "\n\n"
    ids = scorer.tokenizer(text + block(row), return_tensors="pt").input_ids[:, -1800:].to("cuda")
    with torch.no_grad():
        logits = scorer.model(ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    return logits[scorer.letters].float().cpu().tolist()


def main():
    rows = load("train")
    chosen = [int(i) for i in sample(rows)]
    contexts = build_contexts(rows, chosen)
    done = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    scorer = Scorer()
    for count, i in enumerate(chosen, 1):
        key = rows[i]["id"]
        if key not in done:
            done[key] = {kind: ask(scorer, rows[i], contexts[i][kind] if kind != "none" else [])
                         for kind in ("none", "random", "bm25", "embedding")}
        if count % 25 == 0 or count == len(chosen):
            PROGRESS.write_text(json.dumps(done), encoding="utf-8")
            print(f"scored {count}/{len(chosen)}", flush=True)

    kinds = {"Qwen, no passage": "none", "Qwen + random passages (control)": "random",
             "Qwen + BM25 passages": "bm25", "Qwen + embedding passages": "embedding"}
    report = {}
    for name, kind in list(kinds.items()) + [("retrieval alone, no language model", None)]:
        values = []
        for start in range(0, len(chosen), PER_FOLD):  # the sample is stored fold by fold
            part = chosen[start:start + PER_FOLD]
            scores = np.array([done[rows[i]["id"]][kind] if kind else contexts[i]["alone"] for i in part])
            truth = answers([rows[i] for i in part])
            values.append((map_at_3(scores, truth), accuracy(scores, truth)))
        report[name] = {"map3_mean": round(float(np.mean([m for m, _ in values])), 4),
                        "map3_std": round(float(np.std([m for m, _ in values])), 4),
                        "accuracy_mean": round(float(np.mean([a for _, a in values])), 4),
                        "questions_per_fold": PER_FOLD}
        print(f"RESULT {name:38} MAP@3 {report[name]['map3_mean']:.3f} ± {report[name]['map3_std']:.3f}", flush=True)
    (RESULTS / "rag.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
