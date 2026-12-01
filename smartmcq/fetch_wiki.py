"""
Download the English Wikipedia articles that match the evaluation questions.

    python -m smartmcq.fetch_wiki

For each of the 500 sampled questions, Wikipedia's public search is asked for
three articles using the question's words only (never the options or the
answer). Article text is saved outside the repository; a stopped run resumes.
Text from Wikipedia is licensed CC BY-SA and is not committed.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .data import folds, load, normalise
from .llm import PER_FOLD, SEED

FOLDER = Path.home() / ".cache" / "smartmcq" / "wiki"
API = "https://en.wikipedia.org/w/api.php"
AGENT = "mcq-retrieval-experiment/1.0 (small research script)"
ARTICLES, MAX_CHARACTERS, PAUSE = 3, 30000, 1.0


def sample(rows):
    """The same questions llm.py scores."""
    return np.concatenate([np.sort(np.random.default_rng(SEED).choice(val, min(PER_FOLD, len(val)), replace=False))
                           for _, val in folds(rows, "grouped")])


def keywords(prompt):
    words = [w for w in normalise(prompt).split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return list(dict.fromkeys(words))


def call(**query):
    """One request, slowly, waiting as long as the server asks when it says so."""
    url = API + "?" + urllib.parse.urlencode({**query, "format": "json", "formatversion": 2})
    reason = None
    for attempt in range(8):
        wait = min(2 ** attempt * 5, 120)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=30) as reply:
                answer = json.load(reply)
            if "error" not in answer:
                time.sleep(PAUSE)
                return answer
            reason = answer["error"].get("code")
        except urllib.error.HTTPError as error:
            reason = f"HTTP {error.code}"
            wait = max(wait, int(error.headers.get("Retry-After") or 0))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
            reason = type(error).__name__
        print(f"waiting {wait}s after {reason}", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"Wikipedia did not answer after eight tries ({reason}); run again later.")


def search(prompt):
    """Titles for the question; the search is shortened until something matches."""
    words = keywords(prompt)
    for length in (12, 7, 4, 2):
        found = call(action="query", list="search", srsearch=" ".join(words[:length]), srlimit=ARTICLES)
        titles = [hit["title"] for hit in found["query"]["search"]]
        if titles:
            return titles
    return []


def article(title):
    pages = call(action="query", prop="extracts", explaintext=1, titles=title, redirects=1)["query"]["pages"]
    return pages[0].get("extract", "")[:MAX_CHARACTERS]


def main():
    rows = load("train")
    FOLDER.mkdir(parents=True, exist_ok=True)
    titles_file, text_file = FOLDER / "titles.json", FOLDER / "articles.json"
    titles = json.loads(titles_file.read_text(encoding="utf-8")) if titles_file.exists() else {}
    text = json.loads(text_file.read_text(encoding="utf-8")) if text_file.exists() else {}
    chosen = sample(rows)
    for count, i in enumerate(chosen, 1):
        key = rows[i]["id"]
        if key not in titles:
            titles[key] = search(rows[i]["prompt"])
        for title in titles[key]:
            if title not in text:
                text[title] = article(title)
        if count % 5 == 0 or count == len(chosen):
            titles_file.write_text(json.dumps(titles), encoding="utf-8")
            text_file.write_text(json.dumps(text), encoding="utf-8")
            size = sum(len(t.encode()) for t in text.values()) / 1e6
            print(f"{count}/{len(chosen)} questions, {len(text)} articles, {size:.1f} MB of text", flush=True)
    print(f"RESULT done; questions with no article: {sum(not titles[rows[i]['id']] for i in chosen)}")


if __name__ == "__main__":
    main()
