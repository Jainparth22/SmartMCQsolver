# Demo

A one-page Streamlit app. Type a question and five options; it ranks them with the
from-scratch EmbeddingNN, the model that did best on unfamiliar questions, and shows
the experiment results.

## Run locally

From the repository root:

```bash
pip install -r deployment/requirements.txt
streamlit run deployment/app.py
```

The first question trains the model, which takes under a minute on a CPU. The first
run also downloads the MiniLM sentence encoder (about 90 MB).

## Host it

On Streamlit Community Cloud: create an app from this repository, branch `main`,
main file `deployment/app.py`. It reads `deployment/requirements.txt`.
