# Deployment — Streamlit Web App

A live demo of the Smart MCQ Solver using TF-IDF and Sentence-BERT models.

## Files

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `DEPLOY_GUIDE.md` | Step-by-step HuggingFace Spaces deployment |
| `README.md` | HuggingFace Spaces configuration metadata |

## Features

- Enter any MCQ question + 5 options
- Real-time scoring by TF-IDF (from scratch) and Sentence-BERT (pretrained)
- Interactive Plotly bar chart comparing per-option similarity scores
- 3 built-in science MCQ examples (organelle, photosynthesis, DNA bases)
- Explanation of the full XGBoost + LightGBM ensemble approach

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to HuggingFace Spaces

See `DEPLOY_GUIDE.md` for full instructions.

Quick version:
1. Create a Space (SDK: Streamlit)
2. Upload app.py, requirements.txt, README.md
3. The Space auto-deploys on push
