# Milestone 1 & 2 — NLP Foundation & Semantic Similarity

## Notebooks

### `smart_mcq_solver_final.ipynb`
The primary milestone notebook covering the entire classical NLP pipeline.

**Contains:**
- Milestone 1: TF-IDF cosine similarity (from scratch, no pretrained weights)
- Milestone 2: Sentence-BERT dense embeddings + NLI DeBERTa cross-encoder
- Weighted ensemble of all 3 classical models
- MAP@3 metric implemented from scratch
- 5 WandB experiment runs

**How to run:** Upload to Kaggle, add `smart-mcq-solver-challenge` dataset, Run All.

**Scores:**
| Model | MAP@3 |
|---|---|
| TF-IDF (from scratch) | ~0.294 |
| Sentence-BERT | ~0.394 |
| NLI DeBERTa zero-shot | ~0.494 |
| Weighted ensemble | ~0.60 (train) |
