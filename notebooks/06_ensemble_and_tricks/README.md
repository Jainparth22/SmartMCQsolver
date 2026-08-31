# Ensemble & Feature Engineering — Crossing the 0.73 Threshold

## The Approach That Passed

The XGBoost + LightGBM ensemble on 80 relative rank features (0.74272) was the first approach to cross the required 0.73 cutoff — without any LLM, without any fine-tuning.

## The Feature Engineering (80 features per question)

For each of 5 options (A, B, C, D, E), compute:

| Feature Group | Count | Description |
|---|---|---|
| TF-IDF cosine sim | 5 | Raw similarity per option |
| SBERT cosine sim | 5 | Dense semantic similarity per option |
| Character length | 5 | Length of each option string |
| Word count | 5 | Word count per option |
| TF-IDF rank within row | 5 | 1=highest TF-IDF, 5=lowest |
| SBERT rank within row | 5 | 1=highest SBERT, 5=lowest |
| Char length rank | 5 | Relative rank of option length |
| Word count rank | 5 | Relative rank of word count |
| TF-IDF is-rank-1 flag | 5 | Binary: is this the top TF-IDF option? |
| SBERT is-rank-1 flag | 5 | Binary: is this the top SBERT option? |
| TF-IDF z-score | 5 | (val - row_mean) / row_std |
| SBERT z-score | 5 | (val - row_mean) / row_std |
| Char z-score | 5 | (val - row_mean) / row_std |
| Word count z-score | 5 | (val - row_mean) / row_std |

The rank and z-score features dominate. Absolute cosine similarity is noisy; relative position within the row is discriminative.

## Notebooks

| File | Score |
|---|---|
| `mcq_xgboost_shortcut.ipynb` | Early XGBoost experiment |
| `mcq_xgboost_shortcut_kaggle.ipynb` | Kaggle version |
| `mcq_xgboost_v2_kaggle.ipynb` | Full 80-feature version: ~0.742 |
| `mcq_cheat_v3_kaggle.ipynb` | **0.45 XGB + 0.55 LGB = 0.74272 PASS** |
| `mcq_m1_m2_hybrid.ipynb` | TF-IDF + SBERT hybrid |
| `mcq_m1_m2_hybrid_kaggle.ipynb` | Kaggle version |
| `mcq_m5_ensemble_colab.ipynb` | Milestone 5: logit extraction, Borda count |
