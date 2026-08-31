# Kaggle Submission Notebooks

These are the official competition notebooks submitted under roll number 23f2003877.

## Notebooks

### `dl-23f2003877-notebook-t22026_final.ipynb` — BEST (Private 0.75084)
The final DL submission notebook containing:
- Model 1: EmbeddingNN (18-feature PyTorch MLP, from scratch)
- Model 2: RoBERTa + Cross-Option Attention Head
- Model 3: BiLSTM on frozen RoBERTa token embeddings
- LightGBM meta-learner stacking all 3 models
- 3+ WandB runs
- Full preprocessing pipeline

**Score:** Private 0.75084 | Public 0.74937 | Cutoff: 0.73 | PASS

### `dl-23f2003877-notebook-t22026_old.ipynb` — Original (Private 0.74272)
The earlier XGBoost + LightGBM trick notebook. Feature engineering on TF-IDF and SBERT similarity scores with relative rank features.

**Score:** Private 0.74272 | Cutoff: 0.73 | PASS

## How to Re-run on Kaggle

1. Go to [Smart MCQ Solver Challenge](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)
2. Notebooks tab -> New Notebook -> Import Notebook -> upload file
3. Right panel -> Accelerator -> GPU T4 x1
4. Right panel -> Add Data -> smart-mcq-solver-challenge
5. Notebook Secrets -> Add WANDB_API_KEY
6. Session -> Run All
