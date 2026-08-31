# Deep Learning — 3 Required Models (FINAL SOLUTION)

> **Start here. This is the most important folder.**

## The 3 Models

The course required 3 unique models: one from scratch, one pretrained, one additional.
All 3 are in `mcq_3models_v3_colab.ipynb`. This is the notebook that produced the final score.

### Model 1 — EmbeddingNN (FROM SCRATCH)
- Zero pretrained weights anywhere
- 18 hand-crafted features per option: TF-IDF similarity, SBERT similarity, character length, word count, relative ranks within the row, z-scores, binary rank flags, row statistics
- 3-layer MLP: Linear(18->128) + BatchNorm + ReLU -> Linear(128->64) -> Linear(64->1)
- CrossEntropyLoss over 5 option scores per question
- Kaggle: Public 0.626, Private 0.633

### Model 2 — RoBERTa + Cross-Option Attention (PRETRAINED)
- Frozen roberta-base (125M parameters) as feature extractor
- CLS embedding (768-dim) for each (question, option) pair
- KEY INNOVATION: 8-head self-attention applied across ALL 5 options simultaneously
  Option A can attend to B, C, D, E before deciding its score
- Kaggle: Public 0.496, Private 0.475

### Model 3 — BiLSTM + Frozen RoBERTa Features (THIRD MODEL)
- Frozen RoBERTa token-level embeddings (768-dim) replace GloVe word vectors
- This is why this version beats v1/v2: RoBERTa token embeddings carry factual world knowledge
  GloVe: "mitochondria" appears near "cell" (word co-occurrence)
  RoBERTa: "mitochondria" in context of "ATP production" (factual knowledge)
- Input projection: Linear(768->256) + LayerNorm
- 2-layer Bidirectional LSTM (hidden=256, dropout=0.40)
- Attention Pooling: learned weights over all token positions (not just final hidden state)
- Kaggle: Public 0.751 — BEST INDIVIDUAL MODEL

### LightGBM Meta-Learner (Stacking Ensemble)
- Combines all 3 models via stacked generalization (Wolpert, 1992)
- 24 features: normalized scores + ranks from all 3 models + 18 EmbNN features
- Learns conditional combination: "when BiLSTM and EmbNN agree, weight 90%; when uncertain, use z-score features"
- Final: Private 0.75084, Public 0.74937 PASS

## Notebook Versions

| File | BiLSTM Input | Model 2 | Score |
|---|---|---|---|
| `mcq_3models_colab.ipynb` | GloVe 100d | Zero-shot NLI | Lowest |
| `mcq_3models_v2_colab.ipynb` | GloVe + attn pool | Trained attn head | Middle |
| `mcq_3models_v3_colab.ipynb` | **RoBERTa 768d** | **Trained attn head** | **BEST — USE THIS** |

## Runtime

~58 minutes on Kaggle T4 GPU. Outputs 7 submission CSV files ranked by expected score.
