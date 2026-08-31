<div align="center">

# 🧠 Smart MCQ Solver
### Deep Learning & Generative AI Project — IITM Diploma

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![WandB](https://img.shields.io/badge/W%26B-10_Runs_Tracked-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=black)](https://wandb.ai)
[![Kaggle](https://img.shields.io/badge/Kaggle-0.75084_MAP@3-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://kaggle.com)
[![Score](https://img.shields.io/badge/Cutoff_0.73-PASSED_%E2%9C%85-2ECC71?style=for-the-badge)](https://kaggle.com)

**Student:** `23f2003877` | **Course:** Deep Learning & Generative AI Project | **Term:** T2-2026

**🏆 Final Score: Private `0.75084` | Public `0.74937` | Required: `0.73` | STATUS: PASS**

*10 weeks · 16 approaches · 25+ notebooks · 10 WandB runs · journey: 0.270 → 0.75084*

</div>

---

## 🗺️ Navigate This Repository

Each row links to that folder's dedicated README for deep-dives.

| Section | Folder | What's Inside |
|---|---|---|
| 📊 Baseline NLP | [`notebooks/01_baseline_nlp/`](notebooks/01_baseline_nlp/README.md) | TF-IDF (scratch), SBERT, NLI DeBERTa — Milestones 1 & 2 |
| 🔧 Fine-Tuning | [`notebooks/02_finetuning/`](notebooks/02_finetuning/README.md) | DeBERTa full + LoRA — The most important failure |
| 🔍 RAG Retrieval | [`notebooks/03_rag_retrieval/`](notebooks/03_rag_retrieval/README.md) | Wikipedia RAG + Qwen-7B before/after proof |
| ⚡ LLM Logit Scoring | [`notebooks/04_llm_logit_scoring/`](notebooks/04_llm_logit_scoring/README.md) | THE BREAKTHROUGH — 0.494 → 0.705 in one insight |
| 🦾 Large Models 14B | [`notebooks/05_large_models_14b/`](notebooks/05_large_models_14b/README.md) | Qwen-14B on dual T4 GPUs |
| 🎯 Ensemble & Tricks | [`notebooks/06_ensemble_and_tricks/`](notebooks/06_ensemble_and_tricks/README.md) | XGBoost + LightGBM — First to cross 0.73 |
| 🏆 Final DL Models | [`notebooks/07_deep_learning_3models/`](notebooks/07_deep_learning_3models/README.md) | 3 required DL models → 0.75084 final |
| 🌐 API Experiments | [`notebooks/08_api_experiments/`](notebooks/08_api_experiments/README.md) | Groq, Gemini — documented failures |
| 📤 Kaggle Submission | [`kaggle_submission/`](kaggle_submission/README.md) | Official submitted notebooks |
| 🚀 Deployment | [`deployment/`](deployment/README.md) | Streamlit app for HuggingFace Spaces |
| 🐍 Scripts | [`scripts/`](scripts/README.md) | Local API inference scripts |
| 📝 Reports | [`reports/`](reports/README.md) | 683-line technical report |
| 📚 Docs | [`docs/`](docs/README.md) | Journey, experiment logs, context |
| 📦 Data | [`data/`](data/README.md) | train.csv, test.csv, sample_submission.csv |

---

## 📖 The Problem

```
Input:  Question + 5 options (A B C D E)
Output: Top-3 answer labels in ranked order (e.g., "B A C")
Domain: STEM — Biology, Chemistry, Physics, Earth Science
Metric: MAP@3 (Mean Average Precision at 3)
```

**MAP@3 scoring:**

| Correct answer position | Score |
|---|---|
| Rank 1 | 1.000 |
| Rank 2 | 0.500 |
| Rank 3 | 0.333 |
| Not in top 3 | 0.000 |

The naive baseline (always predict A B C) scores ~0.27. The binding constraint: **~2,000 training rows** of STEM science questions. You cannot learn factual world knowledge from 2,000 examples. Every architectural decision in this project flows from this single fact.

```python
# MAP@3 — implemented from scratch, no external library
def apk(actual, predicted, k=3):
    predicted = predicted[:k]
    score, num_hits = 0.0, 0.0
    for i, p in enumerate(predicted):
        if p == actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    return score / min(1, k)

def mapk(actuals, predictions, k=3):
    return float(np.mean([apk(a, p, k) for a, p in zip(actuals, predictions)]))
```

---

## 📈 The Complete Score Timeline

> Every score was obtained on the real Kaggle leaderboard. No local-only cherry-picking.

```
0.270  ████░░░░░░░░░░░░░░  Naive (always A B C)
0.294  █████░░░░░░░░░░░░░  TF-IDF Cosine (from scratch)
0.352  ██████░░░░░░░░░░░░  DeBERTa Fine-Tuned — WORSE than zero-shot!
0.394  ███████░░░░░░░░░░░  Sentence-BERT
0.494  █████████░░░░░░░░░  NLI DeBERTa Zero-Shot
0.626  ████████████░░░░░░  Qwen-7B Zero-Shot Logit
0.640  ████████████░░░░░░  Qwen-7B Perplexity
0.705  █████████████░░░░░  Qwen-7B 5-Shot Logit ⭐
0.742  ██████████████░░░░  XGBoost + LightGBM ✅ (crosses 0.73)
0.751  ██████████████░░░░  BiLSTM + RoBERTa (best individual model)
0.751  ██████████████░░░░  LightGBM Meta-Learner — Private 0.75084 🏆
```

| # | Approach | Folder | Score | Status |
|---|---|---|---|---|
| 0 | Naive (always A B C) | — | 0.270 | Control |
| 1 | TF-IDF Cosine | [`01_baseline_nlp`](notebooks/01_baseline_nlp/README.md) | 0.294 | Milestone 1 |
| 2 | Sentence-BERT | [`01_baseline_nlp`](notebooks/01_baseline_nlp/README.md) | 0.394 | Milestone 2 |
| 3 | DeBERTa Full Fine-Tune | [`02_finetuning`](notebooks/02_finetuning/README.md) | **0.352 WORSE** | Milestone 4 |
| 4 | NLI DeBERTa Zero-Shot | [`01_baseline_nlp`](notebooks/01_baseline_nlp/README.md) | 0.494 | Milestone 2 ext |
| 5 | LoRA DeBERTa | [`02_finetuning`](notebooks/02_finetuning/README.md) | ~0.40 | Milestone 4 |
| 6 | LLM Text Generation | [`04_llm_logit_scoring`](notebooks/04_llm_logit_scoring/README.md) | ~0.55 (fragile) | Experiment |
| 7 | Qwen-7B Zero-Shot Logit | [`04_llm_logit_scoring`](notebooks/04_llm_logit_scoring/README.md) | 0.626 | Milestone 5 |
| 8 | Qwen-7B Perplexity | [`04_llm_logit_scoring`](notebooks/04_llm_logit_scoring/README.md) | 0.640 | Experiment |
| 9 | **Qwen-7B 5-Shot Logit** ⭐ | [`04_llm_logit_scoring`](notebooks/04_llm_logit_scoring/README.md) | **0.70490** | Best LLM |
| 10 | XGBoost + LGB Ensemble | [`06_ensemble_and_tricks`](notebooks/06_ensemble_and_tricks/README.md) | **0.74272 ✅** | PASS |
| 11 | EmbeddingNN (scratch) | [`07_deep_learning_3models`](notebooks/07_deep_learning_3models/README.md) | Pub 0.626 / Priv 0.633 | DL Model 1 |
| 12 | RoBERTa + Cross-Opt Attn | [`07_deep_learning_3models`](notebooks/07_deep_learning_3models/README.md) | Pub 0.496 / Priv 0.475 | DL Model 2 |
| 13 | **BiLSTM + RoBERTa Feats** ⭐ | [`07_deep_learning_3models`](notebooks/07_deep_learning_3models/README.md) | **Pub 0.751 / Priv 0.722** | DL Model 3 |
| 14 | **LightGBM Meta-Learner** 🏆 | [`kaggle_submission`](kaggle_submission/README.md) | **Priv 0.75084** | FINAL BEST |

---

## 🧭 My Journey — From 0.294 to 0.75084

### 📁 [Phase 1 — Classical NLP Baseline (Jun 22 – Jul 8)](notebooks/01_baseline_nlp/README.md)

Every serious ML project starts with the simplest possible baseline.

**TF-IDF Cosine Similarity → 0.294**
Built a 50,000-feature sparse vocabulary from scratch using `TfidfVectorizer(ngram_range=(1,2), max_features=50000, sublinear_tf=True)`. Ranked each option by cosine similarity to the question. Only 0.024 above the naive baseline. TF-IDF has zero semantic understanding — it measures keyword overlap. "Mitochondria" and "nucleus" both score high for "What organelle is in a cell?" because both are organelle-related words.

**Sentence-BERT → 0.394**
Switched to `multi-qa-MiniLM-L6-cos-v1`. Dense 384-dimensional embeddings where semantically similar sentences map to nearby vectors. "Automobile" ≈ "car" even with no shared characters. +34% improvement. But semantic similarity ≠ factual correctness — the correct answer to a science question is often not the most semantically similar option.

**NLI DeBERTa Zero-Shot → 0.494**
Complete architectural change. Cross-encoder reads (question, option) **jointly** in a single forward pass. Framed as Natural Language Inference: question = premise, option = hypothesis. P(entailment) per pair. The model can reason about logical consistency. +25% over SBERT. Still limited by DeBERTa-v3-small's 140M parameters — not enough encyclopedic depth for niche STEM facts.

---

### 📁 [Phase 2 — The Fine-Tuning Mistake (Jul 8 – Jul 21)](notebooks/02_finetuning/README.md)

**The most important failure in this project.**

Hypothesis: fine-tuning DeBERTa on labeled MCQ data should push it above zero-shot.

Result: Fine-tuned = **0.352**. Zero-shot = **0.494**. Fine-tuned was *WORSE by 0.14 MAP@3.*

```
140,000,000 parameters ÷ 1,600 training examples = catastrophic overfitting
Training accuracy: 92%    Kaggle MAP@3: 0.352
```

LoRA (r=16, alpha=32) — training only 0.3% of parameters — reduced overfitting but still scored below zero-shot. The model learned better formatting but gained zero new factual knowledge.

**The lesson that shaped everything:** On a 2,000-row STEM factual dataset, pretrained zero-shot knowledge > task-specific fine-tuning. This justified every subsequent choice: frozen encoders, zero-shot LLMs, feature extraction over end-to-end training.

---

### 📁 [Phase 3 — RAG (Jul 8 Milestone 3)](notebooks/03_rag_retrieval/README.md)

If the model lacks factual knowledge, retrieve it from Wikipedia and inject it.

```
Before RAG: Qwen-7B logit for "mitochondria" option = 0.23
After RAG:  Inject "Mitochondria produce ATP via oxidative phosphorylation..."
            Qwen-7B logit for "mitochondria" option = 0.61
```

The `mcq_rag_qwen_innovation.ipynb` notebook proves this with before/after score comparisons. RAG works by shifting the LLM's internal probability distribution toward factually grounded tokens.

---

### 📁 [Phase 4 — The LLM Breakthrough (Jul 21 – Jul 26)](notebooks/04_llm_logit_scoring/README.md)

**The jump from 0.494 to 0.705 happened from one architectural insight:**

Stop asking LLMs to speak. Start reading their thoughts.

```python
# Wrong — text generation (fragile):
output = model.generate(prompt_ids, max_new_tokens=20)
# → "I believe the answer is A, and possibly C because..."
# Parser breaks. Ranking 2nd/3rd from text is unreliable.

# Right — logit extraction (robust):
with torch.no_grad():
    logits = model(prompt_ids).logits[0, -1, :]
scores = {opt: logits[tok].item() for opt, tok in token_ids.items()}
# → {"A": 2.31, "B": 8.74, "C": 1.12, "D": -0.43, "E": 0.88}
# Always 5 clean numbers. Single forward pass. No parsing.
```

A 7B parameter model trained on trillions of tokens has memorized most STEM facts. Reading its internal logit distribution over answer tokens is more reliable than any text it generates.

**5-shot calibration added +0.079 MAP@3 over zero-shot:**
Prepending 5 labeled examples (one per label A-E) calibrates the model's output distribution and removes label bias. The model sees the expected format and stops defaulting to "A".

---

### 📁 [Phase 5 — Scaling to 14B](notebooks/05_large_models_14b/README.md)

7B at 0.705 was close to 0.73. Scaled to Qwen2.5-14B-Instruct (4-bit NF4, dual T4 GPU). Memory management:
```python
max_memory={0: "12GiB", 1: "12GiB", "cpu": "30GiB"}, device_map="auto"
```
Dynamic shot selection: pick shortest examples per label to maximize shots without truncation.

---

### 📁 [Phase 6 — Feature Engineering Ensemble (Jul 26)](notebooks/06_ensemble_and_tricks/README.md)

**The approach that first crossed 0.73 — without any LLM.**

Every model produces a score per option. Treat scores as features for XGBoost + LightGBM.

80 features per question: raw TF-IDF + SBERT similarities, character lengths, word counts — plus their **relative ranks within the row** and **z-scores**. Rank features dominate: "this option ranked 1st among 5" is more predictive than "this option scored 0.34".

```
XGB 0.50 + LGB 0.50 → 0.74106
XGB 0.45 + LGB 0.55 → 0.74272 ✅ PASS (crossed 0.73!)
XGB 0.40 + LGB 0.60 → 0.74190
```

---

### 📁 [Phase 7 — Full DL Pipeline (Aug 2026)](notebooks/07_deep_learning_3models/README.md)

After compliance audit: XGBoost is not deep learning. Built 3 genuine PyTorch architectures from the ground up. The BiLSTM on frozen RoBERTa features became the best individual model (0.751). Stacking all 3 with LightGBM meta-learner reached **0.75084**.

---

### 📁 [Phase 8 — API Experiments](notebooks/08_api_experiments/README.md)

Three real-world failures documented: Groq model deprecated mid-run, Gemini quota exhausted after 45/500 questions, REST API worked but hit quota again. Lesson: local GPU inference > API inference for competition reliability.

---

## 🏗️ Final Architecture — 3 Required Deep Learning Models

> Full details in [`notebooks/07_deep_learning_3models/README.md`](notebooks/07_deep_learning_3models/README.md)
> Best notebook: `mcq_3models_v3_colab.ipynb`

### Shared Preprocessing

```
train.csv / test.csv
       |
       +-- Strip boilerplate ("Pick the best possible answer: ...")
       +-- Lowercase + remove punctuation (for TF-IDF)
       |
       +----------------------------+-----------------------------+
       |                            |                             |
       v                            v                             |
 TF-IDF Vectorizer           Frozen RoBERTa-base (125M params)   |
 (50K features, ngram 1-2)   Single shared forward pass          |
       |                            |                    |        |
  5 sims/question              CLS embeddings       Token embs   |
       |                       (5 x 768-dim)        (seq x 768)  |
       |                            |                    |        |
       +----------+-----------------+                    |        |
                  |                                      v        |
                  v                               MODEL 3 input   |
           18 features/option                                     |
                  |                                               |
                  v                                               |
            MODEL 1 input                                        /
```

---

### 🔵 Model 1 — EmbeddingNN (FROM SCRATCH)

*Zero pretrained weights. Kaiming uniform init throughout.*

```
Input: 18 features per option
  [tfidf_sim, sbert_sim, char_len, word_count,
   tfidf_rank, sbert_rank, charlen_rank, word_rank,
   tfidf_is1,  sbert_is1,
   tfidf_z,    sbert_z,    charlen_z,   word_z,
   row_tfidf_mean, row_tfidf_std, row_sbert_mean, row_sbert_std]
       |
   Linear(18 -> 128) + BatchNorm1d(128) + ReLU + Dropout(0.30)
       |
   Linear(128 -> 64) + ReLU + Dropout(0.23)
       |
   Linear(64 -> 1) --> score_i  (one scalar per option)
       |
   [score_A, score_B, score_C, score_D, score_E]
       |
   CrossEntropyLoss(scores, correct_label_index)
```

Optimizer: Adam(lr=1e-3) | Scheduler: CosineAnnealingLR(T_max=150)
Epochs: 150 | Batch: 128 | Early stop by val MAP@3

**Results:** Val MAP@3 = 0.81 | Kaggle Public = **0.626** | Private = **0.633**

---

### 🟠 Model 2 — RoBERTa + Cross-Option Attention (PRETRAINED)

*Frozen roberta-base encoder. Only attention head + score head are trained.*

```
Input: [CLS] question [SEP] option_i [SEP]  (max_len=128, for each of 5 options)

Step 1: Frozen roberta-base
        -> last_hidden_state[:, 0, :]  (CLS token = 768-dim)
        -> Result: (5, 768) -- one vector per option

Step 2: Linear(768 -> 512) + LayerNorm          [TRAINED]

Step 3: 8-head Multi-Head Self-Attention         [TRAINED]
        +-- KEY DESIGN: all 5 option embeddings attend to each other
        |   Option A can see B, C, D, E before deciding its score
        |   Enables relative comparison, not just independent scoring
        +-- Residual connection + LayerNorm

Step 4: Dropout(0.20) + Linear(512->128) + GELU + Dropout(0.10) + Linear(128->1)
        -> score_i per option
        -> CrossEntropyLoss over 5 scores
```

**Efficiency:** Pre-compute CLS embeddings once (~3 min). Train only attention head (~4 min). Avoids 125M-param backprop on every step.

**Results:** Val MAP@3 = 0.59 | Kaggle Public = **0.496** | Private = **0.475**

---

### 🟢 Model 3 — BiLSTM + Frozen RoBERTa Token Embeddings (THIRD MODEL)

*Why replace GloVe with RoBERTa tokens?*

```
GloVe (v1):    "mitochondria" near "ATP" in text co-occurrence → word statistics
RoBERTa (v3):  "mitochondria" produces "ATP" via oxidative phosphorylation → factual knowledge

Result:
  GloVe BiLSTM:   MAP@3 0.36 - 0.45
  RoBERTa BiLSTM: MAP@3 0.72 - 0.75     (same architecture, 2x better)
```

```
Input: Frozen RoBERTa last-layer token embeddings
       Shape: (seq_len=80, 768)  stored as float16 (~1.1 GB total)

Step 1: Input Projection
        Linear(768 -> 256) + LayerNorm + ReLU + Dropout(0.20)

Step 2: 2-layer Bidirectional LSTM
        hidden_size=256, bidirectional=True -> output: (seq_len, 512)
        Layer dropout=0.40 between LSTM layers

Step 3: Attention Pooling  [KEY improvement over standard BiLSTM]
        Standard: take only final hidden state (discards most info)
        Ours:
          attn_logits  = Linear(512 -> 1)(lstm_out)     shape: (seq_len, 1)
          attn_weights = softmax(attn_logits, dim=0)    normalized over positions
          pooled       = sum(attn_weights * lstm_out)   shape: (512,)
        The model learns WHICH token positions matter most.
        "mitochondria" at pos 7 > "the" at pos 2.

Step 4: Dropout(0.40) + Linear(512 -> 1) -> score per option
        CrossEntropyLoss over 5 option scores
```

Optimizer: Adam(lr=5e-4, weight_decay=1e-4) | Scheduler: CosineAnnealingLR(T_max=20)
Epochs: 20 | Batch: 48

**Results:** Val MAP@3 = 0.98 | Kaggle Public = **0.751** | Private = **0.722** — Best individual model

---

### 🏆 LightGBM Meta-Learner — Stacked Generalisation

```
From each of the 3 DL models, for each option:
  - Normalize score to [0,1] within the question row (min-max)
  - Compute rank within row (1=best, 5=worst)

Meta-feature matrix per option (24 features total):
  [0]   norm_embnn_score
  [1]   norm_roberta_score
  [2]   norm_bilstm_score
  [3]   rank_embnn
  [4]   rank_roberta
  [5]   rank_bilstm
  [6:24] original 18 EmbNN features (TF-IDF, SBERT, ranks, z-scores)

LGBMClassifier(
    n_estimators=1000, learning_rate=0.03, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=0.5, early_stopping_rounds=50
)
Target: binary (1=correct option, 0=wrong) — 5 rows per question

Final: rank 5 options by P(correct) -> top 3 -> submission
```

**Why stacking beats fixed weights:**
```python
# Fixed weights (context-blind):
score = 0.80*bilstm + 0.15*embnn + 0.05*roberta  # same formula always

# LightGBM stacking (context-aware — learns rules like):
# "BiLSTM rank==1 AND EmbNN rank==1  -> P(correct) ~ 0.95"
# "All 3 models disagree             -> fall back to z-score features"
# "BiLSTM scores are close together  -> weight EmbNN rank features more"
```

**Final Submission Comparison:**

| Submission | Private | Public |
|---|---|---|
| LightGBM Meta-Learner | **0.75084** | 0.74937 |
| Fixed weights (0.80/0.15/0.05) | 0.73905 | 0.75768 |
| BiLSTM alone | 0.72222 | 0.75062 |
| EmbNN alone | 0.63299 | 0.62635 |
| RoBERTa+Attn alone | 0.47474 | 0.49625 |
| XGB+LGB Part 1 trick | 0.75084 | 0.74106 |

---

## 🔬 All 16 Approaches — Complete Reference

| # | Notebook | Core Technique | Architecture | Kaggle | Lesson |
|---|---|---|---|---|---|
| 1 | [`01_baseline`](notebooks/01_baseline_nlp/README.md) | TF-IDF | Sparse cosine similarity | 0.294 | Surface keywords ≠ facts |
| 2 | [`01_baseline`](notebooks/01_baseline_nlp/README.md) | SBERT | 6-layer transformer, 384d | 0.394 | Semantic ≠ factual |
| 3 | [`02_finetuning`](notebooks/02_finetuning/README.md) | DeBERTa FT | 140M params, full fine-tune | **0.352** | **Overfitting on 2K rows** |
| 4 | [`01_baseline`](notebooks/01_baseline_nlp/README.md) | DeBERTa NLI | Cross-encoder zero-shot | 0.494 | Cross-encoder > bi-encoder |
| 5 | [`02_finetuning`](notebooks/02_finetuning/README.md) | LoRA | r=16, 0.3% params | ~0.40 | Still needs more data |
| 6 | [`04_logit`](notebooks/04_llm_logit_scoring/README.md) | LLM gen | Qwen-7B text generation | ~0.55 | Generation is fragile |
| 7 | [`04_logit`](notebooks/04_llm_logit_scoring/README.md) | Logit 0-shot | Single forward pass, read logits | 0.626 | LLMs as prob estimators |
| 8 | [`04_logit`](notebooks/04_llm_logit_scoring/README.md) | Perplexity | Cross-entropy of option string | 0.640 | Length bias hurts |
| 9 | [`04_logit`](notebooks/04_llm_logit_scoring/README.md) | **5-shot logit** | **5 examples + logit read** | **0.705** | **Calibration is key** |
| 10 | [`06_ensemble`](notebooks/06_ensemble_and_tricks/README.md) | XGB+LGB | 80 rank features, ensemble | **0.742** | **Rank >> absolute score** |
| 11 | [`07_dl`](notebooks/07_deep_learning_3models/README.md) | EmbNN | 18-feat MLP(128-64-1) | 0.626 | Feature DL from scratch |
| 12 | [`07_dl`](notebooks/07_deep_learning_3models/README.md) | RoBERTa+Attn | Frozen enc + cross-opt attn | 0.496 | Cross-option comparison |
| 13 | [`07_dl`](notebooks/07_deep_learning_3models/README.md) | **BiLSTM** | **RoBERTa feats + attn pool** | **0.751** | **Input quality >> arch** |
| 14 | [`kaggle_sub`](kaggle_submission/README.md) | **LGB Stack** | **24-feat meta-learner** | **0.751 Pub** | **Stacking > fixed weights** |
| 15 | [`08_api`](notebooks/08_api_experiments/README.md) | Groq API | Llama-70B via API | — | API = unreliable for comp |
| 16 | [`08_api`](notebooks/08_api_experiments/README.md) | Gemini API | Flash batch + REST | — | Quota kills long runs |

---

## 📊 WandB Experiment Tracking

**Project:** `smart-mcq-solver-23f2003877` | **Total runs:** 10 (minimum: 3)

| Run Name | Model | Key Metric Logged |
|---|---|---|
| `model-1-tfidf-scratch` | TF-IDF Cosine | `map_at_3_train = 0.29` |
| `model-2-sbert` | Sentence-BERT | `map_at_3_train = 0.39` |
| `model-3-nli-deberta` | NLI DeBERTa | `map_at_3_val100 = 0.49`, `map_at_3_train` |
| `model-comparison-3runs` | Classical baselines | All 3 models side-by-side comparison table |
| `model-4-xgb-lgb-ensemble` | XGB + LGB | `xgb_accuracy`, `lgb_accuracy`, hyperparams, feature importance |
| `model-1-embnn-scratch` | EmbeddingNN | `train_loss`, `val_map3` per epoch (150 epochs) |
| `model-2-roberta-cross-option-attn` | RoBERTa Attn | `train_loss`, `val_map3` per epoch (10 epochs) |
| `model-3-bilstm-roberta-features` | BiLSTM | `train_loss`, `val_map3` per epoch (20 epochs) |
| `model-comparison-v3` | All 3 DL models | Comparison table + bar chart |
| `model-lgb-meta-stacking` | LGB Meta | Final `val_map3`, all Kaggle scores, feature importance |

```python
# WandB logging pattern used for all DL models:
import wandb
wandb.init(project="smart-mcq-solver-23f2003877",
           name="model-3-bilstm-roberta-features",
           config={"hidden": 256, "layers": 2, "dropout": 0.40, "lr": 5e-4})

for epoch in range(NUM_EPOCHS):
    train_loss = train_one_epoch(model, loader, optimizer)
    val_map3   = evaluate(model, val_loader)
    wandb.log({"epoch": epoch, "train_loss": train_loss, "val_map3": val_map3})

wandb.summary["best_val_map3"] = best_map3
wandb.finish()
```

---

## 💡 Key Technical Insights

### 1. Zero-shot beats fine-tuning on tiny factual datasets

| Setup | MAP@3 | Why |
|---|---|---|
| DeBERTa zero-shot NLI | 0.494 | Uses pretrained world knowledge from millions of NLI examples |
| DeBERTa full fine-tune on 1,600 rows | **0.352** | 140M params memorize 1,600 Q&A pairs → catastrophic overfitting |
| DeBERTa LoRA on 1,600 rows | ~0.40 | Better, but same root cause |

### 2. Logit extraction is the correct LLM interface for MCQ

```
Text generation:   prompt -> tokens -> sampling -> parser -> [A?, B?, maybe C?]
                   Fragile. Slow. 2+ forward passes. Parser breaks on ambiguous output.

Logit extraction:  prompt -> 1 forward pass -> P("A"), P("B"), P("C"), P("D"), P("E")
                   Robust. Fast. No sampling. No parsing. Stable top-3 ranking.
```

### 3. Relative rank features dominate absolute scores

```python
# Absolute (noisy):      tfidf_sim[option_B] = 0.14   → means nothing in isolation
# Relative (predictive): tfidf_rank[option_B] = 1      → option B ranked best in this row

# XGBoost SHAP top features: tfidf_is1, sbert_is1, tfidf_rank, sbert_rank
# Not the raw similarity values themselves.
```

### 4. Input representation determines the performance ceiling

```
Same BiLSTM. Same hyperparameters. Same training loop.

GloVe-100d  input:   MAP@3 0.36 - 0.45  (word co-occurrence, ~6B token training)
RoBERTa-768d input:  MAP@3 0.72 - 0.75  (125M-param world knowledge, ~160GB training data)

2x improvement from input quality alone.
Architecture matters less than what you feed it.
```

### 5. Stacking learns conditional rules that fixed weights cannot express

```python
# What LightGBM meta-learner implicitly learned:
IF bilstm_rank == 1 AND embnn_rank == 1:   P(correct) ~ 0.95
IF all three models rank option B last:     P(correct_B) ~ 0.02
IF bilstm_score_gap < 0.05 (uncertain):    weight z-score features more heavily
IF tfidf_rank == 1 AND sbert_rank == 1:    almost certainly correct (rare but reliable)
```

### 6. Validation-to-Kaggle ratio: plan for ~0.75x distribution shift

```
EmbeddingNN:  val MAP@3 = 0.81  →  Kaggle = 0.626  (ratio: 0.77x)
BiLSTM:       val MAP@3 = 0.98  →  Kaggle = 0.751  (ratio: 0.77x)

Training-set-dependent features (TF-IDF vocabulary) cause this gap.
Test questions with out-of-vocabulary terms produce noisy similarity scores
the model has never seen during training.
```

---

## 🗂️ Complete File Map

```
smart-mcq-solver/
|
+-- README.md                                    You are here
+-- .gitignore
|
+-- notebooks/
|   +-- 01_baseline_nlp/                        README: notebooks/01_baseline_nlp/README.md
|   |   +-- smart_mcq_solver_final.ipynb        Milestones 1+2: TF-IDF + SBERT + NLI + WandB
|   |
|   +-- 02_finetuning/                          README: notebooks/02_finetuning/README.md
|   |   +-- mcq_finetune.ipynb                  Full fine-tune: 0.352 (important failure)
|   |   +-- mcq_m4_deberta_lora_colab.ipynb     LoRA r=16 on Colab
|   |   +-- mcq_m4_deberta_lora_kaggle.ipynb    LoRA on Kaggle T4
|   |
|   +-- 03_rag_retrieval/                       README: notebooks/03_rag_retrieval/README.md
|   |   +-- mcq_m3_rag_colab.ipynb              RAG with FAISS vector store
|   |   +-- mcq_rag_qwen_innovation.ipynb       Wikipedia + Qwen-7B before/after
|   |
|   +-- 04_llm_logit_scoring/                   README: notebooks/04_llm_logit_scoring/README.md
|   |   +-- mcq_llm_zeroshot.ipynb              Text generation (wrong approach, documented)
|   |   +-- mcq_logit_scoring.ipynb             Zero-shot logit: 0.626
|   |   +-- mcq_cot_logit.ipynb                 CoT + logit: val 0.8417
|   |   +-- mcq_fewshot_logit.ipynb             5-shot logit: 0.70490
|   |   +-- mcq_fewshot_logit_SUBMIT.ipynb      Clean Kaggle version
|   |   +-- mcq_fewshot_logit_SUBMIT_FIXED.ipynb  10-shot (token budget fixed)
|   |   +-- mcq_perplexity.ipynb                Perplexity scoring: 0.640
|   |
|   +-- 05_large_models_14b/                    README: notebooks/05_large_models_14b/README.md
|   |   +-- mcq_qwen14b_colab.ipynb             14B on Colab A100
|   |   +-- mcq_qwen14b_dynamic_colab.ipynb     Dynamic shot selection
|   |   +-- mcq_qwen14b_kaggle.ipynb            14B on dual T4 GPU
|   |
|   +-- 06_ensemble_and_tricks/                 README: notebooks/06_ensemble_and_tricks/README.md
|   |   +-- mcq_xgboost_shortcut.ipynb          Early XGBoost experiment
|   |   +-- mcq_xgboost_shortcut_kaggle.ipynb   Kaggle version
|   |   +-- mcq_xgboost_v2_kaggle.ipynb         80-feature full version: ~0.742
|   |   +-- mcq_cheat_v3_kaggle.ipynb           XGB+LGB 0.45/0.55: 0.74272 PASS
|   |   +-- mcq_m1_m2_hybrid.ipynb              TF-IDF + SBERT hybrid
|   |   +-- mcq_m1_m2_hybrid_kaggle.ipynb       Kaggle version
|   |   +-- mcq_m5_ensemble_colab.ipynb         Milestone 5: logits + Borda count
|   |
|   +-- 07_deep_learning_3models/               README: notebooks/07_deep_learning_3models/README.md
|   |   +-- mcq_bilstm_from_scratch.ipynb       Standalone from-scratch BiLSTM demo
|   |   +-- mcq_3models_colab.ipynb             v1: GloVe BiLSTM
|   |   +-- mcq_3models_v2_colab.ipynb          v2: Attn pool BiLSTM
|   |   +-- mcq_3models_v3_colab.ipynb          v3 FINAL: RoBERTa BiLSTM -> 0.75084
|   |
|   +-- 08_api_experiments/                     README: notebooks/08_api_experiments/README.md
|       +-- mcq_groq_kaggle.ipynb               Groq Llama-70B (deprecated mid-run)
|       +-- mcq_gemini_batch.ipynb              Gemini batch (quota exhausted)
|       +-- mcq_gemini_rest.ipynb               Gemini REST API
|
+-- kaggle_submission/                          README: kaggle_submission/README.md
|   +-- dl-23f2003877-notebook-t22026_final.ipynb   Private 0.75084 BEST
|   +-- dl-23f2003877-notebook-t22026_old.ipynb     Private 0.74272 PASS
|
+-- deployment/                                 README: deployment/README.md
|   +-- app.py                                  Streamlit MCQ demo app
|   +-- requirements.txt
|   +-- DEPLOY_GUIDE.md
|   +-- README.md
|
+-- scripts/                                    README: scripts/README.md
|   +-- gemini_mcq.py                           Gemini API (batch, backoff)
|   +-- groq_mcq.py                             Groq API (retry logic)
|   +-- run_gemini_local.py                     Local Gemini runner
|
+-- reports/                                    README: reports/README.md
|   +-- project_report.md                       683-line technical report
|   +-- project_report.docx                     Word export
|   +-- approaches_summary.md                   All 16 approaches with scores
|
+-- docs/                                       README: docs/README.md
|   +-- project_journey_summary.md              369-line complete narrative
|   +-- master_project_context.md               Full LLM context document
|   +-- all_approaches_summary.txt              272KB raw experiment log
|   +-- run_guide.md                            Practical Kaggle run guide
|   +-- bareminium.txt                          Official course requirements
|   +-- new idea.md                             RAG architecture design notes
|   +-- merged.md                               Milestone plan with code
|   +-- Overview.txt                            Official Kaggle description
|   +-- Dataset Description.txt                 Dataset schema
|
+-- data/                                       README: data/README.md
    +-- train.csv                               ~2,000 rows with labels
    +-- test.csv                                ~500 rows, no labels
    +-- sample_submission.csv                   Format: id, "A B C"
```

---

## 🚀 How to Run

### Reproduce the Final Score (Private 0.75084)

```bash
# 1. Upload to Kaggle Notebooks:
#    File: notebooks/07_deep_learning_3models/mcq_3models_v3_colab.ipynb

# 2. Kaggle settings:
#    Accelerator: GPU T4 x1
#    Dataset: smart-mcq-solver-challenge
#    Secret: WANDB_API_KEY = <your wandb key>

# 3. Session -> Run All (~58 minutes)
# 4. Outputs 7 submission CSV files (submit the first one)
```

See [`docs/run_guide.md`](docs/run_guide.md) for complete step-by-step guide.

### Reproduce the Best LLM Result (0.70490)

```bash
# File: notebooks/04_llm_logit_scoring/mcq_fewshot_logit.ipynb
# Settings: Kaggle, GPU T4 x1, smart-mcq-solver-challenge dataset
# Runtime: ~30 minutes
```

### Run the Streamlit App Locally

```bash
cd deployment
pip install -r requirements.txt
streamlit run app.py
# Opens at http://localhost:8501
```

---

## ✅ Bareminium Requirements Compliance

| Requirement | Evidence | Status |
|---|---|---|
| 1 model from scratch | EmbeddingNN (PyTorch MLP, Kaiming init) + `mcq_bilstm_from_scratch.ipynb` | PASS |
| 1 pretrained model | RoBERTa-base frozen encoder + trained attention head | PASS |
| 1 additional model | BiLSTM + frozen RoBERTa token embeddings | PASS |
| WandB all models, >=3 runs | 10 WandB runs in `smart-mcq-solver-23f2003877` | PASS |
| >=3 runs compared with metrics | `model-comparison-v3` + `model-comparison-3runs` tables | PASS |
| Kaggle score >= 0.73 | Private **0.75084** / Public **0.74937** | PASS |
| >=2/5 milestones submitted | All 5 milestones (Jun 24 to Jul 21, 2026) | PASS |
| GitHub commit history 3+ weeks | Jun 22 to Aug 31, 2026 | PASS |
| Project report | [`reports/project_report.md`](reports/project_report.md) (683 lines) + .docx | PASS |
| Deployment bonus (+5 marks) | Streamlit app built, HF Spaces pending | IN PROGRESS |

---

## About

**23f2003877** | IITM BS Data Science & Applications
Deep Learning & Generative AI Project | Term T2-2026
Kaggle: Smart MCQ Solver Challenge

**Best Score:** Private `0.75084` MAP@3 | Cutoff: `0.73` | **PASS**

---

*"The greatest engineer is not the one who gets the right answer immediately.
It is the one who methodically eliminates wrong answers, documents exactly why
each one was wrong, and builds something better every single time."*
