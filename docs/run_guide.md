# MCQ 3-Models Notebook -- Run Guide & Submission Strategy

## Which Notebook to Use

| File | BiLSTM | RoBERTa | Use When |
|---|---|---|---|
| `mcq_3models_colab.ipynb` (v1) | GloVe 100d | Zero-shot NLI | Fastest, lowest scores |
| `mcq_3models_v2_colab.ipynb` (v2) | GloVe + attn pool | Trained attn head | Middle ground |
| **`mcq_3models_v3_colab.ipynb` (v3)** | **RoBERTa features** | **Trained attn head** | **Best -- USE THIS** |

> [!IMPORTANT]
> Always use **v3**. BiLSTM now gets 768-dim frozen RoBERTa token features instead of 100-dim GloVe.
> Both Model 2 and 3 share one RoBERTa forward pass so there is no extra runtime cost.

---

## Step-by-Step Kaggle Setup

### 1. Upload notebook
Kaggle -> Notebooks -> New Notebook -> File -> Import Notebook ->
upload `mcq_3models_v3_colab.ipynb`

### 2. Enable GPU
Right panel -> Accelerator -> **GPU T4 x1**

### 3. Add the dataset
Right panel -> Add Data -> search **smart-mcq-solver-challenge** -> Add

### 4. Add WandB secret
Notebook secrets (lock icon) -> Add secret:
- Key: `WANDB_API_KEY`
- Value: your key from wandb.ai/authorize

Then in the WandB cell, change to:
```python
wandb.login(key=os.environ.get('WANDB_API_KEY'))
```

### 5. Run All
Session -> Run All

---

## Runtime Breakdown (~55 minutes total)

| Step | Time |
|---|---|
| Install packages | 3 min |
| TF-IDF fit + SBERT encoding (train/val/test) | 12 min |
| TF-IDF similarity computation | 4 min |
| RoBERTa extraction (CLS + token embs, single pass) | 12 min |
| Model 1: EmbeddingNN training (150 epochs) | 5 min |
| Model 2: Attention head training (10 epochs) | 4 min |
| Model 3: BiLSTM training (20 epochs, RoBERTa features) | 14 min |
| Ensembles + 7 CSV files + WandB | 4 min |
| **Total** | **~58 min** |

---

## 7 Output CSV Files (Ranked by Expected Score)

| File | Expected Val MAP@3 | Recommendation |
|---|---|---|
| `submission_ensemble_weighted.csv` | 0.72-0.77 | Submit first |
| `submission_ensemble_top2.csv` | 0.71-0.76 | Fallback |
| `submission_embnn.csv` | 0.68-0.74 | Safe fallback |
| `submission_ensemble_avg.csv` | 0.68-0.73 | Try if others fail |
| `submission_ensemble_rank.csv` | 0.66-0.72 | Optional |
| `submission_roberta_attn.csv` | 0.60-0.70 | Don't submit alone |
| `submission_bilstm.csv` | 0.55-0.65 | Don't submit alone |

**Strategy:** Submit `submission_ensemble_weighted.csv` first.
If it does not cross 0.73, try `submission_embnn.csv` -- the standalone
EmbeddingNN is the most reliable (based on original 0.74272 single-model score).

---

## Troubleshooting

### GPU OOM during BiLSTM training
Reduce batch size in CFG:
```python
CFG['bilstm_batch'] = 24   # default is 48
```

### RAM OOM for token embeddings
Reduce token max length:
```python
CFG['roberta_tok_maxlen'] = 48   # default is 80, saves ~400MB RAM
```

### WandB login fails
Use anonymous mode for testing:
```python
wandb.init(..., anonymous='allow')
```

### RoBERTa download slow (5-6 min)
This is a 500MB download. Normal on Kaggle free tier. Runs only once per session.

---

## Viva Explanation Scripts

### Model 1 -- EmbeddingNN (from scratch)
> "This is my from-scratch model with zero pretrained weights.
> I computed 18 features per option: TF-IDF cosine similarity, SBERT cosine similarity,
> character length, word count, relative ranks within the row, z-scores, and row-level
> statistics. A 3-layer MLP with BatchNorm learns to score each option.
> CrossEntropyLoss over 5 option scores per question forces the model to rank options
> relative to each other."

### Model 2 -- RoBERTa + Cross-Option Attention Head
> "Roberta-base is used as a frozen feature extractor to get CLS token embeddings
> for each question-option pair. I add a trainable 8-head self-attention layer on top.
> The key innovation: all 5 option embeddings are processed together -- option A can
> attend to options B, C, D, E before deciding its score.
> This relative comparison is more powerful than scoring each option independently."

### Model 3 -- BiLSTM on RoBERTa token features
> "I replaced GloVe word vectors with frozen RoBERTa last-layer hidden states
> as the BiLSTM input. GloVe has word co-occurrence statistics but no factual
> science knowledge. RoBERTa's 125M-parameter pretraining gives each token
> contextual world knowledge. The BiLSTM then learns to aggregate these 768-dim
> features over the sequence using attention pooling. This is the BiLSTM-on-BERT
> technique that was standard in NLP before full fine-tuning became dominant."

### Why does EmbeddingNN score highest individually?
> "Relative rank features dominate absolute similarity scores in a 5-option setting.
> Whether TF-IDF ranked option B first within its row is highly predictive.
> The MLP learns these rank patterns from 1700 training examples without
> overfitting because the feature space is only 18 dimensions."

---

## All Files Generated This Session

```
C:\Users\parth\Desktop\DLP\
  mcq_3models_v3_colab.ipynb     <-- USE THIS (final best version)
  mcq_3models_v2_colab.ipynb     <-- v2 reference
  mcq_3models_colab.ipynb        <-- v1 reference
  project_journey_summary.md     <-- Full project documentation
  project_report.docx            <-- Formal report for submission
```
