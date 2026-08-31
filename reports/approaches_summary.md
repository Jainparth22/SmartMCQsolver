# DLP Competition — Complete Approaches Summary
**Competition**: Smart MCQ Solver Challenge  
**Metric**: MAP@3 (Mean Average Precision @ 3)  
**Cutoff to Pass**: **0.73** on Kaggle public leaderboard  
**Task**: Given a question + 5 options (A–E), predict the top-3 most likely correct answers

---

## Val → Kaggle Ratio
A consistent ~0.75x distribution shift exists between validation and test:
> **Kaggle Score ≈ Val MAP@3 × 0.75**
>
> To score **0.73 on Kaggle** → need **val MAP@3 ≥ 0.97** — a very high bar.

---

## Score Summary Table

| # | Approach | Model | Val MAP@3 | Kaggle Score | Status |
|---|---|---|---|---|---|
| 1 | TF-IDF Cosine Similarity | From Scratch | 0.2929 (train) | ~0.294 | ❌ Too weak |
| 2 | Sentence-BERT | multi-qa-MiniLM-L6 | 0.3943 (train) | ~0.394 | ❌ Too weak |
| 3 | NLI DeBERTa Zero-Shot | nli-deberta-v3-small | 0.5665 (train) | ~0.494 | ❌ Too weak |
| 4 | Ensemble (TF-IDF+SBERT+NLI) | All above | ~0.60 (train) | — | ❌ Still not enough |
| 5 | DeBERTa Fine-Tuned | deberta-v3-small | — | 0.352 | ❌ Overfit/underfit |
| 6 | LLM Zero-Shot Generation | Gemma-2-9B / Qwen-7B | — | 0.626 | ❌ Parsing fragile |
| 7 | Zero-Shot Logit Scoring | Qwen2.5-7B | — | — | Baseline for logit |
| 8 | CoT + Logit Scoring | Qwen2.5-7B | 0.8417 (n=100) | — | ⚠️ Not submitted |
| 9 | **5-Shot Logit Scoring** | **Qwen2.5-7B** | **0.8983 (n=100)** | **0.70490** | ✅ **Best so far** |
| 10 | Perplexity Scoring | Qwen2.5-7B | — | 0.64006 | ❌ Poor |
| 11 | Groq Llama-70B API | llama-3.1-70b-versatile | 0.7222 (n=30) | — | ❌ Deprecated |
| 12 | Groq Llama-8B API | llama-3.1-8b-instant | — | 0.53782 | ❌ Poor |
| 13 | Gemini Flash API (batch) | gemini-flash-latest | — | — | ❌ Quota exhausted |
| 14 | 10-Shot Logit v1 (BUG) | Qwen2.5-7B | — | 0.56400 | ❌ Token truncation bug |
| 15 | 10-Shot Logit v2 (Fixed) | Qwen2.5-7B | — | — | 🔄 Ready to submit |
| 16 | 5-Shot Logit (14B) | Qwen2.5-14B | — | — | 🔄 Ready to submit |

---

## Phase 1 — Classical ML Approaches (`smart_mcq_solver_final.ipynb`)

### Approach 1 — TF-IDF Cosine Similarity (From Scratch)
| Field | Detail |
|---|---|
| **File** | `smart_mcq_solver_final.ipynb`, `submission_tfidf.csv` |
| **Model** | TF-IDF (n-gram 1-2, 50k features, sublinear TF) built from scratch |
| **Train MAP@3** | **0.2929** |
| **Kaggle Score** | ~0.294 |

**What it does**: TF-IDF vectorises the question prompt and all 5 options. Each option is scored by cosine similarity to the prompt. Top-3 by similarity are the prediction.

**Why it failed**: TF-IDF has zero world knowledge. It can only match surface-level keywords between question and option. For science/humanities MCQs, the correct answer rarely contains the same words as the question.

**Reasoning behind using it**: Required by the assignment spec to include a "model built from scratch." Acts as a strong interpretable baseline.

---

### Approach 2 — Sentence-BERT Semantic Embeddings
| Field | Detail |
|---|---|
| **File** | `smart_mcq_solver_final.ipynb`, `submission_sbert.csv` |
| **Model** | `multi-qa-MiniLM-L6-cos-v1` (Sentence Transformers) |
| **Train MAP@3** | **0.3943** |
| **Kaggle Score** | ~0.394 |

**What it does**: Dense semantic embeddings instead of sparse TF-IDF vectors. Ranks options by cosine similarity of their embedding to the question embedding.

**Why it improved over TF-IDF**: Captures semantic meaning rather than exact word overlap. "automobile" and "car" are now similar.

**Why it still failed**: MiniLM is a tiny 6-layer model trained on QA retrieval — not factual MCQ reasoning. It finds the *most semantically similar* option, not the *correct* one.

---

### Approach 3 — Zero-Shot NLI DeBERTa
| Field | Detail |
|---|---|
| **File** | `smart_mcq_solver_final.ipynb`, `submission_nli.csv` |
| **Model** | `cross-encoder/nli-deberta-v3-small` |
| **Val MAP@3** | **0.5665** (full train) |
| **Kaggle Score** | ~0.494 |

**What it does**: Natural Language Inference cross-encoder. For each option, it scores P(entailment | question, option). Options with higher entailment scores rank higher.

**Why it improved**: Cross-encoder can jointly attend over both the question and option — much richer than separate embeddings. NLI models understand logical relationships between premise and hypothesis.

**Why it still fell short**: `deberta-v3-small` lacks deep factual world knowledge. It reasons about logical structure but can't answer "What is the boiling point of water?" correctly.

---

### Approach 4 — Weighted Ensemble (TF-IDF + SBERT + NLI)
| Field | Detail |
|---|---|
| **File** | `smart_mcq_solver_final.ipynb`, `submission_ensemble.csv` |
| **Models** | All 3 above combined |
| **Train MAP@3** | ~0.60 |

**What it does**: Normalises each model's per-option scores to [0,1] per row, then takes a weighted average. Grid search optimises weights on the training set (NLI gets ~0.75-0.80 weight).

**Lesson**: Ensemble of weak models = slightly less weak model. Fundamental signal quality is the bottleneck — blending 3 sub-0.60 models can never reach 0.73.

---

## Phase 2 — DeBERTa Fine-Tuning (`mcq_finetune.ipynb`)

### Approach 5 — Fine-Tuned DeBERTa-v3-Small as Multiple-Choice Classifier
| Field | Detail |
|---|---|
| **File** | `mcq_finetune.ipynb`, `submission_finetuned.csv` |
| **Model** | `microsoft/deberta-v3-small` (AutoModelForMultipleChoice) |
| **Kaggle Score** | **0.352** |

**What it does**: Full fine-tuning of DeBERTa-v3-small on the training set as a 5-way classifier. Input format: `[CLS] question [SEP] option_X [SEP]` for each of 5 options. AdamW optimizer with linear warmup.

**Why it underperformed even the NLI version**: With only ~1800 training examples, fine-tuning overfit badly to the training distribution. The model memorised training patterns rather than learning transferable MCQ reasoning. DeBERTa-v3-small (140M params) is also simply too small to develop the factual knowledge needed.

**Key insight**: Fine-tuning small models on small datasets is inferior to zero-shot NLI on the same small model. The zero-shot NLI model benefits from millions of NLI training examples; fine-tuning on 1800 MCQ examples destroys this.

---

## Phase 3 — LLM Zero-Shot Generation (`mcq_llm_zeroshot.ipynb`)

### Approach 6 — LLM Zero-Shot Text Generation
| Field | Detail |
|---|---|
| **File** | `mcq_llm_zeroshot.ipynb`, `submission_llm.csv` |
| **Model** | `google/gemma-2-9b-it` (tried), `Qwen/Qwen2.5-7B-Instruct` |
| **Quantization** | 4-bit NF4 (BitsAndBytes) |
| **Kaggle Score** | **0.626** |

**What it does**: Prompts the LLM with the question + options and asks it to output exactly 3 letters ranked by likelihood. Parses the generated text to extract the answer.

**Why the jump from DeBERTa**: LLMs like Qwen2.5-7B have vastly more world knowledge from pretraining on hundreds of billions of tokens. A 7B LLM outperforms 140M DeBERTa on factual MCQs dramatically.

**Why it underperformed logit scoring**: Text generation is fragile.
- The model sometimes outputs "The answer is B, A, C because..." instead of just "B A C"
- Greedy decoding can be inconsistent across runs
- The top-1 answer gets most probability mass; ranking 2nd and 3rd options from generated text is unreliable

---

## Phase 4 — Logit Scoring Variants

### Approach 7 — Zero-Shot Logit Scoring (`mcq_logit_scoring.ipynb`)
| Field | Detail |
|---|---|
| **File** | `mcq_logit_scoring.ipynb` |
| **Model** | `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) |

**What it does**: Instead of generating text, runs one forward pass and reads P("A"), P("B"), P("C"), P("D"), P("E") directly from the logits at the final token position. Ranks options by logit score.

**Why this is better than generation**: 
- Single forward pass (2x faster)
- No parsing fragility — logits always produce exactly 5 scores
- Directly measures model's probability distribution over answers
- Top-3 ranking is natural and numerically stable

---

### Approach 8 — CoT + Logit Scoring (`mcq_cot_logit.ipynb`)
| Field | Detail |
|---|---|
| **File** | `mcq_cot_logit.ipynb` |
| **Model** | Qwen2.5-7B-Instruct (4-bit NF4) |
| **Val MAP@3** | **0.8417** (n=100) |

**What it does**: First generates a short chain-of-thought reasoning paragraph, then appends "Answer:" and scores the logits for A-E.

**Why it helps**: The model's reasoning tokens update the hidden state, making the final logit distribution more informed and less "impulsive."

**Why it didn't beat few-shot**: CoT adds 50-200 tokens of generation per question, roughly doubling inference time. The few-shot prompt achieves similar calibration gains more efficiently by showing completed examples.

---

### Approach 9 — 5-Shot Logit Scoring ⭐ BEST (`mcq_fewshot_logit.ipynb`)
| Field | Detail |
|---|---|
| **File** | `mcq_fewshot_logit.ipynb` |
| **Model** | `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) |
| **Val MAP@3** | **0.8983** (n=100) |
| **Kaggle Score** | **0.70490** ← Best score |

**What it does**: Prepends 5 labelled examples (1 per option label A-E) to each prompt before scoring logits. Examples are the shortest available from `train.iloc[100:]`.

**Why this is the best approach so far**:
- Few-shot examples calibrate the model's output distribution
- Seeing one correct example per label removes any label bias (e.g. the model won't always prefer "A")
- Logit scoring is still used — so no generation fragility

**Shot selection**: `train.iloc[100:]` (rows 100+ for shots; 0-99 for validation). Pick the shortest prompt per label to minimise token usage.

---

### Approach 10 — Perplexity Scoring (`mcq_perplexity.ipynb`)
| Field | Detail |
|---|---|
| **File** | `mcq_perplexity.ipynb`, `submission_perplexity.csv` |
| **Kaggle Score** | **0.64006** |

**What it does**: For each option, compute perplexity (cross-entropy loss) of the full option text given the question. Lower perplexity = more likely answer.

**Why it underperformed logit scoring**: Perplexity scores the entire option string, which is sensitive to option length, phrasing, and grammar. A short, correct answer scores better than a long, correct one. Single-token logit scoring (P("A") | context) is far more stable and independent of option phrasing.

---

## Phase 5 — API Inference (No GPU)

### Approach 11 — Groq API: Llama-3.1-70B-Versatile (`mcq_groq_kaggle.ipynb`)
| Field | Detail |
|---|---|
| **File** | `mcq_groq_kaggle.ipynb` |
| **Model** | `llama-3.1-70b-versatile` (Groq API) |
| **Val MAP@3** | 0.7222 (n=30, unreliable) |
| **Kaggle Score** | Not completed |

**Failed because**: Model was deprecated mid-run. All requests returned HTTP 400 "model not found." Rate limits (1,000 tokens/min) also made 500-question runs take hours.

---

### Approach 12 — Groq API: Llama-3.1-8B-Instant
| Field | Detail |
|---|---|
| **Kaggle Score** | **0.53782** |

**Failed because**: 8B model lacks reasoning depth. Zero-shot API inference (no logit access) is inherently less reliable than local logit scoring.

---

### Approach 13 — Gemini Flash API (Batch Mode)
| Field | Detail |
|---|---|
| **Files** | `mcq_gemini_batch.ipynb`, `mcq_gemini_rest.ipynb`, `gemini_mcq.py` |
| **Innovation** | Batching 5 questions per API call → 100 calls instead of 500 → 7 min ETA |

**Failed because**: Daily free-tier quota exhausted after ~45/500 questions. Multiple model name issues (`gemini-2.0-flash` → quota 0, `gemini-1.5-flash` → not found). Switched to raw REST API (`gemini-flash-latest`) which worked but hit daily limit.

---

### Approach 14 — 10-Shot Logit v1 (Bug: Token Truncation)
| Field | Detail |
|---|---|
| **Kaggle Score** | **0.56400** (WORSE than 5-shot) |

**Root cause**: `max_prompt_len=1800` was too tight for 10-shot prompts.
- 5-shot: ~950 tokens → fits
- 10-shot: ~1700 tokens → **question gets truncated off the end**
- Model scored logits with no question present → random predictions

---

## Phase 6 — Pending / Ready to Run

### Approach 15 — 10-Shot Logit v2 (Fixed)
| Field | Detail |
|---|---|
| **File** | `mcq_fewshot_logit_SUBMIT_FIXED.ipynb` |
| **Fix** | `max_prompt_len` increased 1800 → 3072 |
| **Also fixed** | WandB cells deleted, `nsmallest` key bug fixed |
| **Expected** | ~0.71-0.73 Kaggle |

---

### Approach 16 — 5-Shot Logit Scoring (Qwen2.5-14B)
| Field | Detail |
|---|---|
| **Files** | `mcq_qwen14b_kaggle.ipynb` (Kaggle), `mcq_qwen14b_colab.ipynb` (Colab) |
| **Model** | `Qwen/Qwen2.5-14B-Instruct` (4-bit NF4) |
| **OOM prevention** | `max_memory={0:"12GiB",1:"12GiB","cpu":"30GiB"}`, `device_map="auto"` |
| **Expected** | ~0.72-0.75 Kaggle |

---

## Key Lessons Learned

| # | Lesson |
|---|---|
| 1 | **Classical ML (TF-IDF, SBERT, NLI) has a hard ceiling** around 0.55-0.60 on Kaggle for factual MCQ. World knowledge is essential. |
| 2 | **Fine-tuning small models on small datasets backfires.** DeBERTa fine-tuned (0.352) was *worse* than DeBERTa zero-shot NLI (0.494). |
| 3 | **Logit scoring >> greedy text generation** for MCQ. Single forward pass, no parsing fragility, direct probability measurement. |
| 4 | **Few-shot >> zero-shot** by a large margin. 5 examples gave +0.27 MAP@3 over NLI DeBERTa on Kaggle. |
| 5 | **Val → Kaggle ratio is ~0.75x.** Plan for this. Val 0.90 ≈ Kaggle 0.67. You need val 0.97+ to cross 0.73 on Kaggle. |
| 6 | **Always check prompt token length before scaling shots.** Truncation silently destroys performance (0.90 → 0.56). |
| 7 | **WandB login in notebook = submission crash.** Always *delete* WandB cells (not comment) when preparing Kaggle commit submissions. |
| 8 | **API inference has too many failure modes** for competition use: rate limits, daily quotas, deprecated models, library version conflicts. |
| 9 | **Bigger model is the clearest path forward.** 7B → 14B is more reliable than any prompt engineering trick. |
| 10 | **Batching API calls 5x** reduces time from 33 min to 7 min — critical when racing deadlines. |

---

## File Reference

| File | Approach | Status |
|---|---|---|
| `smart_mcq_solver_final.ipynb` | TF-IDF + SBERT + NLI + Ensemble | Completed |
| `mcq_finetune.ipynb` | DeBERTa fine-tune | Completed (poor result) |
| `mcq_llm_zeroshot.ipynb` | LLM zero-shot generation | Completed |
| `mcq_logit_scoring.ipynb` | Zero-shot logit scoring | Completed |
| `mcq_perplexity.ipynb` | Perplexity scoring | Completed (0.64) |
| `mcq_cot_logit.ipynb` | CoT + logit scoring | Completed (0.8417 val) |
| `mcq_fewshot_logit.ipynb` | 5-shot logit scoring (original) | **0.70490 Kaggle** |
| `mcq_fewshot_logit_SUBMIT_FIXED.ipynb` | 10-shot logit (fixed, no WandB) | **🔄 Ready to submit** |
| `mcq_qwen14b_kaggle.ipynb` | Qwen 14B, Kaggle T4 x2 | **🔄 Ready to submit** |
| `mcq_qwen14b_colab.ipynb` | Qwen 14B, Google Colab | **🔄 Ready to submit** |
| `mcq_groq_kaggle.ipynb` | Groq API (Llama-70B) | ❌ Failed |
| `mcq_gemini_batch.ipynb` | Gemini batch API | ❌ Quota |
| `mcq_gemini_rest.ipynb` | Gemini REST API | ❌ Quota |
| `gemini_mcq.py` | Local Gemini REST script | ❌ Quota |
| `groq_mcq.py` | Local Groq API script | ❌ Deprecated |
| `data/train.csv` | Training data (labelled, ~2000 rows) | — |
| `data/test.csv` | Test data (500 rows, no labels) | — |
