# Master Project Context: Smart MCQ Solver Challenge

This document contains the complete context of the Deep Learning Project (DLP), including strict requirements, official milestone timelines, dataset details, and a highly detailed chronological journey of every technical approach attempted so far. **This file is designed to be fed into an LLM to give it 100% context on the project.**

---

## 1. Project Goal & Evaluation Metric
- **Goal:** Build an AI system to solve complex science-based multiple-choice questions (MCQs).
- **Metric:** Mean Average Precision at 3 (MAP@3). The model must predict the top 3 most likely answers in ranked order.
- **Kaggle Cutoff:** 0.73 MAP@3 required to qualify for the viva.

---

## 2. The Dataset Details
- **Structure:** Tabular data (`train.csv` and `test.csv`).
- **Columns:** 
  - `prompt`: The question text (often prepended with boilerplate like "Pick the best answer:").
  - `A`, `B`, `C`, `D`, `E`: The five possible option strings.
  - `answer`: The correct label (A, B, C, D, or E) — only present in `train.csv`.
- **Domain:** Mostly STEM / Science factual questions.
- **Challenge:** The dataset is relatively small (around 2,000 train rows). Models that try to learn factual knowledge from scratch on this dataset will severely overfit. Success requires pretrained knowledge or heavy feature engineering.

---

## 3. Bare Minimum Requirements (Pass/Fail Criteria)
To pass the course and qualify for the viva, the project MUST meet these rules:
1. **Model Requirements (Must present at least 3 unique models):**
   - One model built from scratch.
   - One pretrained model.
   - One additional model of choice.
2. **Experiment Tracking:**
   - All models must have valid Weights & Biases (WandB) runs.
   - At least 3 runs must be compared using common metrics (accuracy, F1, MAP@3).
3. **Milestone Requirement:**
   - Submission of at least 2 out of 5 milestones is mandatory.

---

## 4. Official Milestones & Timeline

**Milestone 1 (Jul 1, 2026 - Wednesday) — NLP Foundation & Semantic Similarity**
- Perform Text cleaning, tokenization, and handling missing data.
- Generate embeddings using baseline models like TF-IDF and Word2Vec.
- Compute cosine similarity between a 'prompt' and 'options' and understand its concepts.
- Calculate mAP@3 and understand the concept of mAP.

**Milestone 2 (Jul 8, 2026 - Wednesday) — Enter the Transformers**
- Introduction to the Hugging Face transformers and datasets libraries.
- Learn architecture of BERT/RoBERTa and the concept of attention mechanisms.
- Use pre-trained embedding models to generate context-aware embeddings.
- Zero-shot classification concepts with transformers and SLMs.

**Milestone 3 (Jul 15, 2026 - Wednesday) — Context Augmentation with RAG Pipelines**
- The limitations of General LLMs. Learn the RAG pipeline in brief.
- Loading a simple pre-built vector database.
- Retrieving external context based on the question prompt.
- Feeding the retrieved context + prompt + choices into the model to improve reasoning.

**Milestone 4 (Jul 21, 2026 - Wednesday) — Formulating MCQ Task & Fine-Tuning**
- Data formatting for MCQ: Concatenating the question with options.
- Introduction to LoRA-finetuning, and its advantages over Full-finetuning.
- Setting up a training loop to fine-tune the model weights on the dataset.
- Managing GPU memory and batch sizes.
- Training efficiency strategies with Training arguments.

**Milestone 5 (Jul 26, 2026 - Sunday) — Ensembling**
- Extracting and sorting logits to get the top 3 predictions (e.g., A C B).
- Ensemble techniques to stack predictions from multiple models.
- Other strategies to improve predictions.

**Last Submission (Post Jul 26) — Final Submission & Presentation**
- Make final Kaggle submission.
- Create report & Present results and analysis (Macro F1, Error Analysis, Insights).
- Optional: Deploy model using Streamlit/Gradio.

---

## 5. The Complete Chronological Journey & Model Evolution

This section details exactly what we tried, why it failed, and why we jumped to the next approach.

### Step 1: TF-IDF Cosine Similarity (Milestone 1)
- **Approach:** Stripped boilerplate text, converted prompts and options to TF-IDF sparse vectors, ranked options by cosine similarity.
- **Result:** ~0.29 MAP@3.
- **Why we moved on:** TF-IDF only measures exact keyword overlap. It has zero semantic understanding and zero factual knowledge.

### Step 2: Sentence-BERT (Milestone 2)
- **Approach:** Used `multi-qa-MiniLM-L6-cos-v1` to extract 384-dimensional dense embeddings for the prompt and options, ranking by cosine similarity.
- **Result:** ~0.39 MAP@3.
- **Why we moved on:** SBERT understands semantic meaning (e.g., "car" is similar to "automobile"), but it does not do factual reasoning. The scientifically correct answer is often not the most semantically similar text to the question.

### Step 3: Zero-Shot NLI DeBERTa (Milestone 2 Extension)
- **Approach:** Shifted from independent embeddings to a Cross-Encoder (`cross-encoder/nli-deberta-v3-small`). Framed the prompt as the "Premise" and each option as a "Hypothesis". Ranked options by entailment probability.
- **Result:** ~0.49 MAP@3.
- **Why we moved on:** Massive improvement in logical reasoning, but the model (140M parameters) simply didn't have enough encyclopedic knowledge memorized to answer niche science questions.

### Step 4: Full Fine-Tuning & LoRA (Milestone 4)
- **Approach:** Formatted data using `AutoModelForMultipleChoice` and attempted both Full Fine-Tuning and LoRA on DeBERTa using the 2,000-row training set.
- **Result:** ~0.35 MAP@3.
- **Why we moved on:** Total failure due to catastrophic overfitting. The model memorized the small training set but failed to generalize to the Kaggle test set. Zero-shot NLI was actually better than our fine-tuned models.

### Step 5: Groq API & Llama 3 Prompting (Experiment)
- **Approach:** Prompted open-weights LLMs via API to "generate the top 3 letters". 
- **Result:** Highly inconsistent.
- **Why we moved on:** Text generation is fragile for MCQs. The model would often output "I think the answer is A, and maybe C" which broke the parsers. We realized generation was the wrong way to use LLMs for this task.

### Step 6: The LLM Logit Breakthrough (Milestone 5)
- **Approach:** Loaded `Qwen2.5-7B-Instruct`. Instead of asking it to generate text, we passed a 5-shot prompt ending with the question, ran a **single forward pass**, and extracted the raw logit scores for the specific tokens "A", "B", "C", "D", and "E". 
- **Result:** ~0.7049 MAP@3.
- **Why we moved on:** This was a massive breakthrough. It bypassed parsing errors entirely and leveraged the massive factual knowledge of a 7B parameter model. However, it was still just below the 0.73 cutoff.

### Step 7: XGBoost + LightGBM Supervised Ensemble (Final Submission)
- **Approach:** We abandoned using similarity scores as direct predictions. Instead, we extracted ~80 features per question (TF-IDF similarity per option, SBERT similarity, character counts, and most importantly, the **relative rank** and **Z-score** of each option within the row). We trained XGBoost and LightGBM to predict the correct label based on these features, then ensembled their probabilities.
- **Result:** **0.74272 MAP@3 (Passed Cutoff)**.
- **Current Status:** This is the current Kaggle submission.

---

## 6. Where We Are Now (Pending Innovations)

We have secured the Kaggle score requirement using the XGBoost/LGBM ensemble. We now need to execute the final steps to secure top marks in the viva:

1. **Rigorous "From Scratch" DL Model:** We need a separate Colab notebook demonstrating a PyTorch RNN/BiLSTM built entirely from scratch (custom vocabulary, embeddings, training loop) to flawlessly answer the "deep learning from scratch" requirement.
2. **RAG Innovation (Reviving Milestone 3):** We want to retrieve Wikipedia context using FAISS/BM25 and inject it into our Qwen-7B Logit Scorer to see if external context pushes the LLM score past the XGBoost ensemble.
