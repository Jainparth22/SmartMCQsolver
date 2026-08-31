Here's your milestone plan with the concrete techniques, tools, and code patterns from our discussion mapped into each phase — using your actual train.csv/test.csv as the running example throughout.

Milestone 1: Orientation & Setup

Kaggle, GitHub, W&B accounts — standard.
Environment: set up a repo with requirements.txt covering scikit-learn, sentence-transformers, transformers, datasets, faiss-cpu/faiss-gpu, peft (for LoRA), wandb.
Pull the dataset, do the duplicate/leakage audit first — as we found, this test set collapses from 500→269 unique questions (option-set dedup). Catching this early changes your whole eval strategy (you don't want to double-count near-duplicate rows in CV folds).

pythonkey = df[['A','B','C','D','E']].astype(str).agg('|'.join, axis=1)
print(f"{df.shape[0]} rows, {key.nunique()} unique questions")

Milestone 2: NLP Foundation & Semantic Similarity
This is exactly the baseline I built earlier — use it as your Milestone 2 deliverable:

Cleaning/tokenization: lowercase, strip punctuation for TF-IDF; keep raw text for embedding models (Word2Vec/BERT tokenizers handle their own normalization).
TF-IDF embeddings: TfidfVectorizer(stop_words='english', ngram_range=(1,2)) fit over prompt + A..E combined corpus.
Word2Vec: train on your corpus or use pretrained word2vec-google-news-300 via gensim; average word vectors per option for a document embedding.
Cosine similarity: score each option against the prompt —

pythonsim = cosine_similarity(prompt_vec, option_vec)[0,0]
This is your first, weakest signal (we saw it only gets ~16% top-1 accuracy alone — barely above random). Important teaching point: pure lexical similarity between prompt and correct-sounding paraphrase distractors is a weak baseline, which motivates everything that follows.

mAP@3: implement it explicitly since the whole plan targets it —

pythondef apk(actual, predicted, k=3):
    if actual in predicted[:k]:
        return 1.0 / (predicted[:k].index(actual) + 1)
    return 0.0

def mapk(actuals, predicteds, k=3):
    return np.mean([apk(a, p, k) for a, p in zip(actuals, predicteds)])

Milestone 3: Enter the Transformers

HF transformers/datasets: load data via datasets.Dataset.from_pandas, tokenize with AutoTokenizer.
BERT/RoBERTa architecture + attention: cover self-attention, [CLS] pooling, why bidirectional context matters vs. Word2Vec's static embeddings (this directly explains why Milestone 2's cosine similarity underperforms — Word2Vec/TF-IDF can't disambiguate "Doppler redshift depends on X" vs. "depends on Y" when the words are nearly identical).
Context-aware embeddings: swap TF-IDF/Word2Vec for sentence-transformers (SBERT — all-mpnet-base-v2) to re-run the same cosine-similarity pipeline and compare accuracy lift. This is a clean before/after experiment for your report.
Zero-shot classification: try facebook/bart-large-mnli or a small instruct model (SLM) via pipeline("zero-shot-classification"), treating each option as a candidate label — cheap way to get an NLI-style signal before you build the full entailment pipeline in Milestone 4.


Milestone 4: Context Augmentation with RAG Pipelines
This is the full pipeline I laid out — implement it as:

Corpus: Wikipedia dump or pre-chunked passages (since this dataset is Wikipedia-paraphrased, this is the natural retrieval source).
Vector DB: FAISS (simplest) or Chroma/Weaviate if you want a "pre-built" managed option per the milestone wording.
Hybrid retrieval: BM25/TF-IDF (sparse) + SBERT (dense), union top-k candidates.
Rerank: cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) on the merged candidates.
Feed to model: construct [retrieved context] [SEP] [prompt] [SEP] [option] and score — either via NLI entailment or as input to the fine-tuned model in Milestone 5.
Limitations discussion (explicitly asked for in your plan): retrieval quality ceiling, stale/wrong Wikipedia snapshot vs. question era (e.g., our CEERS-93316 example — the "correct" answer per this dataset was the original 2022 estimate, which was later revised; RAG against current Wikipedia could retrieve the updated fact and give a "more correct but wrong-for-this-dataset" answer — a good real example of retrieval/ground-truth mismatch to discuss).


Milestone 5: Formulating MCQ Task & Fine-Tuning

Data formatting: AutoModelForMultipleChoice format — one example becomes 5 (context, option) pairs sharing a label index.

pythonfirst_sentences = [ [prompt + " " + retrieved_context] * 5 for prompt, retrieved_context in ... ]
second_sentences = [[row[opt] for opt in 'ABCDE']]

LoRA vs full fine-tuning: use peft.LoraConfig on deberta-v3-base/large — freeze base weights, train low-rank adapters on query/value projections. Cover the advantage explicitly: ~0.1-1% of parameters trained, fits on a single consumer GPU, minimal catastrophic forgetting, faster iteration.

pythonfrom peft import LoraConfig, get_peft_model
config = LoraConfig(r=8, lora_alpha=16, target_modules=["query_proj","value_proj"], lora_dropout=0.1, task_type="MULTIPLE_CHOICE" if supported else None)
model = get_peft_model(base_model, config)

Training loop: Trainer/TrainingArguments — fp16=True, gradient accumulation for small batch sizes, group_by_length for efficiency.
GPU memory management: gradient checkpointing, mixed precision, small per_device_train_batch_size (e.g., 2-4) with gradient_accumulation_steps to simulate larger effective batch.


Milestone 6: Ensembling

Top-3 extraction: softmax the 5 logits per question, argsort(-probs)[:3] → map indices back to letters.

pythonprobs = torch.softmax(logits, dim=-1)
top3_idx = probs.argsort(descending=True)[:3]
top3_letters = [options[i] for i in top3_idx]

Stacking predictions across models: the ensemble I described earlier — combine TF-IDF score, dense cosine sim, cross-encoder score, NLI entailment score, and fine-tuned model logit into a weighted sum, with weights tuned via GroupKFold CV on the train set (critical: group by the deduped question key, not raw row, or you'll leak near-duplicates between train/val folds).
Other strategies: multiple fine-tuning seeds averaged, different base models (DeBERTa vs RoBERTa vs BERT) majority-voted, test-time augmentation (paraphrase the prompt and average predictions).


Milestone 7: Final Submission & Presentation

Kaggle submission: format exactly like sample_submission.csv — ID,Prediction with three space-separated letters.
Report: Macro F1 (on top-1 pick), mAP@3 (matching competition metric), confusion analysis by question topic (physics vs. bio vs. astronomy — you'll likely see accuracy varies a lot by domain), and an explicit ablation table: TF-IDF-only → +SBERT → +RAG context → +fine-tuned MCQ head → +ensemble, showing the accuracy lift at each stage. This tells the "story" of the whole plan in one table.
Error analysis: pull the specific rows the ensemble got wrong and manually inspect — likely candidates are questions with subtle numeric/wording distractors (like the id75 "prevents grains too large → enhances vs. reduces" pattern we saw repeatedly in this dataset).
Optional Streamlit/Gradio: simple UI — paste a question + 5 options, show retrieved passages, per-model scores, and final ranked prediction.