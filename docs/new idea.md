Good instinct — this dataset is actually a great case study for RAG + classical + transformer hybrid approaches, because the questions are literally paraphrased Wikipedia content. Here's how I'd architect it:
The core insight
RAG only works if you have an external knowledge corpus to retrieve from. Since these questions are Wikipedia paraphrases, the retrieval corpus should be Wikipedia itself (or a relevant subset) — not the train/test CSVs. The CSVs alone don't contain "ground truth" passages; you need to go get them.
High-level pipeline
Question + 5 options
        │
        ▼
┌───────────────────┐
│ 1. Query formation │  → combine question + each option into 5 mini-queries
└───────────────────┘
        │
        ▼
┌───────────────────────────────┐
│ 2. Retrieval (hybrid)         │  → TF-IDF/BM25 (sparse) + SBERT (dense) over Wikipedia corpus
└───────────────────────────────┘
        │
        ▼
┌───────────────────────────────┐
│ 3. Rerank retrieved passages   │  → cross-encoder (BERT/DeBERTa) scores relevance
└───────────────────────────────┘
        │
        ▼
┌───────────────────────────────┐
│ 4. Option scoring              │  → does retrieved context entail/support each option?
└───────────────────────────────┘
        │
        ▼
      Pick best option (+ top-3 for MAP@3)
Step-by-step
1. Build the retrieval corpus
This is the part most people skip and then wonder why RAG "doesn't help." You need:

A Wikipedia dump (or wikipedia / datasets library's wikipedia config, or a pre-chunked corpus like the one the actual Kaggle competition winners used — ~6M paragraphs)
Chunk into passages (~100-200 tokens each), not whole articles — dense retrieval degrades on long documents

python# Chunking example
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

def chunk_article(text, max_tokens=150, stride=50):
    tokens = tokenizer.tokenize(text)
    chunks = []
    for i in range(0, len(tokens), max_tokens - stride):
        chunk = tokenizer.convert_tokens_to_string(tokens[i:i+max_tokens])
        chunks.append(chunk)
    return chunks
2. Dual indexing — TF-IDF + dense embeddings
Sparse (TF-IDF/BM25) — great for exact terminology matches ("Evans balance", "Ramsauer-Townsend effect"):
pythonfrom sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features=100_000, ngram_range=(1,2))
tfidf_matrix = tfidf.fit_transform(corpus_chunks)
Dense (SBERT) — better for paraphrase/semantic matches:
pythonfrom sentence_transformers import SentenceTransformer
import faiss

model = SentenceTransformer('all-mpnet-base-v2')  # or multi-qa-mpnet-base-dot-v1
embeddings = model.encode(corpus_chunks, normalize_embeddings=True, batch_size=256)

index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine sim via inner product on normalized vecs
index.add(embeddings)
Retrieve top-k from both, union/dedupe the candidate passages (this hybrid approach reliably beats either alone).
3. Rerank with a cross-encoder
Bi-encoders (SBERT) are fast but coarse. A cross-encoder jointly attends over (query, passage) and is much more precise — use it to rerank your top ~50 candidates down to top ~5:
pythonfrom sentence_transformers import CrossEncoder
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
scores = reranker.predict([(question, passage) for passage in candidates])
4. Score each option against retrieved context
Two ways to do this, and I'd ensemble both:
(a) Cosine similarity approach (what I did earlier, but now grounded in real retrieved text instead of just the option text vs. prompt):
pythoncontext = " ".join(top_passages)
context_emb = model.encode(context, normalize_embeddings=True)
option_embs = model.encode(options, normalize_embeddings=True)
sims = option_embs @ context_emb  # cosine similarity
(b) NLI/entailment approach — treat each option as a hypothesis, retrieved context as premise, and use a BERT-based NLI model to score "entailment" probability. This is more principled than raw similarity because it captures contradiction, not just topical overlap:
pythonfrom transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

nli_tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-large-mnli")
nli_model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-large-mnli")

def entailment_score(premise, hypothesis):
    inputs = nli_tokenizer(premise, hypothesis, return_tensors="pt", truncation=True)
    logits = nli_model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)
    return probs[0][2].item()  # entailment class index (model-specific)
5. Alternative: fine-tune end-to-end (skip retrieval scoring, learn it)
If you have labeled train data (which you do — 2000 rows), you can frame this as a proper multiple-choice classification task and fine-tune directly:
pythonfrom transformers import AutoTokenizer, AutoModelForMultipleChoice, TrainingArguments, Trainer

model_name = "microsoft/deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForMultipleChoice.from_pretrained(model_name)

def preprocess(example):
    # Optionally prepend retrieved context here for RAG-augmented fine-tuning
    first = [example['prompt']] * 5
    second = [example[opt] for opt in ['A','B','C','D','E']]
    return tokenizer(first, second, truncation=True, padding='max_length', max_length=256)
This is actually how the top Kaggle solutions for this exact dataset worked: retrieve Wikipedia context → concatenate [context] [SEP] [question] [SEP] [option] → fine-tune a deberta-v3-large multiple-choice head → ensemble several models/seeds.
6. Ensembling signals
Final score per option = weighted combination of:

TF-IDF/BM25 relevance of (question+option) to retrieved corpus
Dense cosine similarity
Cross-encoder rerank score
NLI entailment probability
Fine-tuned multiple-choice model logit (if you train one)

pythonfinal_score = (0.15 * tfidf_score + 0.15 * dense_sim 
               + 0.25 * cross_encoder_score + 0.20 * nli_score 
               + 0.25 * finetuned_logit)
Weights tuned via the train set (you have labels — do a GroupKFold CV like I did earlier, but optimize this ensemble instead of the length heuristic).
Practical note on this specific dataset
Since I already showed the length-heuristic + LightGBM approach got 91-99% CV accuracy on surface features alone (no real knowledge, just length/tf-idf shape), a genuine RAG pipeline is more honest and more generalizable, but for this specific dataset it may not beat the "cheat" heuristics on held-out score — the real value of doing it properly is that it'd work on a fresh, non-leaky version of the same task.