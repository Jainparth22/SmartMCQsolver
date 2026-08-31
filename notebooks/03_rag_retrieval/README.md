# Milestone 3 — RAG (Retrieval-Augmented Generation)

## The Insight

RAG works not by generating better text, but by shifting the LLM's internal probability distribution toward the factually correct answer token. The `mcq_rag_qwen_innovation.ipynb` notebook **visualizes this directly.**

## Notebooks

### `mcq_m3_rag_colab.ipynb`
Classic RAG pipeline:
1. Load a pre-built FAISS vector store of science passages
2. For each question, retrieve the top-3 most relevant passages using cosine similarity
3. Prepend retrieved context to the NLI model prompt
4. Score each option with context-augmented input

### `mcq_rag_qwen_innovation.ipynb`
The innovation notebook combining Wikipedia retrieval with Qwen-7B logit scoring.

**Experiment design:**
- Run Qwen-7B logit scorer WITHOUT Wikipedia context → record P("A"), P("B"), ..., P("E")
- Retrieve top Wikipedia sentences for the question using the `wikipedia` Python package
- Run Qwen-7B logit scorer WITH Wikipedia context prepended → record scores again
- Compare: does the correct answer token score increase?

**Result:** Measurable increase in correct answer confidence when relevant context is provided.
This notebook is a direct visual proof of why RAG is used in production AI systems.
