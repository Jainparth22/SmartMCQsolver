# API Experiments — Failing Gracefully Under Real-World Constraints

These notebooks document 3 real-world failures with external API inference. Each failure taught a valuable lesson.

## Notebooks

### `mcq_groq_kaggle.ipynb` — Groq API + Llama-3.1-70B
**What happened:** Mid-run, Groq deprecated `llama-3.1-70b-versatile` (HTTP 400 "model not found").
Also: rate limit of 1,000 tokens/minute for 500 questions = 8+ hours minimum.

**Lesson:** Never depend on external API for competition inference. Model names change. Quotas hit. Networks drop.

### `mcq_gemini_batch.ipynb` — Gemini Flash Batch API
**Innovation:** Batched 5 questions per API call to reduce latency from 33 min to ~7 min.
**What happened:** After 45/500 questions, daily free-tier quota exhausted.

**Lesson:** Always check quota before starting a long API run. Batch aggressively.

### `mcq_gemini_rest.ipynb` — Gemini Raw REST API
Switched from Python client library to raw HTTP requests to bypass library version conflicts.
Worked — until hitting the daily quota again.

**Lesson:** Local GPU inference (Kaggle T4) is more reliable, faster, and free for competition use.

## The Alternative That Worked

All of these API approaches were replaced by:
```python
# Load model locally on Kaggle T4 GPU
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True))

# Extract logits locally — no API, no quota, no rate limits
logits = model(input_ids).logits[0, -1, :]
```
