# Large Models (14B) — Scaling Experiments

## Why 14B?

The 7B model (Qwen2.5-7B-Instruct) scored 0.705. The bottleneck for science MCQ is factual memorization — larger models see more data during pretraining and memorize more science facts. Moving from 7B to 14B doubles the factual capacity.

## Notebooks

### `mcq_qwen14b_colab.ipynb`
Qwen2.5-14B-Instruct loaded with 4-bit NF4 quantization on Google Colab A100.
5-shot logit scoring. Expected Kaggle score: ~0.72-0.75.

### `mcq_qwen14b_dynamic_colab.ipynb`
Dynamic shot selection: instead of fixed examples, picks the shortest available examples per label (A-E) from training data. This maximizes the number of shots that fit in context without truncation.

### `mcq_qwen14b_kaggle.ipynb`
Kaggle-optimized for dual T4 GPU (2x12GB VRAM). Key memory config:
```python
max_memory = {0: "12GiB", 1: "12GiB", "cpu": "30GiB"}
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    max_memory=max_memory,
    quantization_config=bnb_config
)
```
