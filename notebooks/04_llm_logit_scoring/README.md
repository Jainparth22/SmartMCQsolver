# LLM Logit Scoring — The Breakthrough

## The Core Insight

For MCQ tasks, LLMs should never generate text. They should be used as probability estimators.

```python
# Wrong approach (generation):
output = model.generate(prompt_ids, max_new_tokens=20)
# -> "I believe the answer is A, and possibly C because..."
# Parser breaks constantly.

# Right approach (logit extraction):
with torch.no_grad():
    logits = model(prompt_ids).logits[0, -1, :]  # final position
scores = {opt: logits[token_id].item() for opt, token_id in zip("ABCDE", token_ids)}
# -> {"A": 2.31, "B": 8.74, "C": 1.12, "D": -0.43, "E": 0.88}
# Always 5 clean numbers. No parsing. No generation noise.
```

A single forward pass reads the model's actual internal probability over answer tokens.

## Notebooks

| File | Approach | Score |
|---|---|---|
| `mcq_llm_zeroshot.ipynb` | Text generation (wrong) | ~0.55 fragile |
| `mcq_logit_scoring.ipynb` | Zero-shot logit extraction | 0.626 |
| `mcq_cot_logit.ipynb` | Chain-of-thought + logit | 0.8417 val |
| `mcq_fewshot_logit.ipynb` | 5-shot logit — BEST | **0.70490** |
| `mcq_fewshot_logit_SUBMIT.ipynb` | Same, WandB removed | 0.70490 |
| `mcq_fewshot_logit_SUBMIT_FIXED.ipynb` | 10-shot, bug fixed | Ready |
| `mcq_perplexity.ipynb` | Perplexity scoring | 0.640 |

## The Token Truncation Bug

The first 10-shot version scored 0.564 (WORSE than 5-shot). Root cause: `max_prompt_len=1800` was too small. 10 shot examples used ~1700 tokens, leaving no room for the actual question. The model scored logits with no question present — random predictions. Fixed by bumping `max_prompt_len` to 3072.
