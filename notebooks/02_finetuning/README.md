# Milestone 4 — Fine-Tuning Experiments

## The Most Important Lesson in This Project

Fine-tuned DeBERTa (0.352) was WORSE than zero-shot DeBERTa (0.494).

This counterintuitive result — the fine-tuned model performing worse than the base model — is the scientific justification for every subsequent architectural decision in this project.

## Notebooks

### `mcq_finetune.ipynb`
Full fine-tuning of `microsoft/deberta-v3-small` (140M parameters) using HuggingFace `AutoModelForMultipleChoice`. Formats each question as 5 (question, option) pairs. AdamW optimizer with linear warmup scheduler.

**Result: 0.352 Kaggle MAP@3** (train accuracy: 92% — catastrophic overfitting)

### `mcq_m4_deberta_lora_colab.ipynb`
LoRA fine-tuning using PEFT. Configuration: r=16, alpha=32. Only 0.3% of parameters trained (low-rank adapter matrices inserted into each transformer layer). Reduces overfitting risk vs full fine-tuning.

**Result: ~0.40 Kaggle MAP@3** (better than full FT, still below zero-shot)

### `mcq_m4_deberta_lora_kaggle.ipynb`
Same LoRA approach optimized for Kaggle T4 GPU. Includes gradient checkpointing and fp16 mixed precision for memory efficiency.
