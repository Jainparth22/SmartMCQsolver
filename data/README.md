# Data

Competition dataset from: [Smart MCQ Solver Challenge](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)

## Files

| File | Size | Description |
|---|---|---|
| `train.csv` | ~1.9 MB | ~2,000 rows. Columns: id, prompt, A, B, C, D, E, answer |
| `test.csv` | ~461 KB | ~500 rows (272 unique after dedup). No answer column. |
| `sample_submission.csv` | 5 KB | Format: id, prediction (3 space-separated letters, e.g., "A C B") |

## Dataset Quirk

The test set has 500 rows but only 272 unique questions (by option-set deduplication). Near-duplicate questions exist with different IDs. This matters for cross-validation: use group-aware CV to avoid leaking near-duplicates between folds.

```python
# Detect duplicates
key = df[["A","B","C","D","E"]].astype(str).agg("|".join, axis=1)
print(f"{df.shape[0]} rows, {key.nunique()} unique questions")
```

## Schema

- `id`: Unique integer identifier
- `prompt`: Question text (often prefixed with "Pick the best possible answer:")
- `A`, `B`, `C`, `D`, `E`: Five possible answer choices (strings)
- `answer`: Correct answer label (A/B/C/D/E) — present in train only
