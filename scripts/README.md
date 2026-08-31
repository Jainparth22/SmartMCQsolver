# Scripts — Local API Inference

Python scripts for running LLM inference locally (no Jupyter notebook environment needed).

## Files

### `gemini_mcq.py`
Calls Google Gemini Flash API for MCQ scoring. Batches 5 questions per API call to reduce token overhead. Implements exponential backoff for quota errors.

```bash
export GEMINI_API_KEY="your-key"
python gemini_mcq.py --input data/test.csv --output submission_gemini.csv
```

### `groq_mcq.py`
Calls Groq API (Llama-70B) for MCQ scoring. Includes retry logic and robust response parsing. Note: Llama-3.1-70B-Versatile was deprecated by Groq during the competition run.

```bash
export GROQ_API_KEY="your-key"
python groq_mcq.py --input data/test.csv --output submission_groq.csv
```

### `run_gemini_local.py`
Lightweight Gemini API runner. Loads API key from environment variable. Designed for local testing before scaling to full dataset.
