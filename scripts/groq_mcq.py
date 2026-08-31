"""
MCQ Solver via Groq API (Llama-3.1-70B)
========================================
FREE — No GPU needed — Runs locally in ~17 minutes

SETUP:
1. pip install groq pandas tqdm
2. Get free API key from https://console.groq.com
3. Run: python groq_mcq.py --api_key YOUR_KEY_HERE
"""

import os, re, time, json, argparse
import pandas as pd
from tqdm import tqdm

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR   = r"c:\Users\parth\Desktop\DLP"
OUT_FILE   = r"c:\Users\parth\Desktop\DLP\submission_groq.csv"
CKPT_FILE  = r"c:\Users\parth\Desktop\DLP\groq_checkpoint.json"

MODEL      = "llama-3.1-70b-versatile"   # free on Groq
DELAY      = 2.1    # seconds between requests (keeps under 30 req/min limit)
OPTION_COLS = ["A", "B", "C", "D", "E"]

BOILERPLATE = [
    r"^pick the best possible answer:\s*",
    r"^determine the correct option:\s*",
    r"^identify the correct statement:\s*",
    r"^select the most accurate option:\s*",
    r"^choose the correct answer:\s*",
    r" among the listed options\.?\s*$",
    r" from the following choices\.?\s*$",
    r" carefully\.?\s*$",
]

# ── HELPERS ─────────────────────────────────────────────────────────────────
def strip_boilerplate(text):
    for p in BOILERPLATE:
        text = re.sub(p, "", str(text), flags=re.IGNORECASE).strip()
    return text


def build_prompt(row):
    question = row["prompt_clean"]
    options  = "\n".join([f"{c}) {row[f'{c}_clean']}" for c in OPTION_COLS])
    return f"""You are an expert at answering multiple-choice questions across all academic domains including science, philosophy, history, and mathematics.

Question: {question}

Options:
{options}

Instructions:
- Carefully analyze each option.
- Identify the single correct answer.
- Rank the top 3 most likely correct answers from best to worst.
- Output ONLY 3 capital letters (A, B, C, D, or E) separated by single spaces.
- Do NOT include any explanation, punctuation, or extra text.

Answer (3 letters, best to worst):"""


def parse_response(text, fallback=None):
    """Parse LLM output to extract exactly 3 answer labels."""
    text = text.strip().upper()
    text = re.sub(r"[^A-E\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    found, seen = [], set()
    for char in text.split():
        if char in "ABCDE" and char not in seen:
            found.append(char)
            seen.add(char)
        if len(found) == 3:
            break

    # Pad with remaining options if fewer than 3 found
    if len(found) < 3:
        for opt in OPTION_COLS:
            if opt not in seen:
                found.append(opt)
                if len(found) == 3:
                    break

    return found[:3]


def load_checkpoint():
    """Load saved progress to resume from where we left off."""
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE) as f:
            return json.load(f)
    return {}


def save_checkpoint(results):
    """Save progress after every question."""
    with open(CKPT_FILE, "w") as f:
        json.dump(results, f)


# ── MAIN ────────────────────────────────────────────────────────────────────
def main(api_key):
    from groq import Groq

    client = Groq(api_key=api_key)

    # Load data
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    for df in [train, test]:
        df["prompt_clean"] = df["prompt"].apply(strip_boilerplate)
        for col in OPTION_COLS:
            df[f"{col}_clean"] = df[col].apply(lambda x: str(x).strip())

    print(f"Train: {train.shape}  |  Test: {test.shape}")
    print(f"Model: {MODEL}")
    print(f"Delay: {DELAY}s between requests")
    print(f"ETA:   ~{round(len(test) * DELAY / 60, 1)} minutes")
    print()

    # Load checkpoint (resume support)
    checkpoint = load_checkpoint()
    print(f"Loaded checkpoint: {len(checkpoint)} questions already done")

    results = dict(checkpoint)   # {str(test_id): prediction_string}
    errors  = 0

    for _, row in tqdm(test.iterrows(), total=len(test), desc="Groq API"):
        row_id = str(row["id"])

        # Skip already completed questions
        if row_id in results:
            continue

        prompt = build_prompt(row)

        # Call Groq API with retry
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=20,
                    temperature=0.0,    # greedy — deterministic
                )
                raw_text = response.choices[0].message.content
                pred     = parse_response(raw_text)
                results[row_id] = " ".join(pred)
                save_checkpoint(results)
                break

            except Exception as e:
                err_str = str(e)
                if "rate_limit" in err_str.lower() or "429" in err_str:
                    wait = (attempt + 1) * 10
                    print(f"\n  Rate limit hit — waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"\n  Error on row {row_id}: {err_str}")
                    errors += 1
                    results[row_id] = "A B C"   # safe fallback
                    save_checkpoint(results)
                    break

        time.sleep(DELAY)

    # Build final submission
    print(f"\nDone! Errors: {errors}")
    print(f"Building submission from {len(results)} predictions...")

    rows = []
    for _, row in test.iterrows():
        row_id = str(row["id"])
        pred   = results.get(row_id, "A B C")
        rows.append({"ID": row["id"], "Prediction": pred})

    sub = pd.DataFrame(rows)

    # Validate
    valid = set("ABCDE")
    bad   = 0
    for i, pred in enumerate(sub["Prediction"]):
        parts = str(pred).split()
        if len(parts) != 3 or len(set(parts)) != 3 or not all(p in valid for p in parts):
            sub.at[i, "Prediction"] = "A B C"
            bad += 1

    if bad > 0:
        print(f"Fixed {bad} malformed predictions with fallback 'A B C'")

    sub.to_csv(OUT_FILE, index=False)
    print(f"\nSaved: {OUT_FILE}")
    print(f"Rows:  {len(sub)}")
    print("\nSample predictions:")
    print(sub.head(10).to_string(index=False))
    print("\nDone! Upload submission_groq.csv to Kaggle.")

    # Clean up checkpoint
    if os.path.exists(CKPT_FILE):
        os.remove(CKPT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCQ Solver via Groq API")
    parser.add_argument("--api_key", required=True, help="Your Groq API key")
    args = parser.parse_args()
    main(args.api_key)
