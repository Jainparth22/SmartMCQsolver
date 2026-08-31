"""
MCQ Solver — Google Gemini 2.0 Flash | BATCH MODE (5 questions per call)
=========================================================================
Setup:
  1. Get free API key at https://aistudio.google.com  (30 seconds, Google account)
  2. pip install google-generativeai pandas tqdm
  3. python gemini_mcq.py --api_key YOUR_KEY

BATCH MODE: 5 questions per API call
  500 questions / 5 = 100 API calls × 4s = ~7 MINUTES TOTAL!
"""

import os, re, time, json, argparse
import pandas as pd
from tqdm import tqdm

DATA_DIR    = r"c:\Users\parth\Desktop\DLP"
OUT_FILE    = r"c:\Users\parth\Desktop\DLP\submission_gemini.csv"
CKPT_FILE   = r"c:\Users\parth\Desktop\DLP\gemini_checkpoint.json"

MODEL       = "gemini-1.5-flash"
BATCH_SIZE  = 5      # questions per API call
DELAY       = 4.1    # seconds between batches (15 RPM limit, each call covers 5 questions)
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

def strip_boilerplate(text):
    for p in BOILERPLATE:
        text = re.sub(p, "", str(text), flags=re.IGNORECASE).strip()
    return text


# ── BATCH PROMPT ─────────────────────────────────────────────────────────────

def build_batch_prompt(rows):
    """
    Build a single prompt for a batch of questions.
    Asks Gemini to answer all N questions in one shot.

    Expected output format (one line per question):
        1: B A D
        2: C E A
        ...
    """
    lines = [
        "Answer each multiple-choice question below.",
        "For each, output ONLY the question number followed by 3 letters (A-E) "
        "ranked from most to least likely correct.",
        "Use this exact format, one line per question:",
        "1: X Y Z",
        "2: X Y Z",
        "(no explanations, no extra text)\n",
    ]

    for i, row in enumerate(rows, 1):
        q    = row["prompt_clean"]
        opts = "  ".join([f"{c}) {row[f'{c}_clean']}" for c in OPTION_COLS])
        lines.append(f"[{i}] {q}\n     {opts}\n")

    return "\n".join(lines)


def parse_batch_response(text, batch_size):
    """
    Parse Gemini's batch response into a list of top-3 predictions.

    Looks for lines like:
        1: B A D
        2: C E A
    Falls back to 'A B C' for any missing/malformed line.
    """
    results = {}

    # Try to match numbered answer lines: "1: B A D" or "1. B A D"
    for match in re.finditer(r"(\d+)\s*[:.]\s*([A-E][^A-Z\n]*)", text.upper()):
        q_num = int(match.group(1))
        raw   = match.group(2)
        # Extract letters
        letters = re.findall(r"[A-E]", raw)
        found, seen = [], set()
        for l in letters:
            if l not in seen:
                found.append(l)
                seen.add(l)
            if len(found) == 3:
                break
        # Pad if needed
        for opt in OPTION_COLS:
            if len(found) == 3: break
            if opt not in seen:
                found.append(opt)
        results[q_num] = found[:3]

    # Fill in any missing questions with fallback
    return [results.get(i, ["A", "B", "C"]) for i in range(1, batch_size + 1)]


def load_checkpoint():
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE) as f:
            return json.load(f)
    return {}

def save_checkpoint(results):
    with open(CKPT_FILE, "w") as f:
        json.dump(results, f)

def apk(actual, predicted, k=3):
    if not predicted: return 0.0
    predicted = predicted[:k]
    score, hits = 0.0, 0.0
    for i, p in enumerate(predicted):
        if p == actual and p not in predicted[:i]:
            hits += 1.0
            score += hits / (i + 1.0)
    return score / min(1, k)

def mapk(actuals, predictions, k=3):
    import numpy as np
    return float(np.mean([apk(a, p, k) for a, p in zip(actuals, predictions)]))


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main(api_key):
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(MODEL)

    # Load data
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    for df in [train, test]:
        df["prompt_clean"] = df["prompt"].apply(strip_boilerplate)
        for col in OPTION_COLS:
            df[f"{col}_clean"] = df[col].apply(lambda x: str(x).strip())

    n_batches = (len(test) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"Train: {train.shape}  |  Test: {test.shape}")
    print(f"Model      : {MODEL}")
    print(f"Batch size : {BATCH_SIZE} questions per API call")
    print(f"API calls  : {n_batches}")
    print(f"ETA        : ~{round(n_batches * DELAY / 60, 1)} minutes\n")

    # API test
    test_resp = model.generate_content("Say OK").text
    print(f"API test: '{test_resp.strip()}' — working!\n")

    # ── Quick validation (1 batch of 5 train rows) ──
    print("Quick batch validation on 10 training rows (2 batches)...")
    val_rows  = [train.iloc[i] for i in range(10)]
    val_preds = []

    for b in range(0, 10, BATCH_SIZE):
        batch = val_rows[b:b+BATCH_SIZE]
        prompt = build_batch_prompt(batch)
        try:
            raw   = model.generate_content(prompt).text
            preds = parse_batch_response(raw, len(batch))
        except Exception as e:
            print(f"  Val error: {e}")
            preds = [["A","B","C"]] * len(batch)
        val_preds.extend(preds)
        time.sleep(DELAY)

    val_map3 = mapk(train.iloc[:10]["answer"].tolist(), val_preds)
    print(f"\nGemini Batch MAP@3 (val-10): {val_map3:.4f}")
    print(">> SHARE THIS OUTPUT <<\n")

    # ── Full test inference ──
    checkpoint = load_checkpoint()   # {str(id): "B A C"}
    results    = dict(checkpoint)
    done_ids   = set(results.keys())

    # Build list of remaining test rows
    remaining = [(i, row) for i, row in test.iterrows()
                 if str(row["id"]) not in done_ids]
    print(f"Checkpoint: {len(done_ids)} done | Remaining: {len(remaining)}")

    # Group remaining into batches
    batches = [remaining[i:i+BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]

    errors = 0
    pbar = tqdm(batches, desc="Gemini batch inference")
    for batch in pbar:
        batch_rows = [row for _, row in batch]
        batch_ids  = [str(row["id"]) for row in batch_rows]

        prompt = build_batch_prompt(batch_rows)

        for attempt in range(4):
            try:
                raw   = model.generate_content(prompt).text
                preds = parse_batch_response(raw, len(batch_rows))
                for bid, pred in zip(batch_ids, preds):
                    results[bid] = " ".join(pred)
                save_checkpoint(results)
                break
            except Exception as e:
                err = str(e)
                if "429" in err or "quota" in err.lower() or "rate" in err.lower():
                    wait = (attempt + 1) * 12
                    pbar.write(f"  Rate limit — waiting {wait}s...")
                    time.sleep(wait)
                else:
                    pbar.write(f"  Error: {err[:80]}")
                    for bid in batch_ids:
                        results[bid] = "A B C"
                    save_checkpoint(results)
                    errors += len(batch_ids)
                    break

        time.sleep(DELAY)

    # ── Build submission ──
    rows_out = []
    for _, row in test.iterrows():
        pred = results.get(str(row["id"]), "A B C")
        rows_out.append({"ID": row["id"], "Prediction": pred})

    sub = pd.DataFrame(rows_out)

    valid = set("ABCDE")
    fixed = 0
    for i, pred in enumerate(sub["Prediction"]):
        parts = str(pred).split()
        if len(parts) != 3 or len(set(parts)) != 3 or not all(p in valid for p in parts):
            sub.at[i, "Prediction"] = "A B C"
            fixed += 1

    sub.to_csv(OUT_FILE, index=False)
    print(f"\nSaved  : {OUT_FILE}")
    print(f"Rows   : {len(sub)}  |  Errors: {errors}  |  Fixed: {fixed}")
    print("\nUpload submission_gemini.csv to Kaggle!")

    if os.path.exists(CKPT_FILE):
        os.remove(CKPT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini Batch MCQ Solver")
    parser.add_argument("--api_key", required=True, help="Google AI Studio API key")
    args = parser.parse_args()
    main(args.api_key)

