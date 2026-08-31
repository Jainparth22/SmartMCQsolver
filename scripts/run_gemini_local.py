import os, re, time, json
import pandas as pd
import requests
from tqdm import tqdm

GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
MODEL = "gemini-flash-latest"
BATCH_SIZE = 5
DELAY = 4.2
OPTION_COLS = ["A","B","C","D","E"]

DATA_DIR = r"c:\Users\parth\Desktop\DLP\data"
OUT_FILE = r"c:\Users\parth\Desktop\DLP\submission_gemini_rest.csv"

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

def strip_bp(text):
    for p in [r"^pick the best possible answer:\s*", r" carefully\.?\s*$"]:
        text = re.sub(p, "", str(text), flags=re.IGNORECASE).strip()
    return text

for df in [train, test]:
    df["prompt_clean"] = df["prompt"].apply(strip_bp)
    for col in OPTION_COLS:
        df[f"{col}_clean"] = df[col].apply(lambda x: str(x).strip())

def build_batch_prompt(rows):
    lines = [
        "Answer each multiple-choice question below.",
        "For each, output ONLY the question number + 3 letters (A-E) best to worst.",
        "Format:",
        "1: X Y Z",
        "2: X Y Z\n",
    ]
    for i, row in enumerate(rows, 1):
        opts = "  ".join([f"{c}) {row[f'{c}_clean']}" for c in OPTION_COLS])
        lines.append(f"[{i}] {row['prompt_clean']}\n     {opts}\n")
    return "\n".join(lines)

def parse_batch(text, n):
    res = {}
    for m in re.finditer(r"(\d+)\s*[:.\-]\s*([A-E][^\n]*)", text.upper()):
        qn, raw = int(m.group(1)), m.group(2)
        found, seen = [], set()
        for ch in re.findall(r"[A-E]", raw):
            if ch not in seen:
                found.append(ch); seen.add(ch)
            if len(found) == 3: break
        for opt in OPTION_COLS:
            if len(found) == 3: break
            if opt not in seen: found.append(opt)
        res[qn] = found[:3]
    return [res.get(i, ["A","B","C"]) for i in range(1, n+1)]

def call_gemini_rest(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0}
    }
    resp = requests.post(url, headers={'Content-Type': 'application/json'}, json=payload).json()
    if 'error' in resp:
        raise Exception(resp['error']['message'])
    return resp['candidates'][0]['content']['parts'][0]['text']

print(f"Running {len(test)} rows...")
test_rows = [row for _, row in test.iterrows()]
batches   = [test_rows[i:i+BATCH_SIZE] for i in range(0, len(test_rows), BATCH_SIZE)]

all_preds = []
errors = 0

for batch in tqdm(batches, desc="Gemini batches"):
    prompt = build_batch_prompt(batch)
    for attempt in range(4):
        try:
            raw = call_gemini_rest(prompt)
            all_preds.extend(parse_batch(raw, len(batch)))
            break
        except Exception as e:
            err = str(e)
            if "quota" in err.lower() or "429" in err:
                wait = (attempt+1)*15
                print(f"\nRate limit — waiting {wait}s...")
                time.sleep(wait)
            else:
                print(f"\nError: {err[:70]}")
                all_preds.extend([["A","B","C"]]*len(batch))
                errors += len(batch)
                break
    time.sleep(DELAY)

print(f"\nDone! Predictions: {len(all_preds)} | Errors: {errors}")

sub = pd.DataFrame({
    "ID":         test["id"].values,
    "Prediction": [" ".join(p) for p in all_preds]
})

valid = set("ABCDE")
for i, pred in enumerate(sub["Prediction"]):
    parts = str(pred).split()
    if len(parts)!=3 or len(set(parts))!=3 or not all(p in valid for p in parts):
        sub.at[i,"Prediction"] = "A B C"

sub.to_csv(OUT_FILE, index=False)
print(f"Saved: {OUT_FILE}")
