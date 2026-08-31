# Deployment Guide — HuggingFace Spaces

**Time required:** ~10 minutes  
**Cost:** Free (HuggingFace free tier is sufficient)

---

## Step 1: Create a HuggingFace Account

Go to https://huggingface.co and sign up if you don't already have an account.

---

## Step 2: Create a New Space

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"** (top right)
3. Fill in the form:
   - **Space name:** `smart-mcq-solver` (or any name)
   - **License:** MIT
   - **SDK:** Select **Gradio**
   - **Hardware:** CPU Basic (Free) — sufficient for this app
4. Click **"Create Space"**

You will be taken to a new empty Space with instructions to push files.

---

## Step 3: Upload the Files

You have two options:

### Option A — Upload via Web UI (Easiest)

1. In your new Space, click **"Files"** tab
2. Click **"Add file"** → **"Upload files"**
3. Upload all three files from your `deployment/` folder:
   - `app.py`
   - `requirements.txt`
   - `README.md`
4. Click **"Commit changes to main"**

The Space will automatically start building. Wait 2-3 minutes.

### Option B — Push via Git (If you have git set up)

```bash
# Clone your new space (replace YOUR_USERNAME and SPACE_NAME)
git clone https://huggingface.co/spaces/YOUR_USERNAME/SPACE_NAME

# Copy the deployment files into the cloned folder
copy C:\Users\parth\Desktop\DLP\deployment\* SPACE_NAME\

# Push to HuggingFace
cd SPACE_NAME
git add .
git commit -m "Initial deployment: Smart MCQ Solver"
git push
```

---

## Step 4: Wait for Build to Complete

After uploading, HuggingFace will:
1. Install packages from `requirements.txt` (~2-3 minutes)
2. Download the Sentence-BERT model (~500MB, one time only)
3. Launch the Gradio app

You will see a green "Running" badge when it is ready.

---

## Step 5: Test the App

1. Click on the **"App"** tab in your Space
2. You will see the Smart MCQ Solver interface
3. Click one of the **Example Questions** to auto-fill and test
4. Click **"Predict Top 3 Answers"**
5. You should see predictions and a bar chart

---

## Step 6: Get the Public URL

Your app will have a public URL in the format:
```
https://huggingface.co/spaces/YOUR_USERNAME/smart-mcq-solver
```

Copy this URL and include it in your:
- GitHub repository README
- Project report (Limitations & Future Work section)
- Viva presentation

---

## What to Say in the Viva About Deployment

> "I deployed the model as a Gradio web application on HuggingFace Spaces.
> Users can enter any MCQ question with five options and the app returns the top 3
> predicted answers from two models — TF-IDF (built from scratch) and Sentence-BERT
> (pretrained). The final Kaggle model (XGBoost + LightGBM) requires the labelled
> training data to fit, so it cannot be exposed in a public demo without leaking
> the answer key. The deployed app shows the underlying similarity models instead."

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Build fails with package error | Check `requirements.txt` has correct package names |
| App shows "Loading..." forever | The SBERT model is still downloading — wait 3-5 min |
| "RuntimeError: out of memory" | Upgrade to CPU Upgrade tier in Space settings |
| App crashes on prediction | Check that all 5 option boxes are filled in |
