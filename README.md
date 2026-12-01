# Smart MCQ Solver

Given a science question and five options, rank the three most likely answers.

This is a record of deep learning experiments on a small, repetitive dataset, and of what
happens to their scores once the repetition is controlled for.

## The main finding

The 2,000 training rows are not 2,000 different questions. The same question comes back with
different instruction wording, shuffled options or different wrong answers: the rows form only
**208 groups** of related questions (median size 10).

A random train/validation split therefore tests a model on near-copies of what it trained on.

| Model | Random split | Grouped split |
|---|---|---|
| BiLSTM with its own word vectors | 0.987 | 0.468 |
| BiLSTM on RoBERTa token vectors | 0.972 | 0.534 |
| Never reads the question, only memorises correct option texts | 0.985 | 0.430 |

The last row knows no science and still reaches 0.985, so a high random-split score shows
nothing. **Every comparison below uses the grouped split**, where related rows stay in the
same fold.

## Results

MAP@3 over five folds (mean ± standard deviation between folds). Random guessing is 0.367.

| Approach | Grouped | Random |
|---|---|---|
| **Baselines** | | |
| Pick the longest option | 0.529 ± 0.036 | 0.529 |
| TF-IDF similarity | 0.305 ± 0.012 | 0.253 |
| Surface clues + gradient boosting | 0.525 ± 0.021 | 0.848 |
| Option memoriser (leak detector) | 0.430 ± 0.033 | 0.985 |
| **Small models trained here** | | |
| EmbeddingNN over 18 features | 0.568 ± 0.048 | 0.856 |
| BiLSTM, own word vectors | 0.468 ± 0.033 | 0.987 |
| RoBERTa vectors + option scorer | 0.523 ± 0.061 | 0.634 |
| RoBERTa vectors + cross-option attention | 0.511 ± 0.054 | 0.615 |
| BiLSTM on RoBERTa tokens + attention pooling | 0.534 ± 0.037 | 0.972 |
| **Combining EmbeddingNN, cross-option attention and token BiLSTM** | | |
| Average of the three | 0.566 ± 0.029 | not run |
| Stacking, second model trained on seen rows | 0.552 ± 0.048 | not run |
| Stacking, second model trained on unseen rows | 0.544 ± 0.031 | not run |
| **RoBERTa-base as a multiple-choice model, 2 epochs** | | |
| Frozen encoder | 0.543 ± 0.052 | not run |
| LoRA (r=16) | 0.555 ± 0.028 | not run |
| Full fine-tuning | 0.560 ± 0.052 | not run |
| **Qwen2.5-1.5B-Instruct, no training, 500 sampled questions** | | |
| Scores of the letters A to E, no examples | 0.798 ± 0.029 | not run |
| The same with 5 examples from the training folds | 0.834 ± 0.028 | not run |
| No examples, averaged over five orders of the options | **0.873 ± 0.024** | not run |

## What the experiments show

1. **Reading a language model's letter scores works far better than anything trained here.**
   Qwen puts the right answer first 79% of the time when its scores are averaged over five
   option orders, against 68% for a single order and 74% with five examples;
   EmbeddingNN manages 40%. Its knowledge most likely comes from its own pretraining. It was
   scored on 100 random questions per fold because a question takes seconds on a 4 GB card,
   so its row is not an exact like-for-like with the others.
2. **The small models barely learn anything that transfers.** The best, EmbeddingNN (0.568),
   is only 0.04 above picking the longest option, about the size of the variation between
   folds. The data covers too few distinct questions.
3. **Cross-option attention did not help** (0.511 with it, 0.523 without).
4. **Stacking did not beat a plain average**, whether its second-level model learned from seen
   or unseen rows.
5. **Training more of RoBERTa fitted the training rows, not unfamiliar questions.** Frozen,
   LoRA and full fine-tuning scored 0.543, 0.555 and 0.560, while their scores on training rows
   were 0.607, 0.902 and 0.995. The original finding that full fine-tuning does worse did not
   hold with RoBERTa (the original used DeBERTa). One fold failed to learn on its first attempt
   and was rerun; both attempts are recorded in the [experiment log](EXPERIMENT_LOG.md).
6. **Option length is a strong shortcut in this dataset.** "Pick the longest" scores 0.529,
   so a model's score should be read against that, not against random guessing.

Differences of a few hundredths in these tables are within the spread between folds and should
not be read as one method beating another.

## Further experiments

Details, tables and caveats are in the [experiment log](EXPERIMENT_LOG.md).

- **Text processing.** Matching question words to options scores below random guessing; stop
  word removal, stemming and lemmatization did not help.
- **Improving the network.** Richer inputs and a different design did not beat the original
  0.568.
- **Combinations.** The best of 127 without a language model reached 0.606 on folds not used to
  choose it. Adding other models to Qwen gained essentially nothing (0.816 to 0.822).
- **Other ways of asking Qwen** (500 sampled questions). Averaging over five option orders
  raised it from 0.798 to 0.873. Scoring each option's text by how likely the model finds it
  (perplexity) was far worse, 0.535 at best.
- **Retrieval from Wikipedia** (500 sampled questions). Qwen scored 0.807 with no passage,
  0.794 with unrelated passages and 0.851 with retrieved ones. The gain is smaller than the
  variation between folds.

## How it is measured

- **Grouping.** Rows are linked when they share the question text (instruction wording
  removed), the set of five options, or the correct answer text. Linked rows go to one fold.
  See [`smartmcq/data.py`](smartmcq/data.py).
- **No peeking.** TF-IDF vocabularies and feature scaling are fitted on training rows. The
  training epoch is chosen on a part of the training rows, never on the rows being scored.
  (The fine-tuning runs use a fixed two epochs.) Fine-tuning scores on
  training rows are measured on the first 400 of them.
- **Metric.** MAP@3: 1 point if the right answer is ranked first, 1/2 if second, 1/3 if third.
  Ties count against the model.

## Run it

Python 3.10 or newer. A CUDA GPU is needed for the Qwen and fine-tuning runs; the figures here
came from a 4 GB GTX 1650.

```bash
pip install -r requirements.txt
python -m pytest
python -m smartmcq.evaluate      # baselines
python -m smartmcq.run_deep      # the neural models, both splits
python -m smartmcq.stacking
python -m smartmcq.llm
python -m smartmcq.finetune      # many hours on a 4 GB card; saves after each fold
python -m smartmcq.report        # prints the main results table

# further experiments
python -m smartmcq.text_experiments
python -m smartmcq.text_nltk     # also needs the NLTK WordNet corpus
python -m smartmcq.improved
python -m smartmcq.llm_all       # Qwen on all 2000 questions
python -m smartmcq.combos
python -m smartmcq.fetch_wiki    # downloads about 14 MB of article text
python -m smartmcq.rag
python -m smartmcq.llm_variants  # option orders, perplexity, blend
```

Result files are in [`results/`](results). The first run downloads RoBERTa-base,
all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct from Hugging Face.

Demo (one page, type a question and five options):

```bash
pip install -r deployment/requirements.txt
streamlit run deployment/app.py
```

## Repository

| Path | Contents |
|---|---|
| `smartmcq/` | Data grouping, baselines, models and experiment scripts |
| `tests/` | Checks for the splits, metric and model shapes |
| `results/` | Saved scores behind the tables |
| `deployment/` | Streamlit demo |
| `notebooks/`, `kaggle_submission/`, `scripts/` | The original experiments |
| `docs/`, `reports/` | Original notes and report |

## The original work and this re-evaluation

The notebooks are the original experiments: TF-IDF and NLI baselines, DeBERTa fine-tuning,
retrieval, LLM logit scoring, larger models, feature ensembles and a three-model stack. The
three architectures, the stacking idea, the logit-scoring idea and the question about
fine-tuning all come from there.

The `smartmcq/` package, the grouped evaluation, the results above and this README were added
later with the help of an AI coding assistant.

About the original figures:

- The final submission was reported at **0.75084 private / 0.74937 public** on Kaggle. The
  notebooks have no saved outputs, so this repository cannot reproduce or prove those scores.
- The very high validation scores recorded at the time came from random splits. The gap to the
  leaderboard is explained by related questions, not by TF-IDF vocabulary.
- Many test questions repeat training questions, so a leaderboard score on this data is not by
  itself evidence of science knowledge.
- Notes inside the notebook folders, `docs/` and `reports/` were written at the time and may
  repeat claims this re-evaluation does not support.

The re-implementation is not identical to the notebooks: padding is masked in the BiLSTM;
AdamW with a cosine schedule and standardised features are used; epochs differ (EmbeddingNN 60
instead of 150, RoBERTa heads 12 instead of 10, token BiLSTM 10 instead of 20); the
second-level model is scikit-learn gradient boosting instead of LightGBM; Qwen is 1.5B instead
of 7B or 14B; and the fine-tuning comparison uses RoBERTa instead of DeBERTa. The numbers here
therefore test the ideas, not the exact original runs.
