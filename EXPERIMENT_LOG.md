# Experiment log

What was tried in the re-evaluation, including what did not work. Every score is MAP@3 over
five folds that keep related questions together; random guessing is 0.367 and picking the
longest option is 0.529. Rows marked "500" use 100 sampled questions per fold.

Most gaps below are a few hundredths, which is within the variation between folds. All of
these experiments also reuse the same 2,000 rows, so the more that is tried, the more likely
a small gain is luck.

## 1. Classic text processing

Code: [`text_experiments.py`](smartmcq/text_experiments.py),
[`text_nltk.py`](smartmcq/text_nltk.py). Results: `results/text.json`, `results/text_nltk.json`.

| Representation | Match question to option (no training) | Learn from option text only |
|---|---|---|
| TF-IDF words | 0.259 | 0.413 |
| Stop words removed | 0.183 | 0.392 |
| Stop words only | 0.194 | 0.289 |
| Word pairs | 0.305 | 0.457 |
| Character 3-5 grams | 0.294 | 0.455 |
| BM25 | 0.254 | not run |

- **Matching question words scores below random guessing.** Correct options reuse fewer
  question words (18.4%) than wrong ones (20.7%).
- **Stemming and lemmatization did not help.** With word pairs, learned from option text:
  none 0.457, WordNet lemmatization 0.431, Porter 0.429, Snowball 0.421.
- A logistic regression on all match scores plus length clues reached 0.580.
- Pretrained scorers applied without training: MiniLM sentence similarity 0.433, MS MARCO
  cross-encoder 0.468.

## 2. Trying to improve the from-scratch network

Code: [`improved.py`](smartmcq/improved.py). Results: `results/improved.json`.

**It was not improved.** The original EmbeddingNN scores 0.568.

| Version | MAP@3 |
|---|---|
| Linear model on the richer inputs, no network | 0.579 |
| Network, richer inputs, 1 seed | 0.558 |
| + a linear path beside the hidden layer | 0.578 |
| + context from the other options | 0.541 |
| All changes, 5 seeds | 0.553 |
| Linear path, no context, 5 seeds | 0.568 |

Removing any one group of inputs left the score between 0.545 and 0.559. A linear model does
as well as any of the networks, which suggests the limit is the data (208 groups of related
questions), not the architecture.

## 3. Fine-tuning RoBERTa

Code: [`finetune.py`](smartmcq/finetune.py). Results: `results/finetune.json`.

| Trained part | Unfamiliar questions | Training rows |
|---|---|---|
| Output layer only | 0.543 | 0.607 |
| LoRA | 0.555 | 0.902 |
| Whole model | 0.560 | 0.995 |

Training more of the model fitted the training rows far better and unfamiliar questions
hardly at all.

**One fold was rerun.** On the first attempt fold 4 did not learn even its training rows
(0.520) and scored 0.442. It was run again with loss logging, having decided beforehand that
the rerun would be used; it learned (0.987) and scored 0.585. The first attempt is kept in
`results/finetune_fold4_first_attempt.json`. Why it failed the first time is not established.

## 4. Combining approaches

Code: [`combos.py`](smartmcq/combos.py). A combination averages its members' standardised
scores. The best one was chosen on one fold assignment and then measured on three others.

| Combination | Chosen-on folds | Fresh folds |
|---|---|---|
| Best without a language model: longest option + classic features + sentence embeddings (of 127) | 0.618 | 0.606 |
| Original network alone | 0.564 | 0.570 |
| Qwen letter scores alone | 0.816 | 0.816 |
| Best with Qwen: Qwen letters + improved network that also reads Qwen's scores (of 511) | 0.820 | 0.822 |

- Without a language model, combining weak scorers gave a modest gain, still inside the
  variation between folds.
- With Qwen, combining added essentially nothing.

## 5. Retrieval from Wikipedia (500)

Code: [`fetch_wiki.py`](smartmcq/fetch_wiki.py), [`rag.py`](smartmcq/rag.py). Results:
`results/rag.json`. Articles were searched with the question's words only, never the options
or the answer. 649 articles; the text is not stored in this repository.

| What Qwen was given | MAP@3 | Right answer first |
|---|---|---|
| No passage | 0.807 ± 0.026 | 69% |
| Passages found for a different question (control) | 0.794 ± 0.052 | 67% |
| Three passages chosen by BM25 | 0.830 ± 0.054 | 73% |
| Three passages chosen by sentence embeddings | 0.851 ± 0.070 | 75% |
| Retrieval alone, no language model | 0.523 ± 0.087 | 37% |

- Relevant passages beat both no passage and unrelated text, so the gain comes from what was
  retrieved rather than from a longer prompt.
- The gain (about 0.04) is smaller than the variation between folds. Treat it as promising,
  not proven.
- The questions may have been written from Wikipedia articles (not confirmed). If so,
  retrieval looks better here than it would on other questions.
- These runs give Qwen no examples. Retrieval together with five examples was not tried.

## 6. Other ways of asking Qwen (500)

Code: [`llm_variants.py`](smartmcq/llm_variants.py). Results: `results/llm_variants.json`.
No examples are given and nothing is trained, except the classic-feature model in the blend.

| Method | MAP@3 | Right answer first |
|---|---|---|
| Letter scores, one option order | 0.798 ± 0.029 | 68% |
| Letter scores, averaged over five orders | **0.873 ± 0.024** | 79% |
| The same blended with the classic-feature model | 0.857 ± 0.018 | 77% |
| Perplexity of the option text, per token | 0.535 ± 0.094 | 42% |
| Perplexity of the option text, total | 0.421 ± 0.060 | 31% |
| Classic-feature model alone | 0.588 ± 0.074 | 40% |

- **Asking five times with the options rotated was the largest gain of this round** (+0.075),
  more than the variation between folds. It uses no labels. It suggests Qwen's answer depends
  noticeably on which letter an option is given, and averaging removes that.
- Blending in the small model made Qwen slightly worse.
- Perplexity judges how plausible the wording is, not whether it answers the question.
- It costs five model calls per question. Rotation was not combined with retrieval or with the
  five examples.
