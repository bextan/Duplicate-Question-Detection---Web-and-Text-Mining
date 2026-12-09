# Duplicate Question Detection on Stack Overflow Using Sentence Embeddings

Web and Text Mining course project. Given a new Stack Overflow question, find its
duplicates among existing questions, and compare a lexical baseline against
sentence embeddings.

| # | Approach | Idea |
|---|----------|------|
| 1 | **TF-IDF + cosine** | Bag of uni/bi-grams with a programming-aware tokenizer; IDF learned on the train split |
| 2 | **all-MiniLM-L6-v2 (pretrained)** | 384-d sentence embeddings, cosine similarity |
| 3 | **all-MiniLM-L6-v2 (fine-tuned)** | Same model, further trained on the train duplicate pairs with a contrastive loss |

## Dataset

[`mteb/StackOverflowDupQuestions`](https://huggingface.co/datasets/mteb/StackOverflowDupQuestions):
question **titles** from the Java, JavaScript and Python communities, in reranking format.
Every query comes with ~30 candidates: 1+ true duplicates and ~29 *hard* non-duplicates
from the same community.

| split | queries | pairs |
|-------|--------:|------:|
| train (HF) | 19,847 | 593,522 |
| test (HF) | 2,992 | 89,470 |

We carve **2,000 train queries out as a validation set** (`src/data.py`). It is used only
to choose the similarity threshold for precision/recall/F1, so the test split is never
touched until the final evaluation, and fine-tuning never sees it.

Two things about the data that matter for the methods:

* **No tags and no bodies.** Only titles are available. The programming language is
  *inferred* from keywords (`src/preprocess.py`), voting over the query and its ~30
  candidates, which come from the same community. This is a heuristic, so call it
  "inferred language" in the report.
* **Label leakage in ids/order.** Corpus ids start with `apositive_`/`negative_` and positives
  are listed first. Ids are never used as features, and ranking ties are broken randomly
  (`src/metrics.py`); otherwise TF-IDF, which gives many candidates a score of exactly 0,
  would look better than it is.

## Project structure

```
so-duplicate-detection/
├── app.py               Streamlit demo
├── run_all.py           runs the whole pipeline in order
├── requirements.txt
├── src/
│   ├── config.py        paths, model names, seeds, chart colours
│   ├── data.py          download + join the HF configs into a pairs table; train/val/test
│   ├── preprocess.py    cleaning, tokenizer, language inference
│   ├── eda.py           exploratory statistics + figures
│   ├── models.py        TF-IDF and embedding models behind one encode() interface
│   ├── metrics.py       MAP, MRR, P@1, R@k, nDCG@10; threshold P/R/F1, ROC-AUC, PR-AUC
│   ├── evaluate.py      scores every pair, writes the comparison table
│   ├── finetune.py      fine-tunes MiniLM (MultipleNegativesRankingLoss)
│   ├── analysis.py      comparison charts, score distributions, breakdowns,
│   │                    significance tests, error analysis
│   ├── build_index.py   search index for the demo
│   └── plotting.py      shared chart style
├── data/                cached dataset (created automatically)
├── models/              TF-IDF vectorizer + fine-tuned model
└── outputs/
    ├── figures/         all PNG charts for the report
    ├── tables/          CSV + Markdown tables (eda_summary.md, analysis_report.md, ...)
    ├── scores/          per-pair similarity scores of each model
    └── index/           demo search index
```

## Setup

Use a virtual environment. Keep it **outside OneDrive** if you can (it holds about 1 GB
of PyTorch files that OneDrive would otherwise try to sync), or exclude `.venv` from sync.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running

```powershell
python run_all.py                                   # everything except fine-tuning
python run_all.py --finetune --max-pairs 4000       # + a quick fine-tuning run on CPU
streamlit run app.py                                # demo
```

Or step by step:

| step | command | output |
|------|---------|--------|
| 1. data | `python -m src.data` | `data/*.parquet` |
| 2. EDA | `python -m src.eda` | `outputs/tables/eda_summary.md`, `outputs/figures/eda_*.png` |
| 3. baselines | `python -m src.evaluate --models tfidf minilm` | `outputs/tables/results_summary.md` |
| 4. fine-tune (optional) | `python -m src.finetune [--max-pairs N]` | `models/minilm-finetuned/` |
| 5. evaluate it | `python -m src.evaluate --models minilm-ft` | updates the summary table |
| 6. analysis | `python -m src.analysis` | `outputs/tables/analysis_report.md`, `outputs/figures/results_*.png` |
| 7. demo index | `python -m src.build_index` | `outputs/index/` |
| 8. demo | `streamlit run app.py` | browser app |

Scores are cached in `outputs/scores/`; pass `--force` to `src.evaluate` to recompute.

**Runtime on a CPU-only laptop** (Ryzen 5, 4 cores): data download ~1 min, EDA ~2 min,
TF-IDF ~15 s, MiniLM scoring of validation + test (~135k unique titles) ~20–30 min,
demo index ~10 min. Everything is cached, so each step only runs once.
If you change the tokenizer in `preprocess.py`, delete `models/tfidf.pkl` so TF-IDF is refit.

## How each part works

### 1. Preprocessing (`src/preprocess.py`)
Two pipelines, on purpose:
* **TF-IDF** needs normalisation because it can only match identical tokens: lowercase,
  HTML unescape, a regex tokenizer that keeps programming tokens intact (`c#`, `c++`,
  `node.js`, `os.path`, `__init__`), and English stop-word removal.
* **Embeddings** get only light cleaning (HTML entities, whitespace). Transformers have
  their own sub-word tokenizer and were trained on natural text, so removing stop
  words or lowercasing usually hurts them.

### 2. Exploratory statistics (`src/eda.py`)
Dataset overview, duplicates per query, title length distributions (queries vs candidates,
duplicates vs non-duplicates), inferred language counts, vocabulary size, type/token ratio,
hapax legomena, test OOV rate against the train vocabulary, top tokens overall and per
language, a Zipf plot, and **lexical overlap (Jaccard) of duplicate vs non-duplicate pairs**.
The last one is the key motivation: if many true duplicates share no words with the query,
a lexical model cannot find them, which is the argument for embeddings.

### 3. Models (`src/models.py`)
All models expose `encode(texts) -> L2-normalised vectors`, so cosine similarity is a dot
product and the same code scores pairs and searches the demo index. Each unique title is
encoded only once.

### 4. Evaluation (`src/metrics.py`, `src/evaluate.py`)
* **Ranking view** (the main one, like MTEB): rank each query's ~30 candidates.
  MAP, MRR, P@1, Recall@k, nDCG@10, with **95% bootstrap confidence intervals**
  for MAP and MRR (queries resampled 1,000 times).
* **Classification view**: a pair is a "duplicate" if similarity ≥ threshold.
  The threshold maximises F1 on the validation split and is applied unchanged to test,
  giving precision, recall and F1, plus threshold-free ROC-AUC and PR-AUC.
  Only ~3-4% of pairs are duplicates, so look at PR-AUC and F1 rather than accuracy.

### 5. Fine-tuning (`src/finetune.py`)
Triplets (query, duplicate, one hard non-duplicate) and **MultipleNegativesRankingLoss**:
for each query the duplicate must score higher than its hard negative *and* every other
title in the batch. `NO_DUPLICATES` batching avoids the same title appearing as a false
in-batch negative.

**Test leakage is removed.** About 29% of the test duplicate pairs also appear as duplicate
pairs in the HF train split. `finetune.py` drops every training pair that is a test duplicate
pair (1,021 pairs), so the fine-tuned model never sees a test answer.

The reported model was trained for one epoch on the full train split: **19,645 triplets**,
307 steps at batch size 64, learning rate 2e-5. That took 76 minutes on an 8-thread laptop
CPU (~13 s per step); a GPU does it in a few minutes. Options:

* quick CPU run: `python -m src.finetune --max-pairs 4000` (≈ 63 steps, ~15 min)
* full run on a free **Google Colab GPU**: upload the project, `pip install -r requirements.txt`,
  run `python -m src.finetune`, then download `models/minilm-finetuned/`

### 6. Analysis (`src/analysis.py`)
* metric comparison chart
* similarity distributions for duplicates vs non-duplicates per model, with mean gap,
  Cohen's d and Kolmogorov-Smirnov statistic (how well each model *separates* the classes)
* precision-recall curves and F1-vs-threshold curves
* MAP by inferred language, by query length, and by lexical overlap with the duplicate
* **paired Wilcoxon signed-rank tests** on per-query AP, with win/tie/loss counts
* **error analysis**: hardest false negatives / false positives with examples, error counts
  by category (FN with no shared token, FP with high lexical overlap), and the queries
  where embeddings beat TF-IDF the most (and vice versa)

### 7. Demo (`app.py`)
Type a question title (or pick a real test question), choose a model or compare all three
side by side, and see the top-k most similar existing questions with similarity scores.
Results above the model's validation threshold are flagged as likely duplicates. For test
questions, the true duplicate is marked so you can see whether it was found.

## Results (test split, 2,992 queries)

| model | MAP [95% CI] | MRR | P@1 | R@5 | nDCG@10 | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.362 [0.348, 0.375] | 0.376 | 0.237 | 0.475 | 0.421 | 0.173 | 0.103 |
| MiniLM (pretrained) | 0.508 [0.495, 0.522] | 0.524 | 0.368 | 0.680 | 0.581 | 0.240 | 0.162 |
| MiniLM (fine-tuned) | **0.524** [0.511, 0.538] | **0.539** | **0.378** | **0.709** | **0.599** | **0.252** | **0.172** |

What the analysis shows:
* MiniLM beats TF-IDF by +0.147 MAP: better on 1,736 queries, worse on 735, ties on 521.
  Wilcoxon signed-rank p ≈ 3e-94.
* Fine-tuning adds a further +0.016 MAP over pretrained MiniLM: better on 890 queries, worse
  on 633, ties on 1,469 (Wilcoxon p ≈ 9e-11). The gain is small but consistent, and it shows up
  in every word-overlap group. It is small because MiniLM was already pretrained on Stack
  Exchange duplicate titles.
* Score separation (Cohen's d) improves from 0.83 (TF-IDF) to 1.09 (MiniLM) and 1.17
  (fine-tuned); KS statistic from 0.29 to 0.46 and 0.49.
* The gap is largest when the duplicate shares few words with the query: Jaccard 0–0.2 gives
  MAP 0.13 for TF-IDF vs 0.29 for MiniLM and 0.31 fine-tuned. This is the paraphrase case
  embeddings exist for.
* TF-IDF fails on rare identifiers outside its vocabulary (e.g. "valgrind"). MiniLM
  sometimes misses duplicates that depend on a specific term, where lexical match wins.
* F1 values are low for both models because the task is very imbalanced (3.9% duplicates)
  and the negatives are hard. Ranking metrics are the main result.

## Caveats worth discussing in the report
* **Label noise:** 47 test pairs have a candidate title identical to the query, and 30 of
  those are labelled *non*-duplicate (`outputs/tables/eda_label_noise.csv`). They appear as
  the top "false positives" of every model.
* `all-MiniLM-L6-v2` was pre-trained on ~1B sentence pairs, **including Stack Exchange
  duplicate-question titles**. Part of its advantage may come from having seen similar
  (possibly overlapping) data. This is a known contamination issue for MTEB-style benchmarks.
* Only titles are used, so some duplicates are impossible to detect without the body.
* The language labels are inferred, not real tags.
* Hard negatives come from the same community, so the task is harder than random
  duplicate detection, and absolute scores are not comparable to papers that use random negatives.
