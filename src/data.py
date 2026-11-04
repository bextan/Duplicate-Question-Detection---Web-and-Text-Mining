"""Loading the MTEB StackOverflowDupQuestions dataset into tidy DataFrames.

The Hugging Face repo stores the data in the (BEIR-style) *reranking* format,
split over four configs:

    queries     _id, text                      -> the new questions
    corpus      _id, text, title               -> candidate (existing) questions
    default     query-id, corpus-id, score     -> relevance labels (1 = duplicate)
    top_ranked  query-id, corpus-ids           -> candidate list for every query

Every query comes with ~30 candidates: one or more true duplicates and the
rest "hard" non-duplicates from the same community. We flatten all of this
into one *pairs* table:

    qid | query | cid | candidate | label

Notes
-----
* Only question **titles** are available (no bodies, no tags).
* The corpus ids leak the label ("apositive_..." / "negative_..."), and the
  positives are listed first. They must never be used as a feature, and ties
  in the ranking must not be broken by original order (see metrics.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _download_split(hf_split: str) -> pd.DataFrame:
    """Download one HF split ('train' or 'test') and join it into a pairs table."""
    from datasets import load_dataset  # imported lazily: slow import

    queries = load_dataset(config.HF_DATASET, "queries", split=hf_split).to_pandas()
    corpus = load_dataset(config.HF_DATASET, "corpus", split=hf_split).to_pandas()
    qrels = load_dataset(config.HF_DATASET, "default", split=hf_split).to_pandas()

    queries = queries.rename(columns={"_id": "qid", "text": "query"})
    corpus = corpus.rename(columns={"_id": "cid", "text": "candidate"})
    # 'title' is empty in this dataset - the title is already stored in 'text'.
    corpus = corpus[["cid", "candidate"]]
    qrels = qrels.rename(columns={"query-id": "qid", "corpus-id": "cid", "score": "label"})

    pairs = (qrels.merge(queries, on="qid", how="left")
                  .merge(corpus, on="cid", how="left"))
    pairs["label"] = pairs["label"].astype(int)
    pairs = pairs[["qid", "query", "cid", "candidate", "label"]]
    missing = pairs[["query", "candidate"]].isna().sum().sum()
    if missing:
        print(f"[data] warning: {missing} pairs with missing text dropped")
        pairs = pairs.dropna(subset=["query", "candidate"])
    return pairs.reset_index(drop=True)


def _load_hf_split(hf_split: str) -> pd.DataFrame:
    """Return the pairs table for a HF split, using a local parquet cache."""
    cache = config.DATA_DIR / f"{hf_split}_pairs.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    print(f"[data] downloading '{hf_split}' split from {config.HF_DATASET} ...")
    pairs = _download_split(hf_split)
    pairs.to_parquet(cache, index=False)
    print(f"[data] cached {len(pairs):,} pairs -> {cache}")
    return pairs


def val_query_ids() -> set[str]:
    """Deterministic sample of train queries reserved for validation."""
    train = _load_hf_split("train")
    qids = np.sort(train["qid"].unique())
    rng = np.random.default_rng(config.SEED)
    return set(rng.choice(qids, size=config.N_VAL_QUERIES, replace=False))


def load_pairs(split: str) -> pd.DataFrame:
    """Pairs table for 'train', 'val' or 'test'.

    'train' and 'val' are disjoint subsets (by query) of the HF train split.
    """
    if split == "test":
        return _load_hf_split("test")
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}")
    train = _load_hf_split("train")
    val_ids = val_query_ids()
    mask = train["qid"].isin(val_ids)
    return train[mask if split == "val" else ~mask].reset_index(drop=True)


def queries_of(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per query: qid, query text, #candidates, #duplicates."""
    return (pairs.groupby("qid", sort=False)
                 .agg(query=("query", "first"),
                      n_candidates=("cid", "size"),
                      n_duplicates=("label", "sum"))
                 .reset_index())


if __name__ == "__main__":
    # `python -m src.data` downloads and caches everything once.
    for s in ("train", "val", "test"):
        p = load_pairs(s)
        q = queries_of(p)
        print(f"{s:5s}: {len(q):6,} queries  {len(p):8,} pairs  "
              f"{p['label'].mean():.3%} duplicates")
