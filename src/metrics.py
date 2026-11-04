"""Evaluation metrics.

We evaluate the task in two complementary ways:

A) **Ranking (retrieval) view** - for each test question, rank its ~30
   candidates by similarity. Good models put the true duplicates on top.
     * AP  (average precision)  -> mean over queries = MAP
     * RR  (reciprocal rank of the first duplicate) -> MRR
     * P@1, Recall@k, nDCG@10

B) **Classification (pair) view** - "is this pair a duplicate?" decided by a
   similarity threshold. The threshold is tuned for F1 on the *validation*
   split and then applied unchanged to the test split.
     * precision, recall, F1, plus threshold-free ROC-AUC and PR-AUC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from . import config


# ------------------------------------------------------------- ranking view
def rank_labels(labels: np.ndarray, scores: np.ndarray, rng) -> np.ndarray:
    """Labels sorted by descending score, ties broken *randomly*.

    Positives are stored first in the dataset, so a stable sort would let a
    model that outputs many ties (e.g. TF-IDF score 0.0) look better than it is.
    """
    perm = rng.permutation(len(scores))
    order = perm[np.argsort(-scores[perm], kind="stable")]
    return labels[order]


def query_metrics(ranked: np.ndarray, ks=config.K_VALUES) -> dict:
    n_pos = ranked.sum()
    hits = np.flatnonzero(ranked)               # 0-based ranks of duplicates
    out = {}
    if n_pos == 0:
        return out
    precisions = np.arange(1, len(hits) + 1) / (hits + 1)
    out["AP"] = precisions.mean()
    out["RR"] = 1.0 / (hits[0] + 1)
    out["P@1"] = float(ranked[0])
    for k in ks:
        out[f"R@{k}"] = ranked[:k].sum() / n_pos
    k = 10
    gains = ranked[:k] / np.log2(np.arange(2, min(k, len(ranked)) + 2))
    ideal = np.ones(min(int(n_pos), k)) / np.log2(np.arange(2, min(int(n_pos), k) + 2))
    out["nDCG@10"] = gains.sum() / ideal.sum()
    return out


def per_query_metrics(scored: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """scored: qid, label, score -> one row of ranking metrics per query."""
    rng = np.random.default_rng(seed)
    rows = []
    for qid, g in scored.groupby("qid", sort=False):
        ranked = rank_labels(g["label"].to_numpy(), g["score"].to_numpy(), rng)
        m = query_metrics(ranked)
        if m:
            rows.append({"qid": qid, **m})
    return pd.DataFrame(rows)


def ranking_summary(per_query: pd.DataFrame) -> dict:
    cols = [c for c in per_query.columns if c != "qid"]
    out = per_query[cols].mean().to_dict()
    out["MAP"] = out.pop("AP")
    out["MRR"] = out.pop("RR")
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = config.SEED) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean (resampling queries)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


# ------------------------------------------------------- classification view
def best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold that maximises F1 (used on the validation split)."""
    p, r, thr = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "F1": f1_score(labels, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(labels, scores),
        "PR-AUC": average_precision_score(labels, scores),
    }
