"""Score every (query, candidate) pair with each model and compute metrics.

Run:  python -m src.evaluate                    # all available models
      python -m src.evaluate --models tfidf     # just one
      python -m src.evaluate --force            # recompute cached scores

Steps per model:
  1. score the validation and test pairs (cached in outputs/scores/)
  2. ranking metrics per test query (MAP, MRR, P@1, R@k, nDCG@10)
  3. pick the F1-optimal threshold on validation, apply it on test
  4. write the comparison table outputs/tables/results_summary.{csv,md}
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config
from .data import load_pairs
from .metrics import (best_f1_threshold, bootstrap_ci, classification_metrics,
                      per_query_metrics, ranking_summary)
from .models import available_models, get_model, score_pairs


def get_scores(model_name: str, split: str, force: bool = False, model=None) -> pd.DataFrame:
    """qid, cid, label, score for one model on one split (cached)."""
    path = config.SCORE_DIR / f"{model_name}_{split}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    pairs = load_pairs(split)
    model = model or get_model(model_name)
    t0 = time.time()
    print(f"[eval] scoring {len(pairs):,} {split} pairs with {model_name} ...")
    scored = pairs[["qid", "cid", "label"]].copy()
    scored["score"] = score_pairs(model, pairs)
    print(f"[eval]   done in {time.time() - t0:.1f}s")
    scored.to_parquet(path, index=False)
    return scored


def evaluate_model(name: str, force: bool = False) -> dict:
    model = None
    if force or not all((config.SCORE_DIR / f"{name}_{s}.parquet").exists()
                        for s in ("val", "test")):
        model = get_model(name)
    val = get_scores(name, "val", force, model)
    test = get_scores(name, "test", force, model)

    pq = per_query_metrics(test)
    pq.to_csv(config.TABLE_DIR / f"per_query_{name}.csv", index=False)
    rank = ranking_summary(pq)
    map_lo, map_hi = bootstrap_ci(pq["AP"].to_numpy())
    mrr_lo, mrr_hi = bootstrap_ci(pq["RR"].to_numpy())

    thr = best_f1_threshold(val["label"].to_numpy(), val["score"].to_numpy())
    cls = classification_metrics(test["label"].to_numpy(), test["score"].to_numpy(), thr)
    val_map = ranking_summary(per_query_metrics(val))["MAP"]

    return {"model": config.MODEL_LABELS[name], "key": name, **rank,
            "MAP 95% CI": f"[{map_lo:.4f}, {map_hi:.4f}]",
            "MRR 95% CI": f"[{mrr_lo:.4f}, {mrr_hi:.4f}]",
            "val MAP": val_map, **cls}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="subset of: tfidf minilm minilm-ft (default: all available)")
    ap.add_argument("--force", action="store_true", help="recompute cached scores")
    args = ap.parse_args()
    names = args.models or available_models()

    rows = [evaluate_model(n, args.force) for n in names]

    # merge with previously evaluated models so the table is always complete
    summary_path = config.TABLE_DIR / "results_summary.csv"
    summary = pd.DataFrame(rows)
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        summary = pd.concat([old[~old["key"].isin(names)], summary])
    order = {k: i for i, k in enumerate(config.MODEL_LABELS)}
    summary = summary.sort_values("key", key=lambda s: s.map(order)).reset_index(drop=True)
    summary.to_csv(summary_path, index=False)

    show = ["model", "MAP", "MAP 95% CI", "MRR", "P@1", "R@5", "nDCG@10",
            "precision", "recall", "F1", "ROC-AUC", "PR-AUC", "threshold"]
    md = summary[show].to_markdown(index=False, floatfmt=".4f")
    (config.TABLE_DIR / "results_summary.md").write_text(md, encoding="utf-8")

    # thresholds are reused by the Streamlit demo ("likely duplicate" badge)
    thresholds = dict(zip(summary["key"], summary["threshold"]))
    (config.TABLE_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print("\n" + md)


if __name__ == "__main__":
    main()
