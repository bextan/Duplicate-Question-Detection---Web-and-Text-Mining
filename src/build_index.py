"""Build the search index used by the Streamlit demo.

Run:  python -m src.build_index

The searchable collection = all unique candidate titles of the test split
("existing questions"). The test *queries* are kept apart as example inputs,
together with their known duplicates, so the demo can show whether the
true duplicate is found.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import sparse

from . import config
from .data import load_pairs
from .models import available_models, get_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="subset of: tfidf minilm minilm-ft (default: all available)")
    args = ap.parse_args()
    test = load_pairs("test")
    texts = pd.DataFrame({"text": test["candidate"].drop_duplicates().to_numpy()})
    texts.to_parquet(config.INDEX_DIR / "texts.parquet", index=False)
    print(f"[index] {len(texts):,} unique existing questions")

    examples = (test[test["label"] == 1].groupby("qid")
                .agg(query=("query", "first"), duplicates=("candidate", list))
                .reset_index())
    examples.to_parquet(config.INDEX_DIR / "examples.parquet", index=False)

    for name in args.models or available_models():
        model = get_model(name)
        vecs = model.encode(texts["text"].tolist())
        if sparse.issparse(vecs):
            sparse.save_npz(config.INDEX_DIR / f"{name}.npz", vecs.tocsr())
        else:
            np.save(config.INDEX_DIR / f"{name}.npy", vecs)
        print(f"[index] {name}: {vecs.shape}")


if __name__ == "__main__":
    main()
