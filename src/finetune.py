"""Fine-tune all-MiniLM-L6-v2 on the training duplicate pairs.

Run:  python -m src.finetune                     # full training split, 1 epoch
      python -m src.finetune --max-pairs 3000    # quick run on CPU

Training data: triplets (anchor = new question, positive = its duplicate,
negative = one of its labelled non-duplicates). The negatives in this dataset
are *hard* negatives (same community, similar topic), which is exactly what
the model needs to learn to separate.

Loss: MultipleNegativesRankingLoss. For each anchor, the model must give its
positive a higher similarity than (a) its own hard negative and (b) every
other positive/negative in the batch ("in-batch negatives"). This is the
standard contrastive objective for retrieval and is how all-MiniLM-L6-v2 was
trained originally, so we continue with the same objective on our domain.

The validation queries (data.py) are excluded, so the threshold-tuning split
never leaks into training. Training pairs that are also labelled duplicate
pairs in the test split are removed too (see test_duplicate_pairs).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .data import load_pairs
from .preprocess import clean_text


def _norm(s: pd.Series) -> pd.Series:
    return s.map(clean_text).str.lower().str.strip()


def test_duplicate_pairs() -> set[tuple[str, str]]:
    """(query, duplicate) title pairs labelled duplicate in the test split, both orders.

    About 29% of the test duplicate pairs also occur as duplicate pairs in the
    HF train split. Training on them would let the fine-tuned model memorise
    test answers, so they are removed from the training triplets.
    """
    test = load_pairs("test")
    pos = test[test["label"] == 1]
    pairs = set(zip(_norm(pos["query"]), _norm(pos["candidate"])))
    return pairs | {(b, a) for a, b in pairs}


def build_triplets(pairs: pd.DataFrame, max_pairs: int | None, seed: int,
                   exclude: set[tuple[str, str]] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = pairs[pairs["label"] == 1][["qid", "query", "candidate"]]
    negs = pairs[pairs["label"] == 0].groupby("qid")["candidate"].apply(list)
    pos = pos[pos["qid"].isin(negs.index)]
    if exclude:
        keys = list(zip(_norm(pos["query"]), _norm(pos["candidate"])))
        keep = np.array([k not in exclude for k in keys])
        print(f"[finetune] removed {(~keep).sum():,} training pairs that are test duplicate pairs")
        pos = pos[keep]
    triplets = pd.DataFrame({
        "anchor": pos["query"].map(clean_text).values,
        "positive": pos["candidate"].map(clean_text).values,
        "negative": [clean_text(rng.choice(negs[q])) for q in pos["qid"]],
    })
    triplets = triplets.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if max_pairs:
        triplets = triplets.head(max_pairs)
    return triplets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="use only N training triplets (for a quick CPU run)")
    ap.add_argument("--output", default=str(config.FINETUNED_MODEL_PATH),
                    help="where to save the model (src.evaluate expects the default)")
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers

    triplets = build_triplets(load_pairs("train"), args.max_pairs, config.SEED,
                              exclude=test_duplicate_pairs())
    print(f"[finetune] {len(triplets):,} training triplets, e.g.\n{triplets.head(3).to_string()}")

    model = SentenceTransformer(config.PRETRAINED_MODEL)
    loss = losses.MultipleNegativesRankingLoss(model)
    train_args = SentenceTransformerTrainingArguments(
        output_dir=str(config.MODEL_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        # the same title can be the positive of several anchors; a duplicate
        # inside a batch would be a false "in-batch negative", so avoid it
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        seed=config.SEED,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=train_args,
        train_dataset=Dataset.from_pandas(triplets), loss=loss)
    trainer.train()

    model.save(args.output)
    print(f"[finetune] saved -> {args.output}")
    print("Next: python -m src.evaluate --models minilm-ft && python -m src.analysis")


if __name__ == "__main__":
    main()
