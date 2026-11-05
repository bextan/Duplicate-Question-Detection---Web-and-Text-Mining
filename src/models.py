"""The three similarity models behind one common interface.

Every model turns a list of titles into L2-normalised vectors with
`encode(texts)`. With normalised vectors, cosine similarity is a plain dot
product, so scoring a (query, candidate) pair or searching a whole corpus
works the same way for all models.

  * TfidfModel      sparse bag of uni+bi-grams, IDF learned on the train split
  * EmbeddingModel  dense sentence embeddings from a sentence-transformers model
                    (pretrained all-MiniLM-L6-v2, or our fine-tuned copy)
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .preprocess import clean_text, tokenize


class TfidfModel:
    name = "tfidf"
    path = config.MODEL_DIR / "tfidf.pkl"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,      # our programming-aware tokenizer
            lowercase=False,         # tokenize() already lowercases
            token_pattern=None,
            ngram_range=(1, 2),      # bigrams capture "null pointer", "list comprehension"
            min_df=2,                # drop typos / ids seen only once
            sublinear_tf=True,       # 1 + log(tf)
            norm="l2",
        )

    def fit(self, texts) -> "TfidfModel":
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts, show_progress: bool = False) -> sparse.csr_matrix:
        return self.vectorizer.transform(list(texts))

    def save(self) -> None:
        with open(self.path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    @classmethod
    def load_or_fit(cls) -> "TfidfModel":
        m = cls()
        if cls.path.exists():
            with open(cls.path, "rb") as f:
                m.vectorizer = pickle.load(f)
            return m
        from .data import load_pairs  # fit only on the training split (no test leakage)
        train = load_pairs("train")
        texts = pd.concat([train["query"], train["candidate"]]).drop_duplicates()
        print(f"[tfidf] fitting on {len(texts):,} unique train titles ...")
        m.fit(texts).save()
        print(f"[tfidf] vocabulary size: {len(m.vectorizer.vocabulary_):,}")
        return m


class EmbeddingModel:
    def __init__(self, name: str, model_name_or_path: str, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer  # slow import
        self.name = name
        self.model = SentenceTransformer(str(model_name_or_path))
        self.batch_size = batch_size

    def encode(self, texts, show_progress: bool = True) -> np.ndarray:
        texts = [clean_text(t) for t in texts]
        return self.model.encode(texts, batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=show_progress).astype(np.float32)


def get_model(name: str):
    if name == "tfidf":
        return TfidfModel.load_or_fit()
    if name == "minilm":
        return EmbeddingModel(name, config.PRETRAINED_MODEL)
    if name == "minilm-ft":
        if not config.FINETUNED_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Fine-tuned model not found - run `python -m src.finetune` first.")
        return EmbeddingModel(name, config.FINETUNED_MODEL_PATH)
    raise ValueError(f"unknown model {name!r}")


def available_models() -> list[str]:
    names = ["tfidf", "minilm"]
    if config.FINETUNED_MODEL_PATH.exists():
        names.append("minilm-ft")
    return names


def score_pairs(model, pairs: pd.DataFrame) -> np.ndarray:
    """Cosine similarity for every (query, candidate) row of a pairs table.

    Titles repeat a lot (every query appears ~30 times, popular candidates
    appear under many queries), so we encode each unique title only once.
    """
    uniq = pd.unique(pd.concat([pairs["query"], pairs["candidate"]], ignore_index=True))
    index = {t: i for i, t in enumerate(uniq)}
    vecs = model.encode(uniq)
    qi = pairs["query"].map(index).to_numpy()
    ci = pairs["candidate"].map(index).to_numpy()
    if sparse.issparse(vecs):
        return np.asarray(vecs[qi].multiply(vecs[ci]).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", vecs[qi], vecs[ci])
