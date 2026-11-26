"""Exploratory data analysis.

Run:  python -m src.eda

Produces (outputs/tables, outputs/figures):
  * dataset overview table (queries, pairs, duplicate rate, candidates/query)
  * duplicates-per-query distribution
  * title length distributions (queries vs candidates, duplicates vs not)
  * inferred language (tag) counts
  * vocabulary statistics: size, OOV rate test-vs-train, top tokens, Zipf plot,
    top tokens per language
  * lexical overlap (Jaccard) of duplicate vs non-duplicate pairs - this tells
    us how far a purely lexical model like TF-IDF can get.
"""
from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data import load_pairs, queries_of
from .plotting import save
from .preprocess import infer_query_languages, tokenize


# ------------------------------------------------------------------ helpers
def query_languages(split: str) -> pd.Series:
    """Inferred language per query (cached, it takes a few seconds)."""
    cache = config.DATA_DIR / f"{split}_languages.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0)["language"]
    langs = infer_query_languages(load_pairs(split))
    langs.to_csv(cache, index_label="qid")
    return langs


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def add_overlap(pairs: pd.DataFrame) -> pd.DataFrame:
    """Add token-set Jaccard overlap between query and candidate."""
    tok_cache: dict[str, set] = {}

    def toks(t):
        if t not in tok_cache:
            tok_cache[t] = set(tokenize(t))
        return tok_cache[t]

    pairs = pairs.copy()
    pairs["jaccard"] = [jaccard(toks(q), toks(c))
                        for q, c in zip(pairs["query"], pairs["candidate"])]
    return pairs


def _hist_by_label(ax, values: pd.Series, labels: pd.Series, bins, xlabel):
    # outlined step histograms: overlapping filled bars would blend into a third colour
    for lab, name in ((0, "non-duplicate"), (1, "duplicate")):
        ax.hist(values[labels == lab], bins=bins, density=True, histtype="stepfilled",
                alpha=0.12, color=config.LABEL_COLORS[lab])
        ax.hist(values[labels == lab], bins=bins, density=True, histtype="step",
                linewidth=2, color=config.LABEL_COLORS[lab], label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend()


# ------------------------------------------------------------------ sections
def overview(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, p in splits.items():
        q = queries_of(p)
        rows.append({
            "split": name,
            "queries": len(q),
            "pairs": len(p),
            "unique candidate titles": p["candidate"].nunique(),
            "duplicate pairs": int(p["label"].sum()),
            "duplicate rate": round(p["label"].mean(), 4),
            "candidates / query (mean)": round(q["n_candidates"].mean(), 2),
            "duplicates / query (mean)": round(q["n_duplicates"].mean(), 2),
            "duplicates / query (max)": int(q["n_duplicates"].max()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLE_DIR / "eda_overview.csv", index=False)
    return df


def duplicates_per_query(test: pd.DataFrame) -> None:
    q = queries_of(test)
    counts = q["n_duplicates"].clip(upper=5).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar([str(i) if i < 5 else "5+" for i in counts.index], counts.values,
           color=config.MODEL_COLORS["tfidf"], width=0.6)
    for x, v in enumerate(counts.values):
        ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=9,
                color=config.MUTED_COLOR)
    ax.set_title("Duplicates per test question")
    ax.set_xlabel("number of true duplicates among the candidates")
    ax.set_ylabel("questions")
    ax.grid(axis="x", visible=False)
    save(fig, "eda_duplicates_per_query")


def lengths(test: pd.DataFrame) -> pd.DataFrame:
    test = test.copy()
    test["cand_words"] = test["candidate"].str.split().str.len()
    q = queries_of(test)
    q["words"] = q["query"].str.split().str.len()
    q["chars"] = q["query"].str.len()
    test["cand_chars"] = test["candidate"].str.len()

    stats = pd.DataFrame({
        "query (words)": q["words"].describe(),
        "candidate (words)": test["cand_words"].describe(),
        "query (chars)": q["chars"].describe(),
        "candidate (chars)": test["cand_chars"].describe(),
    }).round(2)
    stats.to_csv(config.TABLE_DIR / "eda_lengths.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = np.arange(0, 31, 1)
    ax = axes[0]
    for vals, color, name in (
            (q["words"], config.MODEL_COLORS["tfidf"], "queries"),
            (test.drop_duplicates("candidate")["cand_words"], config.MODEL_COLORS["minilm"],
             "candidates")):
        ax.hist(vals.clip(upper=30), bins=bins, density=True, histtype="step",
                linewidth=2, color=color, label=name)
    ax.set_title("Title length (words)")
    ax.set_xlabel("words per title (30 = 30+)")
    ax.set_ylabel("density")
    ax.legend()
    _hist_by_label(axes[1], test["cand_words"].clip(upper=30), test["label"], bins,
                   "candidate words")
    axes[1].set_title("Candidate length: duplicates vs non-duplicates")
    save(fig, "eda_length_distributions")
    return stats


def languages(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tab = pd.DataFrame({name: query_languages(name).value_counts()
                        for name in splits}).fillna(0).astype(int)
    tab = tab.reindex([l for l in ("java", "javascript", "python", "unknown") if l in tab.index])
    tab.to_csv(config.TABLE_DIR / "eda_languages.csv", index_label="language")

    fig, ax = plt.subplots(figsize=(6, 3.4))
    share = tab / tab.sum()
    width = 0.8 / len(tab.columns)
    split_colors = [config.MODEL_COLORS["tfidf"], config.MODEL_COLORS["minilm"],
                    config.MODEL_COLORS["minilm-ft"]]
    for i, col in enumerate(tab.columns):
        ax.bar(np.arange(len(tab)) + i * width - 0.4 + width / 2, share[col],
               width=width - 0.02, color=split_colors[i], label=col)
    ax.set_xticks(range(len(tab)), tab.index)
    ax.set_ylabel("share of questions")
    ax.set_title("Inferred language (tag) per split")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, "eda_languages")
    return tab


def vocabulary(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    counters = {}
    for name, p in splits.items():
        texts = pd.concat([p["query"].drop_duplicates(), p["candidate"].drop_duplicates()])
        c = Counter()
        for t in texts:
            c.update(tokenize(t))
        counters[name] = c

    train_vocab = set(counters["train"])
    rows = []
    for name, c in counters.items():
        n_tok = sum(c.values())
        row = {"split": name, "tokens": n_tok, "vocabulary size": len(c),
               "type/token ratio": round(len(c) / n_tok, 4),
               "hapax legomena (freq=1)": sum(1 for v in c.values() if v == 1)}
        if name != "train":
            oov = sum(v for w, v in c.items() if w not in train_vocab)
            row["OOV rate vs train (tokens)"] = round(oov / n_tok, 4)
        rows.append(row)
    vocab = pd.DataFrame(rows)
    vocab.to_csv(config.TABLE_DIR / "eda_vocabulary.csv", index=False)

    # top tokens + Zipf
    top = counters["test"].most_common(25)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    words, freqs = zip(*top[::-1])
    ax.barh(words, freqs, color=config.MODEL_COLORS["tfidf"], height=0.65)
    ax.set_title("Top 25 tokens (test, stop words removed)")
    ax.set_xlabel("frequency")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax = axes[1]
    freqs_sorted = np.array(sorted(counters["test"].values(), reverse=True))
    ranks = np.arange(1, len(freqs_sorted) + 1)
    ax.loglog(ranks, freqs_sorted, color=config.MODEL_COLORS["tfidf"])
    ax.loglog(ranks, freqs_sorted[0] / ranks, color=config.MUTED_COLOR,
              linestyle="--", linewidth=1)
    ax.text(ranks[len(ranks) // 50], freqs_sorted[0] / ranks[len(ranks) // 50] * 1.5,
            "ideal Zipf (1/rank)", color=config.MUTED_COLOR, fontsize=8)
    ax.set_title("Zipf plot (test vocabulary)")
    ax.set_xlabel("rank (log)")
    ax.set_ylabel("frequency (log)")
    save(fig, "eda_vocabulary")

    # top tokens per language (ignoring the language keyword itself)
    langs = query_languages("test")
    test = splits["test"]
    rows = {}
    for lang in ("java", "javascript", "python"):
        qids = set(langs[langs == lang].index)
        c = Counter()
        for t in test.loc[test["qid"].isin(qids), "query"].drop_duplicates():
            c.update(tokenize(t))
        rows[lang] = [f"{w} ({n})" for w, n in c.most_common(15)]
    pd.DataFrame(rows).to_csv(config.TABLE_DIR / "eda_top_tokens_by_language.csv",
                              index_label="rank")
    return vocab


def lexical_overlap(test: pd.DataFrame) -> pd.DataFrame:
    test = add_overlap(test)
    stats = test.groupby("label")["jaccard"].describe().round(3)
    stats.index = stats.index.map({0: "non-duplicate", 1: "duplicate"})
    stats["share with zero overlap"] = (test.groupby("label")["jaccard"]
                                        .apply(lambda s: round((s == 0).mean(), 3))
                                        .values)
    stats.to_csv(config.TABLE_DIR / "eda_lexical_overlap.csv")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    _hist_by_label(ax, test["jaccard"], test["label"], np.linspace(0, 1, 26),
                   "Jaccard overlap of title tokens")
    ax.set_title("Lexical overlap: duplicates vs non-duplicates")
    save(fig, "eda_lexical_overlap")
    return stats


def label_noise(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Data-quality check: candidates whose title is identical to the query.

    Such pairs should be duplicates, yet many are labelled non-duplicate
    (re-posts or label noise). Every model gives them similarity ~1.0, so they
    show up as 'false positives' that are really annotation errors.
    """
    rows = []
    for name, p in splits.items():
        norm = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
        same = norm(p["query"]) == norm(p["candidate"])
        rows.append({"split": name, "identical-title pairs": int(same.sum()),
                     "labelled duplicate": int(p.loc[same, "label"].sum()),
                     "labelled NON-duplicate": int((same & (p["label"] == 0)).sum()),
                     "queries affected": p.loc[same, "qid"].nunique()})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "eda_label_noise.csv", index=False)
    return tab


def main() -> None:
    print("[eda] loading data ...")
    splits = {"train": load_pairs("train"), "val": load_pairs("val"),
              "test": load_pairs("test")}
    sections = [
        ("Dataset overview", overview(splits).to_markdown(index=False)),
        ("Title lengths (test)", lengths(splits["test"]).to_markdown()),
        ("Inferred language per split", languages(splits).to_markdown()),
        ("Vocabulary", vocabulary(splits).to_markdown(index=False)),
        ("Lexical overlap (test)", lexical_overlap(splits["test"]).to_markdown()),
        ("Data quality: candidates with a title identical to the query",
         label_noise(splits).to_markdown(index=False)),
    ]
    duplicates_per_query(splits["test"])
    md = "# Exploratory statistics\n\n" + "\n\n".join(
        f"## {title}\n\n{table}" for title, table in sections)
    (config.TABLE_DIR / "eda_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
