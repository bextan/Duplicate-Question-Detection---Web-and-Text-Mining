"""Statistics & analytics on top of the evaluation results.

Run (after `python -m src.evaluate`):  python -m src.analysis

Figures (outputs/figures) and tables (outputs/tables):
  1. metric comparison chart across models
  2. similarity score distributions, duplicates vs non-duplicates, with
     separation statistics (mean gap, Cohen's d, KS statistic)
  3. precision-recall curves and F1-vs-threshold curves
  4. MAP broken down by inferred language, by query length and by lexical
     overlap between the query and its duplicate
  5. paired significance tests between models (Wilcoxon signed-rank on AP)
  6. error analysis with concrete examples (false negatives, false positives,
     queries where one model beats the other)
Everything is collected in outputs/tables/analysis_report.md.
"""
from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import precision_recall_curve

from . import config
from .data import load_pairs
from .eda import add_overlap, query_languages
from .plotting import save


# ------------------------------------------------------------------ loading
def load_results():
    summary = pd.read_csv(config.TABLE_DIR / "results_summary.csv")
    models = [m for m in config.MODEL_LABELS if m in set(summary["key"])]
    pairs = add_overlap(load_pairs("test"))
    for m in models:
        s = pd.read_parquet(config.SCORE_DIR / f"{m}_test.parquet")
        pairs[f"score_{m}"] = pairs[["qid", "cid"]].merge(s, on=["qid", "cid"], how="left")["score"].values
        # rank inside the query's candidate list (ties -> worst rank, pessimistic)
        pairs[f"rank_{m}"] = (pairs.groupby("qid")[f"score_{m}"]
                                   .rank(ascending=False, method="max").astype(int))
    per_query = {m: pd.read_csv(config.TABLE_DIR / f"per_query_{m}.csv") for m in models}
    thresholds = dict(zip(summary["key"], summary["threshold"]))
    return summary, models, pairs, per_query, thresholds


def L(m):  # display label
    return config.MODEL_LABELS[m]


# ------------------------------------------------------- 1. metric overview
def metric_comparison(summary: pd.DataFrame, models) -> None:
    metrics = ["MAP", "MRR", "P@1", "R@5", "nDCG@10", "F1"]
    x = np.arange(len(metrics))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(models):
        row = summary.set_index("key").loc[m]
        vals = [row[k] for k in metrics]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width - 0.03, color=config.MODEL_COLORS[m], label=L(m))
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                    color=config.MUTED_COLOR)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (test split)")
    ax.set_title("Model comparison on the test split")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncols=len(models))
    save(fig, "results_metric_comparison")


# --------------------------------------------------- 2. score distributions
def cohens_d(a, b):
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled


def score_distributions(pairs, models, thresholds) -> pd.DataFrame:
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, m in zip(axes, models):
        s = pairs[f"score_{m}"]
        dup, non = s[pairs["label"] == 1], s[pairs["label"] == 0]
        bins = np.linspace(min(s.min(), 0), 1, 41)
        for vals, lab, name in ((non, 0, "non-duplicate"), (dup, 1, "duplicate")):
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.12,
                    color=config.LABEL_COLORS[lab])
            ax.hist(vals, bins=bins, density=True, histtype="step", linewidth=2,
                    color=config.LABEL_COLORS[lab], label=name)
        thr = thresholds[m]
        ax.axvline(thr, color=config.TEXT_COLOR, linestyle="--", linewidth=1)
        ax.text(thr, ax.get_ylim()[1] * 0.95, f" threshold {thr:.2f}", fontsize=8,
                color=config.MUTED_COLOR, va="top")
        ax.set_title(L(m))
        ax.set_xlabel("cosine similarity")
        ax.set_ylabel("density")
        ks = stats.ks_2samp(dup, non)
        rows.append({"model": L(m),
                     "mean sim (duplicates)": dup.mean(), "mean sim (non-dup)": non.mean(),
                     "median sim (duplicates)": dup.median(), "median sim (non-dup)": non.median(),
                     "mean gap": dup.mean() - non.mean(), "Cohen's d": cohens_d(dup, non),
                     "KS statistic": ks.statistic})
    fig.suptitle("Similarity score distributions: duplicates vs non-duplicates",
                 x=0.01, ha="left", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper right", ncols=2,
               bbox_to_anchor=(1.0, 1.0))
    save(fig, "results_score_distributions")
    tab = pd.DataFrame(rows).round(4)
    tab.to_csv(config.TABLE_DIR / "score_separation.csv", index=False)
    return tab


# ------------------------------------------------- 3. PR & threshold curves
def pr_and_threshold_curves(pairs, models, thresholds) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    base = pairs["label"].mean()
    for m in models:
        p, r, thr = precision_recall_curve(pairs["label"], pairs[f"score_{m}"])
        ax1.plot(r, p, color=config.MODEL_COLORS[m], label=L(m))
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        ax2.plot(thr, f1[:-1], color=config.MODEL_COLORS[m], label=L(m))
        t = thresholds[m]
        i = np.searchsorted(thr, t).clip(max=len(thr) - 1)
        ax2.plot(t, f1[i], "o", color=config.MODEL_COLORS[m], markersize=7,
                 markeredgecolor=config.SURFACE, markeredgewidth=2)
    ax1.axhline(base, color=config.MUTED_COLOR, linestyle=":", linewidth=1)
    ax1.text(0.5, base - 0.035, f"random classifier = duplicate rate ({base:.3f})",
             ha="center", fontsize=8, color=config.MUTED_COLOR)
    ax1.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    ax1.set_title("Precision-recall curve (test pairs)")
    ax1.legend()
    ax2.set(xlabel="similarity threshold", ylabel="F1", ylim=(0, None))
    ax2.set_title("F1 vs threshold (dot = threshold chosen on validation)")
    ax2.legend()
    save(fig, "results_pr_threshold_curves")


# --------------------------------------------------------- 4. breakdowns
def _per_query_features(pairs: pd.DataFrame) -> pd.DataFrame:
    q = pairs.groupby("qid").agg(query=("query", "first")).reset_index()
    q["words"] = q["query"].str.split().str.len()
    # lexical overlap between the query and its *most* similar true duplicate
    q = q.merge(pairs[pairs["label"] == 1].groupby("qid")["jaccard"].max()
                .rename("dup_jaccard").reset_index(), on="qid", how="left")
    q["language"] = q["qid"].map(query_languages("test")).fillna("unknown")
    return q


def breakdowns(pairs, models, per_query) -> dict[str, pd.DataFrame]:
    q = _per_query_features(pairs)
    for m in models:
        q = q.merge(per_query[m][["qid", "AP"]].rename(columns={"AP": m}), on="qid")
    q["length bin"] = pd.cut(q["words"], [0, 5, 8, 11, 100],
                             labels=["1-5 words", "6-8", "9-11", "12+"])
    q["overlap bin"] = pd.cut(q["dup_jaccard"], [-0.01, 0, 0.2, 0.4, 1.0],
                              labels=["0 (no shared token)", "0-0.2", "0.2-0.4", ">0.4"])

    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes, ["language", "length bin", "overlap bin"],
                              ["MAP by inferred language", "MAP by query length",
                               "MAP by query-duplicate lexical overlap"]):
        tab = q.groupby(col, observed=True)[models].mean()
        tab.insert(0, "queries", q.groupby(col, observed=True).size())
        out[col] = tab.round(4)
        tab = tab[tab["queries"] >= 30]      # tiny groups (e.g. 4 "unknown") are noise
        x = np.arange(len(tab))
        width = 0.8 / len(models)
        for i, m in enumerate(models):
            ax.bar(x - 0.4 + width * (i + 0.5), tab[m], width=width - 0.03,
                   color=config.MODEL_COLORS[m], label=L(m))
        ax.set_xticks(x, [f"{i}\n(n={n})" for i, n in zip(tab.index, tab["queries"])],
                      fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("MAP")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "results_breakdowns")
    for col, tab in out.items():
        tab.rename(columns=config.MODEL_LABELS).to_csv(
            config.TABLE_DIR / f"breakdown_{col.split()[0]}.csv")
    return out


# --------------------------------------------- 5. paired significance tests
def significance(per_query, models) -> pd.DataFrame:
    rows = []
    for a, b in combinations(models, 2):
        m = per_query[a][["qid", "AP"]].merge(per_query[b][["qid", "AP"]], on="qid",
                                               suffixes=("_a", "_b"))
        diff = m["AP_b"] - m["AP_a"]
        w = stats.wilcoxon(m["AP_a"], m["AP_b"], zero_method="wilcox")
        rows.append({"A": L(a), "B": L(b), "mean AP diff (B-A)": diff.mean(),
                     "B wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                     "A wins": int((diff < 0).sum()), "Wilcoxon p-value": w.pvalue})
    tab = pd.DataFrame(rows)
    tab.to_csv(config.TABLE_DIR / "significance_tests.csv", index=False)
    return tab


# ----------------------------------------------------- 6. error analysis
def error_analysis(pairs, models, per_query, thresholds, n: int = 10) -> str:
    best = max(models, key=lambda m: per_query[m]["AP"].mean())
    s, thr = f"score_{best}", thresholds[best]
    cols = ["query", "candidate", s, f"rank_{best}", "jaccard"]
    md = [f"Best model by MAP: **{L(best)}** (threshold {thr:.3f}).\n"]

    # error counts per model with a simple, interpretable categorisation
    rows = []
    for m in models:
        pred = pairs[f"score_{m}"] >= thresholds[m]
        fn = pairs[(pairs["label"] == 1) & ~pred]
        fp = pairs[(pairs["label"] == 0) & pred]
        rows.append({"model": L(m), "false negatives": len(fn),
                     "FN with no shared token": f"{(fn['jaccard'] == 0).mean():.1%}",
                     "false positives": len(fp),
                     "FP with Jaccard >= 0.4": f"{(fp['jaccard'] >= 0.4).mean():.1%}",
                     "queries whose duplicate is not top-1": int(
                         (pairs[pairs['label'] == 1].groupby('qid')[f'rank_{m}'].min() > 1).sum())})
    err = pd.DataFrame(rows)
    err.to_csv(config.TABLE_DIR / "error_counts.csv", index=False)
    md += ["### Error counts\n", err.to_markdown(index=False), ""]

    fn = pairs[(pairs["label"] == 1)].nsmallest(n, s)[cols]
    fp = pairs[(pairs["label"] == 0)].nlargest(n, s)[cols]
    fn.to_csv(config.TABLE_DIR / "errors_false_negatives.csv", index=False)
    fp.to_csv(config.TABLE_DIR / "errors_false_positives.csv", index=False)
    md += [f"### Hardest false negatives ({L(best)}): true duplicates with the lowest similarity\n",
           fn.to_markdown(index=False, floatfmt=".3f"), "",
           f"### Hardest false positives ({L(best)}): non-duplicates with the highest similarity\n",
           fp.to_markdown(index=False, floatfmt=".3f"), ""]

    # where do the models disagree? compare the rank of the best duplicate
    if "tfidf" in models and len(models) > 1:
        other = best if best != "tfidf" else models[1]
        dup = pairs[pairs["label"] == 1]
        first = dup.loc[dup.groupby("qid")[f"rank_{other}"].idxmin(),
                        ["qid", "query", "candidate", "jaccard",
                         "rank_tfidf", f"rank_{other}"]]
        first["rank gain"] = first["rank_tfidf"] - first[f"rank_{other}"]
        wins = first.nlargest(n, "rank gain").drop(columns="qid")
        losses = first.nsmallest(n, "rank gain").drop(columns="qid")
        wins.to_csv(config.TABLE_DIR / f"errors_{other}_beats_tfidf.csv", index=False)
        losses.to_csv(config.TABLE_DIR / f"errors_tfidf_beats_{other}.csv", index=False)
        md += [f"### {L(other)} beats TF-IDF (rank of the duplicate, lower is better)\n",
               wins.to_markdown(index=False, floatfmt=".3f"), "",
               f"### TF-IDF beats {L(other)}\n",
               losses.to_markdown(index=False, floatfmt=".3f"), ""]
    return "\n".join(md)


def main() -> None:
    summary, models, pairs, per_query, thresholds = load_results()
    print(f"[analysis] models: {models}")
    metric_comparison(summary, models)
    sep = score_distributions(pairs, models, thresholds)
    pr_and_threshold_curves(pairs, models, thresholds)
    bd = breakdowns(pairs, models, per_query)
    sig = significance(per_query, models) if len(models) > 1 else None
    err = error_analysis(pairs, models, per_query, thresholds)

    md = ["# Results & analysis\n",
          "## Model comparison (test split)\n",
          (config.TABLE_DIR / "results_summary.md").read_text(encoding="utf-8"), "",
          "![](../figures/results_metric_comparison.png)\n",
          "## Score separation: duplicates vs non-duplicates\n",
          sep.to_markdown(index=False, floatfmt=".3f"), "",
          "![](../figures/results_score_distributions.png)\n",
          "![](../figures/results_pr_threshold_curves.png)\n",
          "## Breakdowns (MAP)\n"]
    for col, tab in bd.items():
        tab = tab.assign(queries=tab["queries"].astype(str))   # keep counts as integers
        md += [f"### By {col}\n", tab.rename(columns=config.MODEL_LABELS)
               .to_markdown(floatfmt=".3f"), ""]
    md += ["![](../figures/results_breakdowns.png)\n"]
    if sig is not None:
        md += ["## Paired significance tests (per-query AP)\n",
               sig.to_markdown(index=False, floatfmt=".4g"), ""]
    md += ["## Error analysis\n", err]
    (config.TABLE_DIR / "analysis_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[analysis] report -> {config.TABLE_DIR / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
