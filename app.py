"""Streamlit demo: type a question, see the most similar existing questions.

Run:  streamlit run app.py
(needs `python -m src.build_index` first)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse

from src import config
from src.models import get_model

st.set_page_config(page_title="SO Duplicate Finder", page_icon="🔎", layout="wide")


# ------------------------------------------------------------ cached loading
@st.cache_resource(show_spinner="Loading search index ...")
def load_index():
    texts = pd.read_parquet(config.INDEX_DIR / "texts.parquet")["text"].to_numpy()
    examples = pd.read_parquet(config.INDEX_DIR / "examples.parquet")
    vectors = {}
    for name in config.MODEL_LABELS:
        npy, npz = config.INDEX_DIR / f"{name}.npy", config.INDEX_DIR / f"{name}.npz"
        if npy.exists():
            vectors[name] = np.load(npy)
        elif npz.exists():
            vectors[name] = sparse.load_npz(npz)
    thr_path = config.TABLE_DIR / "thresholds.json"
    thresholds = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    return texts, examples, vectors, thresholds


@st.cache_resource(show_spinner="Loading model ...")
def load_model(name: str):
    return get_model(name)


def search(name: str, query: str, k: int) -> pd.DataFrame:
    q = load_model(name).encode([query], show_progress=False)
    scores = VECTORS[name] @ q.T
    scores = scores.toarray().ravel() if sparse.issparse(scores) else np.asarray(scores).ravel()
    top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
    top = top[np.argsort(-scores[top])]
    return pd.DataFrame({"rank": np.arange(1, len(top) + 1),
                         "question": TEXTS[top], "similarity": scores[top]})


if not (config.INDEX_DIR / "texts.parquet").exists():
    st.error("Search index not found. Run `python -m src.build_index` first.")
    st.stop()
TEXTS, EXAMPLES, VECTORS, THRESHOLDS = load_index()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Settings")
model_names = list(VECTORS)
compare = st.sidebar.toggle("Compare all models side by side", value=False)
chosen = model_names if compare else [st.sidebar.radio(
    "Model", model_names, index=model_names.index("minilm") if "minilm" in model_names else 0,
    format_func=config.MODEL_LABELS.get)]
k = st.sidebar.slider("Number of results", 3, 30, 10)
st.sidebar.caption(f"Searching {len(TEXTS):,} existing Stack Overflow questions "
                   "(Java / JavaScript / Python titles from the test split).")
if THRESHOLDS:
    st.sidebar.markdown("**Duplicate thresholds** (F1-optimal on validation)")
    for n in model_names:
        if n in THRESHOLDS:
            st.sidebar.caption(f"{config.MODEL_LABELS[n]}: {THRESHOLDS[n]:.3f}")

# ------------------------------------------------------------------ main
st.title("🔎 Stack Overflow duplicate question finder")
st.write("Type a question title. The app ranks existing questions by cosine "
         "similarity and flags the ones above the model's duplicate threshold.")

if "query" not in st.session_state:
    st.session_state.query = "How do I check if a string is null or empty in Java?"


def _use_example():
    if st.session_state.pick != "-":
        st.session_state.query = st.session_state.pick


with st.expander("Or pick a real test question with a known duplicate"):
    sample = EXAMPLES.sample(min(300, len(EXAMPLES)), random_state=config.SEED)
    st.selectbox("Test question", ["-"] + sample["query"].tolist(),
                 key="pick", on_change=_use_example)

query = st.text_input("Your question", key="query")
match = EXAMPLES.loc[EXAMPLES["query"] == query.strip(), "duplicates"]
known_dups: list[str] = list(match.iloc[0]) if len(match) else []

if query.strip():
    cols = st.columns(len(chosen))
    for col, name in zip(cols, chosen):
        res = search(name, query.strip(), k)
        thr = THRESHOLDS.get(name)
        res["likely duplicate"] = res["similarity"] >= thr if thr is not None else False
        if known_dups:
            res["true duplicate"] = res["question"].isin(known_dups)
        with col:
            st.subheader(config.MODEL_LABELS[name])
            if known_dups:
                found = res.index[res["true duplicate"]]
                st.caption(f"True duplicate found at rank {found[0] + 1}" if len(found)
                           else f"True duplicate not in the top {k}")
            st.dataframe(
                res, hide_index=True,
                column_config={
                    "rank": st.column_config.NumberColumn(width="small"),
                    "question": st.column_config.TextColumn(width="medium"),
                    "similarity": st.column_config.ProgressColumn(
                        format="%.3f", min_value=0.0, max_value=1.0),
                })
    if known_dups:
        st.markdown("**Known duplicate(s) of this question:** " +
                    " · ".join(f"_{d}_" for d in known_dups))
