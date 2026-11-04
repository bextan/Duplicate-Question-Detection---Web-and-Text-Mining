"""Central configuration: paths, model names, random seeds, plot style.

Every other module imports from here, so changing a path or a model name
happens in exactly one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                 # cached parquet copies of the HF dataset
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"            # all PNG charts
TABLE_DIR = OUT_DIR / "tables"           # CSV / Markdown tables for the report
SCORE_DIR = OUT_DIR / "scores"           # per-pair similarity scores of every model
INDEX_DIR = OUT_DIR / "index"            # search index used by the Streamlit demo
MODEL_DIR = ROOT / "models"              # fine-tuned model checkpoints

for _d in (DATA_DIR, FIG_DIR, TABLE_DIR, SCORE_DIR, INDEX_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data
HF_DATASET = "mteb/StackOverflowDupQuestions"
SEED = 42
# Train queries held out as a *validation* set. It is used to pick the
# similarity threshold for precision/recall/F1 and is never used for training,
# so the test split stays untouched until the final evaluation.
N_VAL_QUERIES = 2000

# ---------------------------------------------------------------- models
PRETRAINED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FINETUNED_MODEL_PATH = MODEL_DIR / "minilm-finetuned"

# Short names used in tables, file names and the demo.
MODEL_LABELS = {
    "tfidf": "TF-IDF",
    "minilm": "MiniLM (pretrained)",
    "minilm-ft": "MiniLM (fine-tuned)",
}

# Ranking cut-offs used for P@k / Recall@k / nDCG@k
K_VALUES = (1, 3, 5, 10)

# ---------------------------------------------------------------- plotting
# Categorical colours, always assigned in this fixed order (a model keeps its
# colour in every chart). Palette validated for colour-blind separation.
MODEL_COLORS = {
    "tfidf": "#2a78d6",      # blue
    "minilm": "#eb6834",     # orange
    "minilm-ft": "#1baf7a",  # aqua
}
LABEL_COLORS = {1: "#2a78d6", 0: "#eb6834"}   # duplicate / non-duplicate
LANG_COLORS = {"java": "#2a78d6", "javascript": "#eb6834",
               "python": "#1baf7a", "unknown": "#8a8984"}
TEXT_COLOR = "#0b0b0b"
MUTED_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"
SURFACE = "#fcfcfb"
