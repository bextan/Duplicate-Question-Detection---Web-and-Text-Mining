"""Run the whole pipeline in order.

    python run_all.py              # EDA, baselines, analysis, demo index
    python run_all.py --finetune   # ... plus fine-tuning MiniLM (slow on CPU)
    python run_all.py --finetune --max-pairs 4000   # quicker fine-tuning run
"""
import argparse
import subprocess
import sys


def step(*args):
    print(f"\n=== python -m {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=None)
    a = ap.parse_args()

    step("src.data")                 # download + cache the dataset
    step("src.eda")                  # exploratory statistics
    step("src.evaluate", "--models", "tfidf", "minilm")
    if a.finetune:
        step("src.finetune", *(["--max-pairs", str(a.max_pairs)] if a.max_pairs else []))
        step("src.evaluate", "--models", "minilm-ft")
    step("src.analysis")             # charts, significance tests, error analysis
    step("src.build_index")          # search index for the Streamlit demo
    print("\nDone. Start the demo with:  streamlit run app.py")
