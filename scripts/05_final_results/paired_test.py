# Paired test: compares the crash results of two agents on the SAME seeds, episode by episode (exact McNemar test).
# Only seeds where exactly one agent crashed count; p < 0.05 means the difference in crashes is unlikely to be chance.
# Usage: python paired_test.py results/<agent_A>.csv results/<agent_B>.csv

# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import sys
from math import comb
import pandas as pd


def load_crashes(path):
    # one row per episode; find the seed column and the crash column by name
    df = pd.read_csv(path)
    seed_cols  = [c for c in df.columns if 'seed' in c.lower()]
    crash_cols = [c for c in df.columns if 'crash' in c.lower()]
    assert len(seed_cols) == 1 and len(crash_cols) == 1, \
        f"{path}: can't find one seed and one crash column in {list(df.columns)}"
    # works for True/False, 1/0 and 1.0/0.0 (plain astype(bool) would turn the text "False" into True)
    crashed = df[crash_cols[0]].astype(str).str.strip().str.lower().isin(['true', '1', '1.0'])
    crashed.index = df[seed_cols[0]]
    assert crashed.index.is_unique, f"{path}: a seed appears twice"
    return crashed


def mcnemar_exact(b, c):
    # two-sided exact McNemar test: under "no difference", the b+c disagreements are coin flips
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


if __name__ == "__main__":
    path_a, path_b = sys.argv[1], sys.argv[2]
    a, b_ = load_crashes(path_a), load_crashes(path_b)
    assert set(a.index) == set(b_.index), "the two files don't cover the same seeds"
    b_ = b_.loc[a.index]                      # same seed order

    both    = int(( a &  b_).sum())
    only_a  = int(( a & ~b_).sum())
    only_b  = int((~a &  b_).sum())
    neither = int((~a & ~b_).sum())

    print(f"A = {path_a}  ({int(a.sum())} crashes in {len(a)} episodes)")
    print(f"B = {path_b}  ({int(b_.sum())} crashes in {len(b_)} episodes)")
    print(f"both crashed: {both} | only A: {only_a} | only B: {only_b} | neither: {neither}")
    print(f"exact McNemar test, two-sided p = {mcnemar_exact(only_a, only_b):.4f}")