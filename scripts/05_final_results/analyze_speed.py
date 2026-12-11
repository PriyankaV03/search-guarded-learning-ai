# Is A* really faster than the combined agents? Paired comparison of per-episode speed and distance on the same seeds.
# Uses only the files already in results/validation/ (no new simulation). Paired sign-flip permutation test, 2-sided.
# Usage: python analyze_speed.py                 (validation seeds, as before)
#        python analyze_speed.py results/test    (the final test seeds)
# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import numpy as np
import pandas as pd

FOLDER = sys.argv[1] if len(sys.argv) > 1 else "results/validation"   # optional: python analyze_speed.py results/test
PAIRS = [("astar", f"r{r}_{k}") for k in ("t1", "t2", "t3", "t3_alone", "dqn_alone") for r in (0, 1, 2)]
N_PERMUTATIONS = 100_000


def column(df, word):
    cols = [c for c in df.columns if word in c.lower()]
    assert len(cols) == 1, f"expected one '{word}' column, found {cols} in {list(df.columns)}"
    return cols[0]


def per_seed(name, word):
    df = pd.read_csv(f"{FOLDER}/{name}.csv")
    values = df[column(df, word)].astype(float)
    values.index = df[column(df, "seed")]
    assert values.index.is_unique
    return values


def paired_test(a, b, rng):
    # under "no difference", each seed's difference is equally likely to be + or -
    d = (b - a).to_numpy()
    observed = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(N_PERMUTATIONS, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return d.mean(), (np.sum(null >= observed - 1e-12) + 1) / (N_PERMUTATIONS + 1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for a_name, b_name in PAIRS:
        for word in ("speed", "distance"):
            a, b = per_seed(a_name, word), per_seed(b_name, word)
            assert set(a.index) == set(b.index), "different seeds"
            b = b.loc[a.index]
            diff, p = paired_test(a, b, rng)
            rows.append({"Agent A": "A*", "Agent B": b_name, "Measure": word,
                         "Mean A": round(a.mean(), 3), "Mean B": round(b.mean(), 3),
                         "Mean difference (B - A)": round(diff, 3), "Permutation p (two-sided)": round(p, 4)})
    out = pd.DataFrame(rows)
    out.to_csv(f"{FOLDER}/speed_vs_astar.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))