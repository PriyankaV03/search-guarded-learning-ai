# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import os
import pandas as pd
from evaluate import evaluate, summarize
from astar_agent import astar_policy, STATS

SEED_START = 600      # VALIDATION seeds first. Switch to 1000 only for the final test run.
N_EPISODES = 100       # smoke test first; then set to 100

if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    df = evaluate(astar_policy, "ASTAR", n_episodes=N_EPISODES, seed_start=SEED_START)
    df.to_csv(f"results/astar_seed{SEED_START}.csv", index=False)
    print(pd.DataFrame([summarize(df)]).round(3))
    print(f"decisions: {STATS['decisions']} | no plan -> fallback: {STATS['fallbacks']} | "
          f"nothing safe: {STATS['no_safe_action']} | mean nodes per decision: {STATS['nodes'] / STATS['decisions']:.1f}")