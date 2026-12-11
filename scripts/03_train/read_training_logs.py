# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import glob
import pandas as pd

for run in ("dqn_v0_50k", "dqn_v0_250k"):
    files = sorted(glob.glob(f"logs/{run}/*.csv"))
    # each file: line 1 is a header comment, then columns r (reward), l (length), t (seconds since start)
    frames = [pd.read_csv(f, skiprows=1) for f in files]

    episodes = sum(len(df) for df in frames)
    total_steps = sum(df['l'].sum() for df in frames)
    hours = max(df['t'].iloc[-1] for df in frames) / 3600

    print(f"{run}: {len(files)} log files | {episodes} episodes | "
          f"{total_steps} steps in finished episodes | about {hours:.2f} h")