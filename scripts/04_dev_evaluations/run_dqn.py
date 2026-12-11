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
from stable_baselines3 import DQN
from evaluate import evaluate, summarize

MODEL = "DQN250k"   # "DQN50k", "DQN250k": plain DQN checkpoints;  "T3": DQN trained with the shield
MODEL_PATHS = {"DQN50k":  "models/dqn_v0_50k/final",
               "DQN250k": "models/dqn_v0_250k/final",
               "T3":      "models/dqn_t3_250k/final"}
# each model gets its own file; DQN50k keeps the original name so the old results stay valid
OUT_FILES = {"DQN50k":  "results/dqn_seed{seed}.csv",
             "DQN250k": "results/dqn250k_seed{seed}.csv",
             "T3":      "results/t3_noshield_seed{seed}.csv"}
MODEL_PATH = MODEL_PATHS[MODEL]
SEED_START = 600        # validation seeds (same as the A* run)
N_EPISODES = 100

model = DQN.load(MODEL_PATH)


def dqn_policy(env, obs):
    # Same shape as idle_policy(env, obs) in evaluate.py
    action, _ = model.predict(obs, deterministic=True)   # no random actions at test time
    return int(action)


if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    out_file = OUT_FILES[MODEL].format(seed=SEED_START)
    print(f"Model {MODEL}: {MODEL_PATH} (no A*)")
    df = evaluate(dqn_policy, f"{MODEL} alone", n_episodes=N_EPISODES, seed_start=SEED_START)
    df.to_csv(out_file, index=False)
    print(pd.DataFrame([summarize(df)]).round(3))
    print(f"saved {out_file}")