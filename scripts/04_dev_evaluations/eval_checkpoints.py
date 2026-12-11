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

CHECKPOINTS = {
    "DQN_50k":  "models/dqn_v0_50k/final",
    "DQN_150k": "models/dqn_v0_250k/dqn_150000_steps",
    "DQN_250k": "models/dqn_v0_250k/final",
}
SEED_START = 600          # validation seeds (never pick a model using the test seeds)
N_EPISODES = 100


def make_policy(model):
    # Builds a policy function for the harness that uses THIS model
    def policy(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy


if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    summaries = []
    for name, path in CHECKPOINTS.items():
        print(f"Evaluating {name} ...")
        model = DQN.load(path)
        df = evaluate(make_policy(model), name, n_episodes=N_EPISODES, seed_start=SEED_START)
        df.to_csv(f"results/{name.lower()}_seed{SEED_START}.csv", index=False)
        summaries.append(summarize(df))
    print(pd.DataFrame(summaries).round(3))