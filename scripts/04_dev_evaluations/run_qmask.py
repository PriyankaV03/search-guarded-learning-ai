# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import os
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN
from evaluate import evaluate, summarize
from astar_agent import get_snapshot
from combined_agent import decide_qmask

MODEL_PATH = "models/dqn_v0_250k/final"
SEED_START = 600
N_EPISODES = 100

model = DQN.load(MODEL_PATH)
STATS = {'decisions': 0, 'overrides': 0, 'reasons': {}}


def get_q_values(obs):
    # Ask the trained network for all 5 Q-values (no training, just a calculation)
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        q = model.q_net(obs_tensor)
    return q[0].cpu().numpy()


def qmask_policy(env, obs):
    q_values = get_q_values(obs)
    dqn_action = int(np.argmax(q_values))                 # the DQN's favourite
    predicted, _ = model.predict(obs, deterministic=True)
    assert dqn_action == int(predicted), "Q-values do not match model.predict"   # self-check

    ego_state, others = get_snapshot(env)
    action, reason = decide_qmask(q_values, ego_state, others)

    STATS['decisions'] += 1
    if action != dqn_action:
        STATS['overrides'] += 1
    STATS['reasons'][reason] = STATS['reasons'].get(reason, 0) + 1
    return action


if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    df = evaluate(qmask_policy, "T2 Q-masking", n_episodes=N_EPISODES, seed_start=SEED_START)
    df.to_csv(f"results/qmask_seed{SEED_START}.csv", index=False)
    print(pd.DataFrame([summarize(df)]).round(3))
    print(f"decisions: {STATS['decisions']} | DQN's favourite replaced: {STATS['overrides']} "
          f"({100 * STATS['overrides'] / STATS['decisions']:.1f}%)")
    print("reasons:", STATS['reasons'])