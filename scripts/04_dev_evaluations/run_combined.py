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
from astar_agent import get_snapshot
import combined_agent
from combined_agent import decide

AGENT = "T3"   # "T1": plain DQN + A* at run time;  "T3": DQN trained with the shield + A*
MODEL_PATHS = {"T1": "models/dqn_v0_250k/final",    # plain DQN (32% crashes alone)
               "T3": "models/dqn_t3_250k/final"}    # trained with the shield from step 0
MODEL_PATH = MODEL_PATHS[AGENT]
SEED_START = 600                          # validation seeds, same as the A* and DQN runs
N_EPISODES = 100
combined_agent.RULE = "B"                 # change to "A" to measure Rule A
ACTION_NAMES = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]    # NEW: for readable output

model = DQN.load(MODEL_PATH)
STATS = {'decisions': 0, 'overrides': 0, 'reasons': {},
         'flagged_but_same': {}}           # NEW: A* stepped in, but chose the DQN's action anyway


def combined_policy(env, obs):
    # 1. The DQN proposes an action.
    dqn_action, _ = model.predict(obs, deterministic=True)   # no random actions at test time
    dqn_action    = int(dqn_action)

    # 2. A* checks it.
    ego_state, others = get_snapshot(env)
    action, reason = decide(dqn_action, ego_state, others)

    # 3. Count, so we can report how often A* stepped in and why.
    STATS['decisions'] += 1
    if action != dqn_action:
        STATS['overrides'] += 1

    STATS['reasons'][reason] = STATS['reasons'].get(reason, 0) + 1

    # NEW: flagged by A*, yet the final action equals the DQN's proposal
    if reason != "accepted" and action == dqn_action:
        key = f"{reason}, DQN proposed {ACTION_NAMES[dqn_action]}"
        STATS['flagged_but_same'][key] = STATS['flagged_but_same'].get(key, 0) + 1
    return action


if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    # T1 keeps its original file name (diagnose_crashes.py reads it); T3 gets its own file
    out_files = {"T1": f"results/combined_{combined_agent.RULE}_seed{SEED_START}.csv",
                 "T3": f"results/t3_shield_seed{SEED_START}.csv"}
    name = f"{AGENT}: DQN+A*({combined_agent.RULE})"
    print(f"Agent {AGENT}, model {MODEL_PATH}, rule {combined_agent.RULE}")
    df = evaluate(combined_policy, name, n_episodes=N_EPISODES, seed_start=SEED_START)
    df.to_csv(out_files[AGENT], index=False)
    print(pd.DataFrame([summarize(df)]).round(3))
    print(f"decisions: {STATS['decisions']} | A* overrode the DQN: {STATS['overrides']} "
          f"({100 * STATS['overrides'] / STATS['decisions']:.1f}%)")
    print("reasons:", STATS['reasons'])
    print("flagged but same action:", STATS['flagged_but_same'])    # NEW
    print(f"saved {out_files[AGENT]}")