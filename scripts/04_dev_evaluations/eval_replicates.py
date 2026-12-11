# Evaluates every training run (0, 1, 2) of both DQNs on the validation seeds, each with and without the A* checker:
# plain DQN alone, T1 (plain DQN + A*, Rule B), T3 alone, T3 (shield-trained DQN + A*, Rule B). Same logic as run_dqn.py / run_combined.py.
# Usage: python eval_replicates.py 0 1 2     (list the runs to evaluate; run 0 should reproduce the earlier results)
# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import os
import sys
import pandas as pd
from stable_baselines3 import DQN
from evaluate import evaluate, summarize
from astar_agent import get_snapshot
import combined_agent
from combined_agent import decide

combined_agent.RULE = "B"
SEED_START = 600          # validation seeds, same as all earlier runs
N_EPISODES = 100
MODELS = {0: ("models/dqn_v0_250k/final",    "models/dqn_t3_250k/final"),     # (plain, T3) for each run
          1: ("models/dqn_v0_250k_r1/final", "models/dqn_t3_250k_r1/final"),
          2: ("models/dqn_v0_250k_r2/final", "models/dqn_t3_250k_r2/final")}


def make_policies(model):
    stats = {'decisions': 0, 'overrides': 0}

    def alone(env, obs):                      # as in run_dqn.py
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    def with_astar(env, obs):                 # as in run_combined.py
        dqn_action, _ = model.predict(obs, deterministic=True)
        dqn_action = int(dqn_action)
        ego_state, others = get_snapshot(env)
        action, reason = decide(dqn_action, ego_state, others)
        stats['decisions'] += 1
        if action != dqn_action:
            stats['overrides'] += 1
        return action

    return alone, with_astar, stats


if __name__ == "__main__":
    runs = [int(r) for r in sys.argv[1:]]
    assert runs and all(r in MODELS for r in runs), "give the runs to evaluate, e.g.: python eval_replicates.py 0 1 2"
    os.makedirs('results', exist_ok=True)

    for run in runs:
        rows = []
        for kind, path in zip(("plain", "t3"), MODELS[run]):
            model = DQN.load(path)
            alone, with_astar, stats = make_policies(model)
            names = {"plain": ("DQN alone", "T1"), "t3": ("T3 alone", "T3")}[kind]
            tags  = {"plain": ("dqn_alone", "t1"), "t3": ("t3_alone", "t3_shield")}[kind]
            for policy, name, tag in zip((alone, with_astar), names, tags):
                print(f"--- run {run} | {name} | {path} ---")
                df = evaluate(policy, f"{name} r{run}", n_episodes=N_EPISODES, seed_start=SEED_START)
                df.to_csv(f"results/rep_r{run}_{tag}_seed{SEED_START}.csv", index=False)
                row = summarize(df)
                row['run'] = run
                row['overrides_pct'] = (round(100 * stats['overrides'] / stats['decisions'], 1)
                                        if policy is with_astar else None)
                rows.append(row)
                print(pd.DataFrame([row]).round(3).to_string(index=False))
                # save after every evaluation, so finished results survive an interruption
                pd.DataFrame(rows).to_csv(f"results/rep_r{run}_summary_seed{SEED_START}.csv", index=False)
        print(f"\n=== run {run} summary ===")
        print(pd.DataFrame(rows)[['policy', 'crash_rate', 'mean_distance', 'mean_speed',
                                  'mean_total_reward', 'overrides_pct']].round(3).to_string(index=False))