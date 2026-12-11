# FINAL TEST RUN: the same 22 evaluations as run_all_validation.py, on the untouched test seeds, run once at the freeze.
# Agents: IDLE, FASTER, RANDOM, A* alone; and for each DQN training run 0, 1, 2: DQN alone, T1 (Rule B), T1a (Rule A),
# T2 (Q-masking), T3 alone, T3 (+ A*, Rule B). Finished evaluations are kept in results/test/ and skipped on a restart.
# Usage: python run_final_test.py
# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import json
import os
import time
from math import comb, sqrt
import numpy as np
import pandas as pd
import torch as th
from stable_baselines3 import DQN
from evaluate import evaluate, summarize
import astar_agent
from astar_agent import get_snapshot, astar_policy
import combined_agent
from combined_agent import decide, decide_qmask

SEED_START = 1000          # test seeds, never used before
N_EPISODES = 300           # 1000-1299, as decided on 2026-11-27 before any test run (set 100 for 1000-1099 instead)
OUT = "results/test"
IDLE, FASTER = 1, 3
MODELS = {0: ("models/dqn_v0_250k/final",    "models/dqn_t3_250k/final"),     # (plain, T3) for each training run
          1: ("models/dqn_v0_250k_r1/final", "models/dqn_t3_250k_r1/final"),
          2: ("models/dqn_v0_250k_r2/final", "models/dqn_t3_250k_r2/final")}


# ---------- policies ----------
def q_values_of(model, obs):
    # the DQN's 5 Q-values for this observation (as in run_qmask.py)
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with th.no_grad():
        return model.q_net(obs_tensor).cpu().numpy()[0]


def make_job(kind, run=None):
    """Returns (policy, stats). stats is filled while the policy drives."""
    stats = {'decisions': 0, 'overrides': 0, 'reasons': {}}

    def count(action, proposed, reason):
        stats['decisions'] += 1
        if action != proposed:
            stats['overrides'] += 1
        stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1

    if kind == "idle":
        return (lambda env, obs: IDLE), None
    if kind == "faster":
        return (lambda env, obs: FASTER), None
    if kind == "random":
        rng = np.random.default_rng(12345)          # fixed, so RANDOM is reproducible
        return (lambda env, obs: int(rng.integers(5))), None
    if kind == "astar":
        for key in astar_agent.STATS:               # reset A*'s own counters
            astar_agent.STATS[key] = 0
        return astar_policy, astar_agent.STATS

    model = DQN.load(MODELS[run][0 if kind in ("dqn_alone", "t1", "t1a", "t2") else 1])

    if kind in ("dqn_alone", "t3_alone"):           # as in run_dqn.py
        def policy(env, obs):
            action, _ = model.predict(obs, deterministic=True)
            return int(action)
        return policy, None

    if kind in ("t1", "t1a", "t3"):                 # as in run_combined.py
        rule = "A" if kind == "t1a" else "B"
        def policy(env, obs):
            combined_agent.RULE = rule              # decide() reads this at call time
            proposed, _ = model.predict(obs, deterministic=True)
            proposed = int(proposed)
            ego_state, others = get_snapshot(env)
            action, reason = decide(proposed, ego_state, others)
            count(action, proposed, reason)
            return action
        return policy, stats

    if kind == "t2":                                # as in run_qmask.py
        stats['not_rank1'] = 0
        def policy(env, obs):
            proposed, _ = model.predict(obs, deterministic=True)
            proposed = int(proposed)
            q_values = q_values_of(model, obs)
            assert int(np.argmax(q_values)) == proposed, "Q-values disagree with model.predict"
            ego_state, others = get_snapshot(env)
            action, reason = decide_qmask(q_values, ego_state, others)
            count(action, proposed, reason)
            if reason != "rank1":
                stats['not_rank1'] += 1
            return action
        return policy, stats
    raise ValueError(kind)


LABELS = {"idle": "IDLE", "faster": "FASTER", "random": "RANDOM", "astar": "A*", "dqn_alone": "DQN alone",
          "t1": "T1 (Rule B)", "t1a": "T1a (Rule A)", "t2": "T2 (Q-masking)", "t3_alone": "T3 alone",
          "t3": "T3 (+A*, Rule B)"}
# order: the main comparison first, so an interrupted run still gives the most important results
JOBS = ([("astar", "astar", None)]
        + [(f"r{r}_{k}", k, r) for r in (0, 1, 2) for k in ("t3", "t1", "t2", "dqn_alone", "t3_alone")]
        + [(f"r{r}_t1a", "t1a", r) for r in (0, 1, 2)]
        + [("base_idle", "idle", None), ("base_faster", "faster", None), ("base_random", "random", None)])


# readable column names for the printed tables and the CSV files
SUMMARY_COLUMNS = {"name": "Evaluation", "agent": "Agent", "run": "Training run", "crashes": f"Crashes (of {N_EPISODES})",
                   "crash_ci_low": "Crash 95% CI low (%)", "crash_ci_high": "Crash 95% CI high (%)",
                   "distance": "Mean distance (m)", "speed": "Mean speed (m/s)", "reward": "Mean reward",
                   "steps": "Mean episode length (steps)", "decision_ms": "Mean decision time (ms)",
                   "overrides_pct": "A* changed the action (%)", "not_rank1_pct": "T2: not the DQN's 1st choice (%)",
                   "minutes": "Evaluation time (min)"}
ACROSS_COLUMNS = {"crash_mean": "Crashes, mean of 3 runs", "crash_min": "Crashes, lowest run",
                  "crash_max": "Crashes, highest run", "distance_mean": "Mean distance (m)",
                  "speed_mean": "Mean speed (m/s)", "reward_mean": "Mean reward",
                  "overrides_mean": "A* changed the action, mean (%)"}
PROGRESS_COLUMNS = {"policy": "Evaluation", "crash_rate": "Crash rate (0-1)", "mean_steps": "Mean episode length (steps)",
                    "mean_distance": "Mean distance (m)", "mean_speed": "Mean speed (m/s)",
                    "mean_total_reward": "Mean reward", "mean_decision_time_ms": "Mean decision time (ms)"}
TEST_COLUMNS = {"A": "Agent A", "B": "Agent B", "run": "Training run", "both": "Both crashed",
                "only_A": "Only A crashed", "only_B": "Only B crashed", "neither": "Neither crashed",
                "p": "McNemar p (two-sided)"}


# ---------- statistics ----------
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def crashes_by_seed(df):
    seed_cols = [c for c in df.columns if 'seed' in c.lower()]
    crash_cols = [c for c in df.columns if 'crash' in c.lower()]
    assert len(seed_cols) == 1 and len(crash_cols) == 1, f"columns: {list(df.columns)}"
    crashed = df[crash_cols[0]].astype(str).str.strip().str.lower().isin(['true', '1', '1.0'])
    crashed.index = df[seed_cols[0]]
    assert crashed.index.is_unique
    return crashed


def discordant(df_a, df_b):
    a, b = crashes_by_seed(df_a), crashes_by_seed(df_b)
    assert set(a.index) == set(b.index), "different seeds"
    b = b.loc[a.index]
    return int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())


# ---------- main ----------
if __name__ == "__main__":
    # check before starting that every model exists, so the night is not lost hours in
    missing = [p for pair in MODELS.values() for p in pair if not os.path.exists(p + ".zip")]
    assert not missing, f"missing model files: {missing}"
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    frames, stats_all = {}, {}

    for i, (name, kind, run) in enumerate(JOBS, start=1):
        csv_path, stats_path = f"{OUT}/{name}.csv", f"{OUT}/{name}_stats.json"
        if os.path.exists(csv_path) and os.path.exists(stats_path):
            print(f"[{i}/{len(JOBS)}] {name}: already done, loading")
            frames[name] = pd.read_csv(csv_path)
            with open(stats_path) as f:
                stats_all[name] = json.load(f)
            continue
        print(f"[{i}/{len(JOBS)}] {name}: {LABELS[kind]}" + (f", run {run}" if run is not None else "")
              + f" | started {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        policy, stats = make_job(kind, run)
        df = evaluate(policy, name, n_episodes=N_EPISODES, seed_start=SEED_START)
        stats = {} if stats is None else json.loads(json.dumps(stats))     # plain copy
        stats['minutes'] = round((time.time() - t0) / 60, 1)
        df.to_csv(csv_path, index=False)
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=1)
        frames[name], stats_all[name] = df, stats
        print(pd.DataFrame([summarize(df)]).round(3).rename(columns=PROGRESS_COLUMNS).to_string(index=False))
        print(f"    stats: {stats}", flush=True)

    # 1. summary of every evaluation, with 95% Wilson CI for the crash rate
    rows = []
    for name, kind, run in JOBS:
        s, st = summarize(frames[name]), stats_all[name]
        k = int(round(s['crash_rate'] * N_EPISODES))
        lo, hi = wilson(k, N_EPISODES)
        row = dict(name=name, agent=LABELS[kind], run=run, crashes=k, crash_ci_low=lo, crash_ci_high=hi,
                   distance=s['mean_distance'], speed=s['mean_speed'], reward=s['mean_total_reward'],
                   steps=s['mean_steps'], decision_ms=s['mean_decision_time_ms'],
                   overrides_pct=(round(100 * st['overrides'] / st['decisions'], 1) if 'overrides' in st else None),
                   not_rank1_pct=(round(100 * st['not_rank1'] / st['decisions'], 1) if 'not_rank1' in st else None),
                   minutes=st.get('minutes'))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.rename(columns=SUMMARY_COLUMNS).to_csv(f"{OUT}/summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n=== 1. All evaluations (test seeds {SEED_START}-{SEED_START + N_EPISODES - 1}, {N_EPISODES} episodes each) ===")
    print(summary.drop(columns=['name', 'decision_ms', 'minutes']).rename(columns=SUMMARY_COLUMNS).to_string(index=False))

    # 3. across the 3 training runs: mean, min, max
    learned = summary[summary.run.notna()]
    across = learned.groupby('agent').agg(crash_mean=('crashes', 'mean'), crash_min=('crashes', 'min'),
                                          crash_max=('crashes', 'max'), distance_mean=('distance', 'mean'),
                                          speed_mean=('speed', 'mean'), reward_mean=('reward', 'mean'),
                                          overrides_mean=('overrides_pct', 'mean')).round(2)
    across = across.rename(columns=ACROSS_COLUMNS)
    across.index.name = "Agent"
    across.to_csv(f"{OUT}/across_runs.csv")
    print(f"\n=== 2. Across training runs 0-2 (crashes out of {N_EPISODES} episodes per run) ===")
    print(across.to_string())

    # 4. paired tests (exact McNemar) on the same seeds, per run and pooled over the 3 runs
    pairs = [("dqn_alone", "t3_alone"), ("t1", "t3"), ("t2", "t3"), ("t1", "t2"), ("t1a", "t1"), ("dqn_alone", "t1")]
    test_rows = []
    for a, b in pairs:
        pooled = [0, 0, 0, 0]
        for run in (0, 1, 2):
            counts = discordant(frames[f"r{run}_{a}"], frames[f"r{run}_{b}"])
            pooled = [x + y for x, y in zip(pooled, counts)]
            test_rows.append(dict(A=LABELS[a], B=LABELS[b], run=run, both=counts[0], only_A=counts[1],
                                  only_B=counts[2], neither=counts[3], p=round(mcnemar_exact(counts[1], counts[2]), 4)))
        test_rows.append(dict(A=LABELS[a], B=LABELS[b], run="pooled", both=pooled[0], only_A=pooled[1],
                              only_B=pooled[2], neither=pooled[3], p=round(mcnemar_exact(pooled[1], pooled[2]), 4)))
    for run in (0, 1, 2):                          # A* alone against T3 of each run
        counts = discordant(frames["astar"], frames[f"r{run}_t3"])
        test_rows.append(dict(A="A*", B=LABELS["t3"], run=run, both=counts[0], only_A=counts[1],
                              only_B=counts[2], neither=counts[3], p=round(mcnemar_exact(counts[1], counts[2]), 4)))
    tests = pd.DataFrame(test_rows).rename(columns=TEST_COLUMNS)
    tests.to_csv(f"{OUT}/paired_tests.csv", index=False)
    print("\n=== 3. Paired tests on the same seeds, exact McNemar (p < 0.05 = difference unlikely to be chance) ===")
    print(tests.to_string(index=False))
    print(f"\nAll done in {(time.time() - t_all) / 3600:.2f} h. Files in {OUT}/")