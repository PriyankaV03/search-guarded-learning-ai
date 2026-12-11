# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import sys
import pandas as pd
import gymnasium as gym
import highway_env
from astar_agent import get_snapshot, astar, h_distance, fallback_action, LEFT, RIGHT
from combined_agent import decide

AGENT = "ASTAR"            # "ASTAR" or "T1" (DQN + A* override, Rule B)
RESULTS_CSV = {"ASTAR": "results/astar_seed600.csv",
               "T1": "results/combined_B_seed600.csv",
               "T2": "results/qmask_seed600.csv"}
MODEL_PATH = "models/dqn_v0_250k/final"
ACTION_NAMES = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]
LOOK_RADIUS = 60.0         # metres around our car to record other cars


# ------------------------------------------------------------------
# 1. The two agents, returning (action, who_decided)
# ------------------------------------------------------------------
def astar_choice(env, obs):
    ego_state, others = get_snapshot(env)
    plan, _, _ = astar(ego_state, others, h_distance)
    if plan is not None:
        return plan[0], "A* plan"
    action, found_safe = fallback_action(ego_state, others)
    return action, "fallback" if found_safe else "fallback (nothing safe)"


model = None


def t1_choice(env, obs):
    dqn_action, _ = model.predict(obs, deterministic=True)
    dqn_action = int(dqn_action)
    ego_state, others = get_snapshot(env)
    action, reason = decide(dqn_action, ego_state, others)
    who = "DQN (accepted)" if reason == "accepted" else f"A* override ({reason})"
    return action, who


def t2_choice(env, obs):
    import numpy as np
    import torch
    from combined_agent import decide_qmask
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        q_values = model.q_net(obs_tensor)[0].cpu().numpy()
    ego_state, others = get_snapshot(env)
    action, reason = decide_qmask(q_values, ego_state, others)
    if reason == "rank1":
        who = "DQN favourite"
    elif reason.startswith("rank"):
        who = f"DQN backup ({reason})"
    else:
        who = "fallback"
    return action, who

# ------------------------------------------------------------------
# 2. A picture of the road at one moment (read directly from the simulator)
# ------------------------------------------------------------------
def describe(env):
    ego = env.unwrapped.vehicle
    cars = {}
    for v in env.unwrapped.road.vehicles:
        if v is ego:
            continue
        dx = float(v.position[0] - ego.position[0])
        if abs(dx) <= LOOK_RADIUS:
            cars[id(v)] = {
                "dx": dx,                                   # + ahead of us, - behind us
                "lane": int(v.lane_index[2]),
                "target_lane": int(v.target_lane_index[2]), # different from lane = changing lanes
                "speed": float(v.speed),
            }
    return {"ego_pos": float(ego.position[0]), "ego_lane": int(ego.lane_index[2]),
            "ego_speed": float(ego.speed), "cars": cars}


# ------------------------------------------------------------------
# 3. After a crash: find the other car and decide what kind of crash it was
# ------------------------------------------------------------------
def find_partner(env):
    ego = env.unwrapped.vehicle
    others = [v for v in env.unwrapped.road.vehicles if v is not ego]
    crashed = [v for v in others if v.crashed]
    pool, how = (crashed, "crashed flag") if crashed else (others, "nearest car (guess)")
    partner = min(pool, key=lambda v: abs(v.position[0] - ego.position[0]))
    return partner, how


def classify(history, env):
    ego = env.unwrapped.vehicle
    partner, how = find_partner(env)
    pid = id(partner)
    last = history[-1]                       # the last decision before the crash
    before = last["cars"].get(pid)           # the partner as seen at that decision (None if not within 60 m)

    dx_now = float(partner.position[0] - ego.position[0])
    lane_now = int(partner.lane_index[2])
    we_changed = last["action"] in (LEFT, RIGHT) or int(ego.lane_index[2]) != last["ego_lane"]
    they_changed = before is not None and (before["lane"] != lane_now or before["target_lane"] != before["lane"])

    if they_changed and not we_changed:
        kind = "other car changed lane into us"
    elif we_changed and not they_changed:
        kind = "during our lane change"
    elif we_changed and they_changed:
        kind = "both changing lanes"
    elif (before["dx"] if before is not None else dx_now) < 0:   # side of the partner BEFORE the crash
        kind = "hit from behind"
    else:
        kind = "we hit the car ahead"

    return {
        "kind": kind,
        "partner_found_by": how,
        "last_action": ACTION_NAMES[last["action"]],
        "decided_by": last["who"],
        "partner_dx_before": None if before is None else round(before["dx"], 1),
        "partner_lane_before": None if before is None else before["lane"],
        "partner_lane_now": lane_now,
        "our_lane_before": last["ego_lane"],
        "our_speed_before": round(last["ego_speed"], 1),
        "partner_speed_before": None if before is None else round(before["speed"], 1),
    }


# ------------------------------------------------------------------
# 4. Re-run only the episodes that crashed, and classify each crash
# ------------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) > 1:
        AGENT = sys.argv[1]
    choose = astar_choice
    if AGENT in ("T1", "T2"):
        from stable_baselines3 import DQN
        model = DQN.load(MODEL_PATH)
        choose = t1_choice if AGENT == "T1" else t2_choice

    results = pd.read_csv(RESULTS_CSV[AGENT])
    crashed_seeds = results.loc[results["crashed"], "seed"].tolist()
    print(f"{AGENT}: {len(crashed_seeds)} crashed episodes in {RESULTS_CSV[AGENT]}")

    env = gym.make("highway-v0")
    rows = []
    for seed in crashed_seeds:
        obs, info = env.reset(seed=seed)
        env.action_space.seed(seed)
        history = []
        steps = 0
        while True:
            frame = describe(env)
            action, who = choose(env, obs)
            frame["action"], frame["who"] = action, who
            history.append(frame)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                break
        if not info["crashed"]:
            print(f"  seed {seed}: did NOT crash this time -> results are not reproducible, stop and check")
            continue
        row = {"seed": seed, "crash_step": steps, **classify(history, env)}
        rows.append(row)
        print(f"  seed {seed} step {steps:>2}: {row['kind']:<32} last action {row['last_action']:<6} "
              f"by {row['decided_by']}")
    env.close()

    df = pd.DataFrame(rows)
    df.to_csv(f"results/crashes_{AGENT}.csv", index=False)
    print(f"\nReproduced {len(df)} of {len(crashed_seeds)} crashes. Crash types:")
    print(df["kind"].value_counts().to_string())
    print("\nWho chose the last action before the crash:")
    print(df["decided_by"].value_counts().to_string())