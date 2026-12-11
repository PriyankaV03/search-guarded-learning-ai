# Measures the gaps around our car in our own traffic (validation seeds 600-699) and checks how often
# RSS, with Intel's suggested starting values, would allow staying in lane or changing lane.
# Usage: python measure_gaps.py          (A* alone drives: the traffic our checker actually faced)
#        python measure_gaps.py idle     (IDLE drives: the traffic without our planner)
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
import gymnasium as gym
import highway_env  # registers highway-v0
from astar_agent import astar_policy

SEEDS = range(600, 700)   # validation seeds only; test seeds 1000-1299 stay untouched
LENGTH = 5.0              # vehicle length (m): bumper gap = centre-to-centre gap - LENGTH
# RSS parameters: Intel ad-rss-lib suggested starting values (Parameter discussion page)
RHO, A_ACCEL, B_MIN, B_MAX = 1.0, 3.5, 4.0, 8.0
OUT = "results/gap_check"


def rss_distance(v_rear, v_front):
    """RSS minimum safe bumper gap (Shalev-Shwartz et al., 2017) for a rear car following a front car"""
    d = (v_rear * RHO + 0.5 * A_ACCEL * RHO ** 2
         + (v_rear + RHO * A_ACCEL) ** 2 / (2 * B_MIN) - v_front ** 2 / (2 * B_MAX))
    return max(d, 0.0)


def neighbours(ego, vehicles, lane):
    """nearest car ahead and behind our car in `lane`, each as (bumper gap m, speed m/s) or None"""
    ahead, behind = None, None
    ex = ego.position[0]
    for v in vehicles:
        if v is ego or v.lane_index[2] != lane:
            continue
        dx = v.position[0] - ex
        if dx >= 0 and (ahead is None or dx < ahead[0]):
            ahead = (dx, v.speed)
        elif dx < 0 and (behind is None or -dx < behind[0]):
            behind = (-dx, v.speed)
    gap = lambda t: None if t is None else (t[0] - LENGTH, t[1])   # negative = side by side
    return gap(ahead), gap(behind)


def lane_change_ok(ego, front, rear):
    """RSS allows the lane change only if the gap ahead and the gap behind in that lane are both large enough"""
    ok_front = front is None or front[0] >= rss_distance(ego.speed, front[1])
    ok_rear = rear is None or rear[0] >= rss_distance(rear[1], ego.speed)
    return ok_front and ok_rear


if __name__ == "__main__":
    policy_name = sys.argv[1] if len(sys.argv) > 1 else "astar"
    # self-check of the formula: same speed at 20 and 30 m/s should give about 65.8 and 115.8 m
    print(f"RSS check: {rss_distance(20, 20):.1f} m at 20 m/s, {rss_distance(30, 30):.1f} m at 30 m/s")
    env = gym.make("highway-v0")
    rows, crashes = [], 0
    for seed in SEEDS:
        obs, _ = env.reset(seed=seed)
        inner = env.unwrapped
        n_lanes = inner.config["lanes_count"]
        t = 0
        while True:
            ego = inner.vehicle
            lane = ego.lane_index[2]
            front, _ = neighbours(ego, inner.road.vehicles, lane)
            row = dict(seed=seed, step=t, lane=lane, ego_speed=ego.speed,
                       gap_ahead=None if front is None else front[0],
                       speed_ahead=None if front is None else front[1],
                       rss_needed_ahead=None if front is None else rss_distance(ego.speed, front[1]))
            row["rss_ok_stay"] = front is None or front[0] >= row["rss_needed_ahead"]
            for side, other in (("left", lane - 1), ("right", lane + 1)):
                if 0 <= other < n_lanes:
                    f, r = neighbours(ego, inner.road.vehicles, other)
                    row[f"rss_ok_{side}"] = lane_change_ok(ego, f, r)
                else:
                    row[f"rss_ok_{side}"] = None   # no lane on that side
            rows.append(row)
            action = astar_policy(env, obs) if policy_name == "astar" else 1   # 1 = IDLE
            obs, reward, terminated, truncated, info = env.step(action)
            t += 1
            if terminated or truncated:
                crashes += bool(info.get("crashed", False))
                break
    env.close()

    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/gaps_{policy_name}.csv", index=False)

    stay = df["rss_ok_stay"].astype(bool)
    change = df["rss_ok_left"].eq(True) | df["rss_ok_right"].eq(True)
    ahead = df.dropna(subset=["gap_ahead"])
    print(f"\nDriver: {policy_name}; {len(df)} decisions in {len(SEEDS)} validation episodes; "
          f"crashed in {crashes} episodes" + (" (validation result for A* alone: 2)" if policy_name == "astar" else ""))
    print(f"Car ahead in our lane: {len(ahead)} of {len(df)} decisions")
    print(f"Gap to the car ahead (bumper to bumper): median {ahead.gap_ahead.median():.1f} m, "
          f"middle half {ahead.gap_ahead.quantile(0.25):.1f}-{ahead.gap_ahead.quantile(0.75):.1f} m")
    print(f"RSS distance needed at those moments: median {ahead.rss_needed_ahead.median():.1f} m")
    print(f"RSS says staying in the lane is unsafe: {100 * (~stay).mean():.1f}% of decisions")
    print(f"RSS allows no lane change (left or right): {100 * (~change).mean():.1f}% of decisions")
    print(f"RSS allows neither staying nor any lane change: {100 * (~stay & ~change).mean():.1f}% of decisions")
    print(f"Per-decision rows saved to {OUT}/gaps_{policy_name}.csv")