# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import gymnasium as gym
import highway_env
from astar_agent import get_snapshot, ego_next, is_unsafe

SEEDS = range(600, 700)          # 100 validation episodes
ACTION_NAMES = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]

if __name__ == "__main__":
    env = gym.make("highway-v0")

    steps = 0
    pos_errors = {name: [] for name in ACTION_NAMES}   # |predicted pos - real pos| per action
    lane_wrong = 0
    speed_index_wrong = 0
    target_lane_differs = 0       # real lane vs simulator's target lane at decision time
    flagged_steps = 0             # steps where is_unsafe said "unsafe"
    crashes = 0
    crashes_flagged = 0           # crashes that is_unsafe had flagged BEFORE the step

    for seed in SEEDS:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        while True:
            vehicle = env.unwrapped.vehicle
            if vehicle.lane_index[2] != vehicle.target_lane_index[2]:
                target_lane_differs += 1

            ego_now, others_now = get_snapshot(env)
            action = int(env.action_space.sample())
            predicted = ego_next(ego_now, action)
            unsafe = is_unsafe(ego_now, predicted, others_now, 1.0)
            flagged_steps += unsafe

            _, _, terminated, truncated, _ = env.step(action)
            steps += 1

            if terminated:
                crashes += 1
                crashes_flagged += unsafe
                break

            ego_real, _ = get_snapshot(env)
            pos_errors[ACTION_NAMES[action]].append(abs(predicted['pos'] - ego_real['pos']))
            lane_wrong += predicted['lane'] != ego_real['lane']
            speed_index_wrong += predicted['speed_index'] != ego_real['speed_index']

            if truncated:
                break

    env.close()

    print(f"seeds {SEEDS[0]}-{SEEDS[-1]} | RANDOM policy | decisions: {steps}")
    print("\nA. ego_next vs the real car, 1 s later (steps that did not end in a crash)")
    print(f"{'action':>7} {'steps':>6} {'mean |pos err|':>15} {'max |pos err|':>14}")
    all_errors = []
    for name in ACTION_NAMES:
        errs = pos_errors[name]
        all_errors += errs
        if errs:
            print(f"{name:>7} {len(errs):>6} {sum(errs) / len(errs):>15.3f} {max(errs):>14.3f}")
    print(f"{'ALL':>7} {len(all_errors):>6} {sum(all_errors) / len(all_errors):>15.3f} {max(all_errors):>14.3f}")
    print(f"lane predicted wrong: {lane_wrong} | speed_index predicted wrong: {speed_index_wrong}")
    print(f"decision points where current lane != simulator's target lane: {target_lane_differs}")

    print("\nB. is_unsafe, one step ahead")
    print(f"steps flagged unsafe: {flagged_steps} of {steps}")
    print(f"crashes: {crashes} | flagged before the step: {crashes_flagged} | missed: {crashes - crashes_flagged}")
