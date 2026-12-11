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

SEED = 600
SECONDS = 3
ACTION_NAMES = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}


def ego_info(env):
    ego = env.unwrapped.vehicle
    return {
        "pos": float(ego.position[0]),      # along the road (same as get_snapshot)
        "y": float(ego.position[1]),        # across the road: shows lane-change progress
        "lane": int(ego.lane_index[2]),
        "speed": float(ego.speed),
        "speed_index": int(ego.speed_index),
    }


if __name__ == "__main__":
    env = gym.make("highway-v0")
    for action, name in ACTION_NAMES.items():
        env.reset(seed=SEED)                  # same start for every action
        start = ego_info(env)
        print(f"\n=== {name} (action {action}) | start: y={start['y']:.2f}  lane {start['lane']}  "
              f"speed={start['speed']:.2f}  speed_index={start['speed_index']}")
        for sec in range(1, SECONDS + 1):
            a = action if sec == 1 else 1   # the action in second 1, then IDLE
            _, _, terminated, truncated, _ = env.step(a)
            now = ego_info(env)
            print(f"t={sec}s  moved={now['pos'] - start['pos']:6.2f} m  y={now['y']:5.2f}  lane {now['lane']}  "
                  f"speed={now['speed']:5.2f}  speed_index={now['speed_index']}")
            if terminated or truncated:
                print("episode ended (crash) - stop this action")
                break
    env.close()