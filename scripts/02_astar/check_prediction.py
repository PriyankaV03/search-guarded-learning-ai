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
from astar_agent import get_snapshot, predict_other_vehicles

SEEDS = range(600, 610)      # 10 validation seeds (1000-1099 stay untouched for the final test)
HORIZONS = [1, 2, 3, 4]      # seconds ahead
POLICY = "RANDOM"                      # try "IDLE", then "FASTER", then "RANDOM"
FIXED_ACTIONS = {"IDLE": 1, "FASTER": 3}

def choose_action(env):
    if POLICY == 'RANDOM':
        return env.action_space.sample()     # a random action from the 5
    return FIXED_ACTIONS[POLICY]

def measure(predicted, actual):
    # Same matching idea as compare(), but RETURNS the numbers instead of printing
    actual_by_id = {car['id']: car for car in actual}
    signed_errors = []
    lane_changed = []
    for pred in predicted:
        if pred['id'] not in actual_by_id:
            continue
        real = actual_by_id[pred['id']]
        signed_errors.append(real['pos'] - pred['pos'])                 # real minus predicted
        lane_changed.append(real['lane'] != pred['lane'])   # True if the lane is different
    return signed_errors, lane_changed


if __name__ == "__main__":
    env = gym.make("highway-v0")          # no window: runs much faster

    # one empty list per horizon: {1: [], 2: [], 3: [], 4: []}
    all_errors = {t: [] for t in HORIZONS}
    all_lane_changed = {t: [] for t in HORIZONS}
    stopped_early = 0

    for seed in SEEDS:
        env.reset(seed=seed)
        env.action_space.seed(seed) 
        _, others_0 = get_snapshot(env)          # snapshot at time 0

        for t in HORIZONS:
            _, _, terminated, truncated, _ = env.step(choose_action(env))
            if terminated or truncated:          # crashed before t seconds -> stop this seed
                stopped_early += 1
                break
            _, others_t = get_snapshot(env)
            predicted_t = predict_other_vehicles(others_0, t)   # predict from time 0, t seconds ahead
            errs, lanes = measure(predicted_t, others_t)
            all_errors[t].extend(errs)
            all_lane_changed[t].extend(lanes)

    env.close()

    print(f"policy {POLICY} | seeds {SEEDS[0]}-{SEEDS[-1]} | episodes that ended before 4 s: {stopped_early}")
    print(f"{'t (s)':>5} {'cars':>5} {'mean err':>9} {'mean |err|':>11} {'max |err|':>10} {'lane chg':>9}")
    for t in HORIZONS:
        errs = all_errors[t]
        if len(errs) == 0:
            print(f"{t:>5}  no cars matched")
            continue
        abs_errs = [abs(e) for e in errs]           # size of each error
        n = len(errs)
        print(f"{t:>5} {n:>5} {sum(errs) / n:>+9.2f} {sum(abs_errs) / n:>11.2f} "
              f"{max(abs_errs):>10.2f} {sum(all_lane_changed[t]) / n:>9.0%}")