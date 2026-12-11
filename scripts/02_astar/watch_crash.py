# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import time
import gymnasium as gym
import highway_env
from astar_agent import get_snapshot

env = gym.make('highway-v0', render_mode='human', config={'screen-width': 900, 'screen-height':350, 'scaling': 6})
env.reset(seed=1000)

terminated = truncated = False
step = 0

while not (terminated or truncated):
    ego, others = get_snapshot(env)

    # cars ahead of us in our lane, nearest first
    ahead = [car for car in others if car['lane'] == ego['lane'] and car['x'] > ego['x']]
    ahead.sort(key=lambda car: car['x'])

    if ahead:
        car = ahead[0]
        gap = car['x'] - ego['x']
        print(f"step {step:2}: ego lane={ego['lane']} speed={ego['speed']:.1f} | "
              f"car ahead id={car['id']} gap={gap:5.1f} m speed={car['speed']:.1f}")
    else:
        print(f"step {step:2}: no car ahead in my lane")

    obs, reward, terminated, truncated, info = env.step(1)
    step += 1
    time.sleep(0.5)

    print("crashed:", info['crashed'], "after", step, "steps")
    env.close()