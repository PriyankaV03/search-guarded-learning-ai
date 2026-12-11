# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
from evaluate import run_episode, idle_policy, faster_policy, random_policy
from astar_agent import astar_policy
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import gymnasium as gym
import highway_env
from evaluate import run_episode, idle_policy, faster_policy, random_policy

env = gym.make('highway-v0', render_mode='human', config={"duration": 40})
# result = run_episode(env, random_policy, seed=1088)
result = run_episode(env, astar_policy, seed=1001)
print(result)
print(env.unwrapped.config["other_vehicles_type"])
env.close()

import pandas as pd
df = pd.read_csv("results/random.csv")
print(df["crashed"].sum(), "crashes out of", len(df))   # expect: 100 crashes out of 100
print(df["steps"].max())      