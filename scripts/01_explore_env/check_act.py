# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import inspect
import gymnasium as gym
import highway_env

env = gym.make("highway-v0")
env.reset(seed=1000)
ego = env.unwrapped.vehicle
print("class:", type(ego).__name__)
for cls in type(ego).__mro__[:2]:          # the ego's class and its parent class
    print(f"\n===== {cls.__name__}.act =====")
    print(inspect.getsource(cls.act))      # prints the actual source code of act()
print(inspect.getsource(type(ego).speed_to_index))
env.close()