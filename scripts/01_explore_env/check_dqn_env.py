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
import stable_baselines3

print("SB3 version:", stable_baselines3.__version__)

for name in ("highway-v0", "highway-fast-v0"):
    env = gym.make(name)
    obs, info = env.reset(seed=10000)                  # training seeds start at 10000 (slide 4)
    config = env.unwrapped.config

    print(f"\n===== {name} =====")
    print("observation space:", env.observation_space)
    print("action space:     ", env.action_space)
    print("first observation (rounded):")
    print(obs.round(2))
    for key in ("simulation_frequency", "policy_frequency", "duration", "vehicles_count", "lanes_count"):
        print(f"  {key}: {config.get(key)}")
    env.close()