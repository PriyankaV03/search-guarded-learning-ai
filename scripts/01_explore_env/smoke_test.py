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

env = gym.make("highway-fast-v0", render_mode="human")

try:
    observation, info = env.reset(seed=42)
    print("Observation Shape:", observation.shape)
    print("Initial observation:\n", observation)
    print("Action Space:", env.action_space)

    action = env.unwrapped.action_type.actions_indexes["IDLE"]

    for step in range(10):
        observation, reward, terminated, truncated, info = env.step(action)
        print(f"step {step + 1}: reward={reward: .3f}")

        if terminated or truncated:
            break

finally:
    env.close()