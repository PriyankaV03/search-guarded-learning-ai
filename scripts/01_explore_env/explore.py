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

env = gym.make("highway-v0", render_mode="human")

POLICY = "RANDOM"
observation, info = env.reset(seed=0)
env.action_space.seed(0)    

terminated = False
truncated = False
step_count = 0

total_reward = 0
while not (terminated or truncated):
    if POLICY == "IDLE":
        action = 1
    elif POLICY == "FASTER":
        action = 3
    else:
        action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)
    # print(f"Step: {step_count} Action: {action} Reward: {reward: .3f} Terminated: {terminated} Truncated: {truncated}")
    
    total_reward += reward
    step_count += 1

# print("total/step -",total_reward, step_count, total_reward/step_count)
print(f"policy={POLICY} steps={step_count} avg={total_reward/step_count:.3f} crashed={info['crashed']}")
print(env.unwrapped.config["reward_speed_range"])
print(env.unwrapped.action_type.actions)
cfg = env.unwrapped.config
# print(cfg["lanes_count"], cfg["vehicles_count"], cfg["duration"], cfg["policy_frequency"])
# print("info - ",info)
env.close()