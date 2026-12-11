# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import time
import highway_env
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

N_ENVS = 4            # simulators running at the same time
TIMESTEPS = 2000      # total steps across all simulators

if __name__ == "__main__":            # required on Windows when starting extra processes
    env = make_vec_env("highway-v0", n_envs=N_ENVS, seed=10000, vec_env_cls=SubprocVecEnv)
    model = DQN('MlpPolicy', env,
                policy_kwargs=dict(net_arch=[256, 256]),
                learning_rate=5e-4,
                buffer_size=15000,
                learning_starts=200,
                batch_size=32,
                gamma=0.8,
                train_freq=1,
                gradient_steps=-1,      # one network update per collected step, as with 1 simulator
                target_update_interval=50,
                verbose=0,
                seed=10000)

    start = time.perf_counter()
    model.learn(total_timesteps=TIMESTEPS)
    elapsed = time.perf_counter() - start
    rate = TIMESTEPS / elapsed
    print(f"{N_ENVS} simulators: {TIMESTEPS} steps in {elapsed:.1f} s  ->  {rate:.1f} steps per second")
    for total in (20_000, 50_000, 100_000):
        print(f"  {total:>7,} steps would take about {total / rate / 60:.0f} minutes")
    env.close()