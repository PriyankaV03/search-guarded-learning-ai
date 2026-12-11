# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import os
import time
import highway_env
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from shield_wrapper import ShieldWrapper

N_ENVS = 4
EXTRA_STEPS = 200_000            # smoke test first; then 200_000 for the real run
OLD_MODEL = "models/dqn_t3_50k/final"
RUN_NAME = "dqn_t3_250k"

if __name__ == "__main__":
    os.makedirs(f"logs/{RUN_NAME}", exist_ok=True)
    env = make_vec_env("highway-v0", n_envs=N_ENVS, seed=20000, vec_env_cls=SubprocVecEnv,
                       monitor_dir=f"logs/{RUN_NAME}",
                       wrapper_class=ShieldWrapper, wrapper_kwargs=dict(log_dir=f"logs/{RUN_NAME}"))
    model = DQN.load(OLD_MODEL, env=env)          # same starting point as the DQN 250k run

    checkpoint = CheckpointCallback(save_freq=10_000 // N_ENVS,
                                    save_path=f"models/{RUN_NAME}", name_prefix="dqn")
    start = time.perf_counter()
    model.learn(total_timesteps=EXTRA_STEPS, callback=checkpoint, log_interval=20,
                reset_num_timesteps=False)
    hours = (time.perf_counter() - start) / 3600
    model.save(f"models/{RUN_NAME}/final")
    with open(f"models/{RUN_NAME}/training_time.txt", "w") as f:
        f.write(f"{hours:.4f} hours for {EXTRA_STEPS} steps with {N_ENVS} simulators\n")
    print(f"Training finished in {hours:.2f} h, model saved.")
    env.close()