# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import highway_env
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

N_ENVS = 4
EXTRA_STEPS = 200_000
OLD_MODEL = "models/dqn_v0_50k/final"
RUN_NAME = "dqn_v0_250k"


if __name__ == "__main__":
    # new training seeds (20000+) so it doesn't start from the same traffic as the first run
    env = make_vec_env("highway-v0", n_envs=N_ENVS, seed=20000,
                       vec_env_cls=SubprocVecEnv, monitor_dir=f"logs/{RUN_NAME}")

    model = DQN.load(OLD_MODEL, env=env)            # load the trained network, attach the 4 simulators

    checkpoint = CheckpointCallback(save_freq=10_000 // N_ENVS,
                                    save_path=f"models/{RUN_NAME}", name_prefix="dqn")

    model.learn(total_timesteps=EXTRA_STEPS, callback=checkpoint, log_interval=20,
                reset_num_timesteps=False)          # continue counting from 50,000
    model.save(f"models/{RUN_NAME}/final")
    print("Training finished, model saved.")
    env.close()