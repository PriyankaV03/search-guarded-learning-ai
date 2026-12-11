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
TOTAL_STEPS = 50_000
RUN_NAME = "dqn_v0_50k"

if __name__ == "__main__":
    # 4 copies of highway-v0; each episode's rewards are logged to CSV files in logs/RUN_NAME
    env = make_vec_env("highway-v0", n_envs=N_ENVS, seed=10000,
                       vec_env_cls=SubprocVecEnv, monitor_dir=f"logs/{RUN_NAME}")

    model = DQN('MlpPolicy', env,
                policy_kwargs=dict(net_arch=[256, 256]),
                learning_rate=5e-4,
                buffer_size=15000,
                learning_starts=200,
                batch_size=32,
                gamma=0.8,
                train_freq=1,
                gradient_steps=-1,
                target_update_interval=50,
                verbose=1,                      # print training progress
                seed=10000)

    # save a copy every 10,000 total steps (each call steps all 4 simulators, so divide by N_ENVS)
    checkpoint = CheckpointCallback(save_freq=10_000 // N_ENVS,
                                    save_path=f"models/{RUN_NAME}", name_prefix="dqn")

    model.learn(total_timesteps=TOTAL_STEPS, callback=checkpoint, log_interval=20)
    model.save(f"models/{RUN_NAME}/final")
    print("Training finished, model saved.")
    env.close()