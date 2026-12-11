# Trains one extra training run (replicate) of the plain DQN or of T3, both stages in one go.
# Same settings as train_dqn.py / continue_dqn.py (plain) and train_t3_stage1.py / train_t3.py (T3); only the seeds differ.
# Usage: python train_replicate.py plain 1      (agent: plain or t3; run: 1 or 2; add --smoke for a short test)
# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import argparse
import os
import time
import highway_env
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from shield_wrapper import ShieldWrapper

N_ENVS = 4
SEEDS = {1: (11000, 21000), 2: (12000, 22000)}     # (stage 1, stage 2); run 0 used 10000 / 20000
STAGE1_STEPS, STAGE2_STEPS = 50_000, 200_000
SMOKE_STEPS = 1_000                                 # per stage, for --smoke
NAMES = {"plain": ("dqn_v0_50k", "dqn_v0_250k"), "t3": ("dqn_t3_50k", "dqn_t3_250k")}

# identical to train_dqn.py and train_t3_stage1.py
DQN_SETTINGS = dict(policy_kwargs=dict(net_arch=[256, 256]), learning_rate=5e-4, buffer_size=15000,
                    learning_starts=200, batch_size=32, gamma=0.8, train_freq=1, gradient_steps=-1,
                    target_update_interval=50, verbose=1)


def make_env(agent, seed, log_dir):
    # 4 copies of highway-v0; T3's copies are wrapped in the A* shield (the only difference)
    extra = dict(wrapper_class=ShieldWrapper, wrapper_kwargs=dict(log_dir=log_dir)) if agent == "t3" else {}
    os.makedirs(log_dir, exist_ok=True)
    return make_vec_env("highway-v0", n_envs=N_ENVS, seed=seed, vec_env_cls=SubprocVecEnv,
                        monitor_dir=log_dir, **extra)


def train_stage(agent, run_name, seed, steps, old_model=None):
    model_dir, log_dir = f"models/{run_name}", f"logs/{run_name}"
    # never overwrite a finished run
    assert not os.path.exists(f"{model_dir}/final.zip"), f"{model_dir}/final.zip already exists - stopping"
    os.makedirs(model_dir, exist_ok=True)
    env = make_env(agent, seed, log_dir)
    if old_model is None:      # stage 1: new DQN, as in train_dqn.py / train_t3_stage1.py
        model = DQN('MlpPolicy', env, seed=seed, **DQN_SETTINGS)
    else:                      # stage 2: continue, as in continue_dqn.py / train_t3.py
        model = DQN.load(old_model, env=env)
    checkpoint = CheckpointCallback(save_freq=10_000 // N_ENVS, save_path=model_dir, name_prefix="dqn")
    print(f"=== {agent} | {run_name} | seed {seed} | {steps} steps | from {old_model or 'scratch'} ===")
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=checkpoint, log_interval=20,
                reset_num_timesteps=(old_model is None))
    hours = (time.perf_counter() - start) / 3600
    model.save(f"{model_dir}/final")
    with open(f"{model_dir}/training_time.txt", "w") as f:
        f.write(f"{hours:.4f} hours for {steps} steps with {N_ENVS} simulators, seed {seed}\n")
    print(f"Training finished in {hours:.2f} h, saved {model_dir}/final")
    env.close()
    return f"{model_dir}/final"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=["plain", "t3"])
    parser.add_argument("run", type=int, choices=[1, 2])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    seed1, seed2 = SEEDS[args.run]
    name1, name2 = NAMES[args.agent]
    tag = f"_r{args.run}" + ("_smoke" if args.smoke else "")
    steps1, steps2 = (SMOKE_STEPS, SMOKE_STEPS) if args.smoke else (STAGE1_STEPS, STAGE2_STEPS)

    stage1 = train_stage(args.agent, name1 + tag, seed1, steps1)
    train_stage(args.agent, name2 + tag, seed2, steps2, old_model=stage1)