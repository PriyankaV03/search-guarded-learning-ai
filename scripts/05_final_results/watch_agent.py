# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
# Watch one agent drive one scenario live, in a window, with each decision printed.
# The decisions are made exactly as in run_final_test.py and demo.py; only the window is added.
#
# Usage: python watch_agent.py <agent> [seed] [--run 0|1|2] [--pause SECONDS]
#   agent: astar | dqn | t1 | t1a | t2 | t3 | t3alone
#          (dqn = DQN alone, t1a = T1 without trap check, t3alone = T3's network without the checker)
#   seed:  default 1001, the demo scenario on the slides (the DQN alone crashes, T1, T3 and A* do not)
#   --run: which training run's network to use, default 0 (the one in the demo)
#   --pause: seconds to wait after each 1 s decision so it can be followed, default 0.4
import time
import numpy as np
import torch as th
import gymnasium as gym
import highway_env  # registers highway-v0
from stable_baselines3 import DQN
import combined_agent
from combined_agent import decide, decide_qmask
from astar_agent import get_snapshot, astar_policy

ACTION_NAMES = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]
# display only (as in demo.py); the driving keeps highway-v0's default settings, as in the evaluation
RENDER_CONFIG = {"screen_width": 1000, "screen_height": 220, "scaling": 5.5, "centering_position": [0.3, 0.5]}
MODELS = {0: ("models/dqn_v0_250k/final",    "models/dqn_t3_250k/final"),     # (plain, T3), as in run_final_test.py
          1: ("models/dqn_v0_250k_r1/final", "models/dqn_t3_250k_r1/final"),
          2: ("models/dqn_v0_250k_r2/final", "models/dqn_t3_250k_r2/final")}
AGENTS = {"astar": "A* alone", "dqn": "DQN alone", "t1": "T1: plain DQN + A* checker",
          "t1a": "T1 without trap check", "t2": "T2: Q-masking with the A* checker",
          "t3": "T3: shield-trained DQN + A* checker", "t3alone": "T3's network without the checker"}


def q_values_of(model, obs):
    # the DQN's 5 Q-values for this observation (as in run_final_test.py)
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with th.no_grad():
        return model.q_net(obs_tensor).cpu().numpy()[0]


def make_policy(kind, run):
    """Returns policy(env, obs) -> (action, words), with the same decision logic as run_final_test.py."""
    if kind == "astar":
        def policy(env, obs):
            a = astar_policy(env, obs)
            return a, f"A* chose {ACTION_NAMES[a]}"
        return policy

    model = DQN.load(MODELS[run][1 if kind in ("t3", "t3alone") else 0])

    if kind in ("dqn", "t3alone"):
        def policy(env, obs):
            a, _ = model.predict(obs, deterministic=True)
            a = int(a)
            return a, f"DQN chose {ACTION_NAMES[a]}"
        return policy

    if kind in ("t1", "t1a", "t3"):
        rule = "A" if kind == "t1a" else "B"
        def policy(env, obs):
            combined_agent.RULE = rule                      # decide() reads this at call time
            proposed, _ = model.predict(obs, deterministic=True)
            proposed = int(proposed)
            ego_state, others = get_snapshot(env)
            action, reason = decide(proposed, ego_state, others)
            if action == proposed:
                return action, f"DQN proposed {ACTION_NAMES[proposed]}: accepted"
            return action, f"DQN proposed {ACTION_NAMES[proposed]} -> A* chose {ACTION_NAMES[action]} ({reason})  <-- A* stepped in"
        return policy

    if kind == "t2":
        def policy(env, obs):
            proposed, _ = model.predict(obs, deterministic=True)
            proposed = int(proposed)
            q_values = q_values_of(model, obs)
            ego_state, others = get_snapshot(env)
            action, reason = decide_qmask(q_values, ego_state, others)
            if action == proposed:
                return action, f"DQN's first choice {ACTION_NAMES[proposed]}: accepted"
            return action, f"DQN's first choice {ACTION_NAMES[proposed]} rejected -> {ACTION_NAMES[action]} ({reason})  <-- A* stepped in"
        return policy
    raise ValueError(kind)


def parse(args):
    if not args or args[0] not in AGENTS:
        print("Usage: python watch_agent.py <agent> [seed] [--run 0|1|2] [--pause SECONDS]")
        print("Agents: " + ", ".join(f"{k} ({v})" for k, v in AGENTS.items()))
        sys.exit(1)
    kind, seed, run, pause = args[0], 1001, 0, 0.4
    rest = args[1:]
    while rest:
        word = rest.pop(0)
        if word == "--run":
            run = int(rest.pop(0))
        elif word == "--pause":
            pause = float(rest.pop(0))
        else:
            seed = int(word)
    return kind, seed, run, pause


if __name__ == "__main__":
    kind, seed, run, pause = parse(sys.argv[1:])
    label = AGENTS[kind] + ("" if kind == "astar" else f" (training run {run})")
    print(f"{label}, seed {seed}. Close the window or press Ctrl+C to stop.")
    policy = make_policy(kind, run)

    env = gym.make("highway-v0", render_mode="human", config=RENDER_CONFIG)
    obs, info = env.reset(seed=seed)
    env.action_space.seed(seed)                              # as in evaluate.run_episode
    t, speeds, stepped_in = 0, [], 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, words = policy(env, obs)
        stepped_in += "stepped in" in words
        obs, reward, terminated, truncated, info = env.step(action)
        t += 1
        speeds.append(info["speed"])
        crash = "   CRASH" if info["crashed"] else ""
        print(f"t = {t:2d} s  speed {info['speed']:4.1f} m/s  {words}{crash}")
        time.sleep(pause)

    result = "CRASHED" if info["crashed"] else "finished without a crash"
    print(f"\n{label}: {result} after {t} s, average speed {sum(speeds) / len(speeds):.2f} m/s, "
          f"distance {sum(speeds):.0f} m" + (f", A* stepped in {stepped_in} times" if kind in ("t1", "t1a", "t2", "t3") else ""))
    time.sleep(2)
    env.close()
