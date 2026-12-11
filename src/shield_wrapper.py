import os
import gymnasium as gym
from astar_agent import get_snapshot
from combined_agent import decide

PENALTY = 0.5    # subtracted from the reward when the DQN's proposal is overridden


class ShieldWrapper(gym.Wrapper):
    """Puts the A* check (T1's Rule B) between the DQN and the simulator during training."""

    def __init__(self, env, log_dir=None):
        super().__init__(env)
        self.log_path = None if log_dir is None else os.path.join(log_dir, f"shield_{os.getpid()}.csv")
        self.ep_steps = 0
        self.ep_overrides = 0

    def reset(self, **kwargs):
        self.ep_steps = 0
        self.ep_overrides = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        proposed = int(action)
        ego_state, others = get_snapshot(self.env)
        safe_action, reason = decide(proposed, ego_state, others)    # same check as T1

        obs, reward, terminated, truncated, info = self.env.step(safe_action)
        self.ep_steps += 1
        if safe_action != proposed:
            self.ep_overrides += 1
            reward -= PENALTY                                       # the DQN learns: that proposal was bad

        if (terminated or truncated) and self.log_path:              # one line per finished episode
            with open(self.log_path, "a") as f:
                f.write(f"{self.ep_steps},{self.ep_overrides},{int(info.get('crashed', False))}\n")
        return obs, reward, terminated, truncated, info