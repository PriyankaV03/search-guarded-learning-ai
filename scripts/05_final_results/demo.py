# Records the same traffic scenario (one validation seed) driven by four agents, for the presentation:
# DQN alone, T1 (plain DQN + A*), T3 (shield-trained DQN + A*) and A* alone.
# Saves an animated GIF per agent (plays inside PowerPoint) and still frames with a caption strip
# (agent, time, speed, proposed vs executed action) to results/demo/.
# Usage: python demo.py            (picks a seed where the DQN alone crashed but T1, T3 and A* did not)
#        python demo.py 642        (or give a validation seed yourself)
# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import os
import sys
import numpy as np
import pandas as pd
import gymnasium as gym
import highway_env  # registers highway-v0
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import DQN
from astar_agent import get_snapshot, astar_policy
import combined_agent
from combined_agent import decide

OUT = "results/demo"
VALIDATION = "results/test"
ACTION_NAMES = ["LEFT", "IDLE", "RIGHT", "FASTER", "SLOWER"]
FRAME_EVERY = 3          # keep every 3rd simulation frame (15 Hz -> 5 frames per simulated second)
GIF_MS = 200             # 200 ms per kept frame = real time
# rendering only; the driving dynamics keep highway-v0's defaults
RENDER_CONFIG = {"screen_width": 1000, "screen_height": 220, "scaling": 5.5, "centering_position": [0.3, 0.5]}
PLAIN, SHIELDED = "models/dqn_v0_250k/final", "models/dqn_t3_250k/final"


def crashed_by_seed(name):
    df = pd.read_csv(f"{VALIDATION}/{name}.csv")
    seed_col = [c for c in df.columns if 'seed' in c.lower()][0]
    crash_col = [c for c in df.columns if 'crash' in c.lower()][0]
    crashed = df[crash_col].astype(str).str.strip().str.lower().isin(['true', '1', '1.0'])
    crashed.index = df[seed_col]
    return crashed


def pick_seed():
    dqn, t1, t3, astar = (crashed_by_seed(n) for n in ("r0_dqn_alone", "r0_t1", "r0_t3", "astar"))
    good = [s for s in dqn.index if dqn[s] and not t1[s] and not t3[s] and not astar[s]]
    assert good, "no validation seed where the DQN alone crashed and T1, T3 and A* did not"
    return int(good[0])


def make_policy(kind, model):
    """Returns policy(env, obs) -> (action, caption words), the same decision logic as the evaluation."""
    def dqn_alone(env, obs):
        a, _ = model.predict(obs, deterministic=True)
        a = int(a)
        return a, f"DQN chose {ACTION_NAMES[a]}"

    def guarded(env, obs):
        combined_agent.RULE = "B"
        proposed, _ = model.predict(obs, deterministic=True)
        proposed = int(proposed)
        ego_state, others = get_snapshot(env)
        action, reason = decide(proposed, ego_state, others)
        if action == proposed:
            return action, f"DQN proposed {ACTION_NAMES[proposed]}: accepted"
        return action, f"DQN proposed {ACTION_NAMES[proposed]} -> A* chose {ACTION_NAMES[action]} ({reason})"

    def astar(env, obs):
        a = astar_policy(env, obs)
        return a, f"A* chose {ACTION_NAMES[a]}"

    return {"dqn_alone": dqn_alone, "t1": guarded, "t3": guarded, "astar": astar}[kind]


def caption(frame, lines):
    """frame + a dark strip with the caption lines under it"""
    img = Image.fromarray(frame)
    strip_h = 34 * len(lines) + 12
    out = Image.new("RGB", (img.width, img.height + strip_h), (7, 39, 77))
    out.paste(img, (0, 0))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for i, line in enumerate(lines):
        draw.text((12, img.height + 8 + 34 * i), line, fill=(255, 203, 5) if i == 0 else (255, 255, 255), font=font)
    return out


def run(kind, label, model, seed):
    env = gym.make("highway-v0", render_mode="rgb_array", config=RENDER_CONFIG)
    inner = env.unwrapped
    frames, sim_frames = [], []
    obs, _ = env.reset(seed=seed)
    policy = make_policy(kind, model)
    words, t, crashed = "", 0, False
    # capture the simulation frames between decisions (highway-env calls this every simulation step)
    inner._automatic_rendering = lambda: sim_frames.append(inner.render())
    frames.append(caption(env.render(), [label, "t = 0 s", "start"]))
    while True:
        action, words = policy(env, obs)
        sim_frames.clear()
        obs, reward, terminated, truncated, info = env.step(action)
        t += 1
        crashed = bool(info.get("crashed", False))
        speed = inner.vehicle.speed
        status = "CRASH" if crashed else ""
        for k, f in enumerate(sim_frames + [env.render()]):
            if k % FRAME_EVERY == 0 or k == len(sim_frames):
                frames.append(caption(f, [label, f"t = {t} s   speed {speed:.1f} m/s   {status}", words]))
        if terminated or truncated:
            break
    env.close()
    name = f"{OUT}/seed{seed}_{kind}"
    frames[0].save(f"{name}.gif", save_all=True, append_images=frames[1:], duration=GIF_MS, loop=0)
    frames[0].save(f"{name}_start.png")
    frames[-1].save(f"{name}_end.png")
    if len(frames) > 12:
        frames[-11].save(f"{name}_2s_before_end.png")   # about 2 simulated seconds before the end
    per_step = (len(frames) - 1) / max(t, 1)
    return dict(agent=label, seed=seed, steps=t, crashed=crashed, gif=f"{name}.gif", frames_per_step=round(per_step, 1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else pick_seed()
    print(f"seed {seed}")
    plain, shielded = DQN.load(PLAIN), DQN.load(SHIELDED)
    rows = [run("dqn_alone", "DQN alone (run 0)", plain, seed),
            run("t1", "T1: plain DQN + A* checker (run 0)", plain, seed),
            run("t3", "T3: shield-trained DQN + A* checker (run 0)", shielded, seed),
            run("astar", "A* alone", None, seed)]
    report = pd.DataFrame(rows)
    # check: the demo must match the evaluation of the same seed
    for name, kind in (("r0_dqn_alone", "dqn_alone"), ("r0_t1", "t1"), ("r0_t3", "t3"), ("astar", "astar")):
        expected = bool(crashed_by_seed(name)[seed])
        got = bool(report.loc[report.gif.str.endswith(f"_{kind}.gif"), "crashed"].iloc[0])
        print(f"{'OK      ' if expected == got else 'MISMATCH'} {kind:10s} crashed in evaluation: {expected}, in demo: {got}")
    print(report.to_string(index=False))
    print(f"files in {OUT}/")