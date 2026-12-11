# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from combined_agent import decide_qmask, passes_check
from astar_agent import LEFT, IDLE, RIGHT, FASTER, SLOWER

ego = {'pos': 0.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def scores(order):
    # fake Q-values: the first action in `order` gets the highest score
    q = [0.0] * 5
    for i, a in enumerate(order):
        q[a] = 10.0 - i
    return q


def check(name, got, expected):
    assert got == expected, f"{name}: got {got}, expected {expected}"
    print(f"ok  {name}")


blocked = [car(20.0, 1, 20.0)]     # slow car 20 m ahead in our lane
check("passes_check on the blocked lane (L, I, R, F, S)",
      [passes_check(a, ego, blocked) for a in (LEFT, IDLE, RIGHT, FASTER, SLOWER)],
      [True, False, True, False, True])
check("no cars: DQN's favourite FASTER is used",
      decide_qmask(scores([FASTER, IDLE, SLOWER, LEFT, RIGHT]), ego, []), (FASTER, "rank1"))
check("blocked: IDLE is a trap -> DQN's 2nd choice LEFT",
      decide_qmask(scores([IDLE, LEFT, RIGHT, FASTER, SLOWER]), ego, blocked), (LEFT, "rank2"))
check("blocked: IDLE and FASTER fail -> DQN's 3rd choice RIGHT",
      decide_qmask(scores([IDLE, FASTER, RIGHT, LEFT, SLOWER]), ego, blocked), (RIGHT, "rank3"))
check("cars 10 m ahead in every lane: nothing passes -> fallback SLOWER",
      decide_qmask(scores([FASTER, IDLE, LEFT, RIGHT, SLOWER]), ego, [car(10.0, l, 20.0, l) for l in range(4)]),
      (SLOWER, "fallback"))
print("Technique 2 passed all checks")