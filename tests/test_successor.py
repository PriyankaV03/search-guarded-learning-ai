# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from astar_agent import successor, LEFT, IDLE, RIGHT, FASTER, SLOWER


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def check(name, cond):
    assert cond, name
    print(f"ok  {name}")


root = {'ego': {'pos': 75.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}, 't': 0.0, 'g': 0.0}
root_copy = {'ego': dict(root['ego']), 't': 0.0, 'g': 0.0}

c = successor(root, IDLE, [])
check("IDLE, no cars: pos 100, t 1, g 1.0", abs(c['ego']['pos'] - 100.0) < 1e-9 and c['t'] == 1.0 and abs(c['g'] - 1.0) < 1e-9)
c = successor(root, LEFT, [])
check("LEFT: lane 0, g 1.1 (lane-change cost)", c['ego']['lane'] == 0 and abs(c['g'] - 1.1) < 1e-9)
edge = {**root, 'ego': {**root['ego'], 'lane': 0}}
c = successor(edge, LEFT, [])
check("LEFT at lane 0: no lane change, g 1.0", c['ego']['lane'] == 0 and abs(c['g'] - 1.0) < 1e-9)
check("unsafe move returns None", successor(root, IDLE, [car(85.0, 1, 23.0)]) is None)    # gap 8 < 9.25
c1 = successor(root, IDLE, [car(85.0, 1, 25.0)])                                           # gap 10 at t=1
check("gap 10 at t=1: safe", c1 is not None)
check("same gap at t=2: unsafe (margin grew)", successor(c1, IDLE, [car(85.0, 1, 25.0)]) is None)
c2 = successor(successor(root, FASTER, []), RIGHT, [])
check("two steps: t 2, g 2.1, pos 75+27.5+30", c2['t'] == 2.0 and abs(c2['g'] - 2.1) < 1e-9 and abs(c2['ego']['pos'] - 132.5) < 1e-9)
check("input node unchanged", root == root_copy)
print("TODO 3: successor passed all checks")