# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from astar_agent import astar, h_zero, h_distance, FASTER, LEFT, RIGHT


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def check(name, cond):
    assert cond, name
    print(f"ok  {name}")


ego = {'pos': 0.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}

for h in (h_zero, h_distance):
    plan, cost, n = astar(ego, [], h)
    print(h.__name__, plan, round(cost, 4), n)
    check(f"{h.__name__}: no cars -> cost 3 + 12.5/30", abs(cost - (3 + 12.5 / 30)) < 1e-9)
    check(f"{h.__name__}: no cars -> first action FASTER", plan[0] == FASTER)

blocked = [car(20.0, 1, 20.0, 1)]                            # slow car 20 m ahead in our lane
for h in (h_zero, h_distance):
    plan, cost, n = astar(ego, blocked, h)
    print(h.__name__, plan, round(cost, 4), n)
    check(f"{h.__name__}: blocked lane -> plan changes lane first", plan[0] in (LEFT, RIGHT))

wall = [car(12.0, lane, 20.0, lane) for lane in range(4)]   # slow cars 12 m ahead in every lane
for h in (h_zero, h_distance):
    plan, cost, n = astar(ego, wall, h)
    print(h.__name__, plan, cost, n)
    check(f"{h.__name__}: every lane blocked -> no plan", plan is None)
print("done")