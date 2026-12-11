# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from astar_agent import is_unsafe


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def ego(pos, lane):
    return {'pos': pos, 'lane': lane, 'speed': 25.0, 'speed_index': 1}


def check(name, got, expected):
    assert got == expected, f"{name}: got {got}, expected {expected}"
    print(f"ok  {name}")


E0, E1 = ego(75.0, 1), ego(100.0, 1)        # we move 75 -> 100 in lane 1 (t = 0 -> 1); margin at t=1 is 4.25

check("car far ahead, same lane",       is_unsafe(E0, E1, [car(130.0, 1, 25.0)], 1), False)  # gap 55
check("car ahead inside margin",        is_unsafe(E0, E1, [car(85.0, 1, 23.0)], 1), True)    # gap 8 < 9.25
check("car ahead just outside margin",  is_unsafe(E0, E1, [car(85.0, 1, 25.0)], 1), False)   # gap 10 > 9.25
check("close car, other lane",          is_unsafe(E0, E1, [car(80.0, 2, 23.0)], 1), False)   # lane 2 not used
check("car just behind (overlap)",      is_unsafe(E0, E1, [car(71.0, 1, 25.0)], 1), True)    # gap -4
check("car behind, clear",              is_unsafe(E0, E1, [car(69.0, 1, 25.0)], 1), False)   # gap -6
check("passed through a car",           is_unsafe(E0, ego(130.0, 1), [car(85.0, 1, 10.0)], 1), True)  # +10 -> -35
check("lane change: close in NEW lane", is_unsafe(E0, ego(100.0, 2), [car(80.0, 2, 25.0)], 1), True)  # gap 5
check("lane change: close in OLD lane", is_unsafe(E0, ego(100.0, 2), [car(80.0, 1, 25.0)], 1), True)  # gap 5
check("lane change: other lane only",   is_unsafe(E0, ego(100.0, 2), [car(80.0, 3, 25.0)], 1), False) # lane 3
check("gap 10 at t=2 (margin grew)",    is_unsafe(ego(100.0, 1), ego(125.0, 1), [car(85.0, 1, 25.0)], 2), True)  # needs 13.5
check("no cars",                        is_unsafe(E0, E1, [], 1), False)
check("car 4.5 m behind, t=1",     is_unsafe(E0, E1, [car(70.5, 1, 25.0)], 1), True)    # overlap: 4.5 < 5
check("car 7 m behind, t=2",       is_unsafe(ego(100.0, 1), ego(125.0, 1), [car(68.0, 1, 25.0)], 2), False)  # 7 > 5, margin not used behind
print("TODO 2: is_unsafe passed all checks")