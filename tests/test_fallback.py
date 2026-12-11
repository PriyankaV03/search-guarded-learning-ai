# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from astar_agent import fallback_action, SLOWER, IDLE

ego = {'pos': 0.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def check(name, got, expected):
    assert got == expected, f"{name}: got {got}, expected {expected}"
    print(f"ok  {name}")


check("no cars -> SLOWER (first in order), safe",
      fallback_action(ego, []), (SLOWER, True))
check("slow cars 12 m ahead in every lane -> SLOWER is still safe",
      fallback_action(ego, [car(12.0, l, 20.0, l) for l in range(4)]), (SLOWER, True))
check("slow cars 10 m ahead in every lane -> nothing safe, SLOWER anyway",
      fallback_action(ego, [car(10.0, l, 20.0, l) for l in range(4)]), (SLOWER, False))
check("car close behind -> SLOWER unsafe, IDLE chosen",
      fallback_action(ego, [car(-7.0, 1, 25.0)]), (IDLE, True))
print("fallback passed all checks")