# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import combined_agent
from combined_agent import decide
from astar_agent import LEFT, IDLE, RIGHT, FASTER, SLOWER

ego = {'pos': 0.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}


def car(pos, lane, speed, id=1):
    return {'id': id, 'pos': pos, 'lane': lane, 'speed': speed}


def check(name, got, expected):
    assert got == expected, f"{name}: got {got}, expected {expected}"
    print(f"ok  {name}")


blocked = [car(20.0, 1, 20.0)]                       # slow car 20 m ahead in our lane
check("no cars, DQN says FASTER -> accepted",
      decide(FASTER, ego, []), (FASTER, "accepted"))
check("blocked, DQN says IDLE -> trap, A* says LEFT",
      decide(IDLE, ego, blocked), (LEFT, "trap"))
check("blocked, DQN says LEFT -> accepted",
      decide(LEFT, ego, blocked), (LEFT, "accepted"))
check("car 15 m ahead, DQN says FASTER -> unsafe now, A* says LEFT",
      decide(FASTER, ego, [car(15.0, 1, 20.0)]), (LEFT, "unsafe_now"))
check("cars 10 m ahead in every lane -> nothing works, fallback SLOWER",
      decide(FASTER, ego, [car(10.0, l, 20.0, l) for l in range(4)]), (SLOWER, "unsafe_now+fallback"))

combined_agent.RULE = "A"                            # switch to Rule A for one test
check("Rule A: blocked, DQN says IDLE -> accepted (Rule A can't see the trap)",
      decide(IDLE, ego, blocked), (IDLE, "accepted"))
combined_agent.RULE = "B"
print("decide passed all checks")