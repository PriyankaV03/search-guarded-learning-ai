# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
from astar_agent import ego_next, LEFT, IDLE, RIGHT, FASTER, SLOWER

start = {'pos': 100.0, 'lane': 1, 'speed': 25.0, 'speed_index': 1}
before = dict(start)                      # a copy, to check the input is not changed


def check(name, got, pos, lane, speed, speed_index):
    assert abs(got['pos'] - pos) < 1e-9, f"{name}: pos {got['pos']} != {pos}"
    assert got['lane'] == lane, f"{name}: lane {got['lane']} != {lane}"
    assert got['speed'] == speed, f"{name}: speed {got['speed']} != {speed}"
    assert got['speed_index'] == speed_index, f"{name}: speed_index {got['speed_index']} != {speed_index}"
    print(f"ok  {name}")


check("IDLE",   ego_next(start, IDLE),   125.0, 1, 25.0, 1)
check("FASTER", ego_next(start, FASTER), 127.5, 1, 30.0, 2)    # measured 27.51 m
check("SLOWER", ego_next(start, SLOWER), 122.5, 1, 20.0, 0)    # measured 22.49 m
check("LEFT",   ego_next(start, LEFT),   125.0, 0, 25.0, 1)
check("RIGHT",  ego_next(start, RIGHT),  125.0, 2, 25.0, 1)
check("LEFT at lane 0",   ego_next({**start, 'lane': 0}, LEFT),  125.0, 0, 25.0, 1)
check("RIGHT at lane 3",  ego_next({**start, 'lane': 3}, RIGHT), 125.0, 3, 25.0, 1)
check("FASTER at top",    ego_next({**start, 'speed': 30.0, 'speed_index': 2}, FASTER), 130.0, 1, 30.0, 2)
check("SLOWER at bottom", ego_next({**start, 'speed': 20.0, 'speed_index': 0}, SLOWER), 120.0, 1, 20.0, 0)
check("IDLE from 29.15",  ego_next({**start, 'speed': 29.15, 'speed_index': 2}, IDLE), 129.575, 1, 30.0, 2)  # measured 29.58 m
check("SLOWER uses real speed", ego_next({**start, 'speed': 27.9, 'speed_index': 1}, SLOWER), 126.45, 1, 25.0, 1)
check("FASTER uses real speed", ego_next({**start, 'speed': 22.0, 'speed_index': 1}, FASTER), 123.5, 1, 25.0, 1)
assert start == before, "ego_next changed its input"
print("TODO 1: ego_next passed all checks")