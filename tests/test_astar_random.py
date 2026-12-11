# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import random
from astar_agent import astar, h_zero, h_distance, successor, speed_to_index, ACTIONS, GOAL_DISTANCE, DT

N_CASES = 300
rng = random.Random(4179)            # fixed seed -> the same snapshots every run


def best_cost_brute_force(ego, others_0):
    """Try EVERY action sequence (no A*, no heuristic) and return the cheapest cost to the goal."""
    goal_pos = ego['pos'] + GOAL_DISTANCE
    best = None

    def explore(node):
        nonlocal best
        for action in ACTIONS:
            child = successor(node, action, others_0)
            if child is None:
                continue
            if child['ego']['pos'] >= goal_pos:
                fraction = (goal_pos - node['ego']['pos']) / (child['ego']['pos'] - node['ego']['pos'])
                cost = child['g'] - DT * (1 - fraction)
                if best is None or cost < best:
                    best = cost
            else:
                explore(child)

    explore({'ego': ego, 't': 0.0, 'g': 0.0})
    return best


def random_case():
    speed = rng.uniform(20.0, 30.0)
    ego = {'pos': 0.0, 'lane': rng.randint(0, 3), 'speed': speed, 'speed_index': speed_to_index(speed)}
    others = []
    for i in range(rng.randint(0, 8)):
        lane = rng.randint(0, 3)
        pos = rng.uniform(-60.0, 120.0)
        if lane == ego['lane'] and abs(pos) < 15.0:
            pos += 30.0                      # start from a safe situation
        others.append({'id': i, 'pos': pos, 'lane': lane, 'speed': rng.uniform(18.0, 32.0)})
    return ego, others


cost_mismatch = 0
found = 0
nodes_h0 = nodes_h1 = 0
for _ in range(N_CASES):
    ego, others = random_case()
    plan0, cost0, n0 = astar(ego, others, h_zero)
    plan1, cost1, n1 = astar(ego, others, h_distance)
    best = best_cost_brute_force(ego, others)
    nodes_h0 += n0
    nodes_h1 += n1
    same = (cost0 is None and cost1 is None and best is None) or (
        cost0 is not None and cost1 is not None and best is not None
        and abs(cost0 - best) < 1e-9 and abs(cost1 - best) < 1e-9)
    if not same:
        cost_mismatch += 1
        print("MISMATCH", ego, others, cost0, cost1, best)
    found += cost1 is not None

print(f"{N_CASES} random snapshots | plan found: {found} | no plan: {N_CASES - found} | cost mismatches: {cost_mismatch}")
print(f"nodes expanded in total: h=0 -> {nodes_h0}, h=distance/30 -> {nodes_h1}")
assert cost_mismatch == 0
print("A* with both heuristics returns the optimal cost on every snapshot")