# --- project setup (added when the project was reorganized): lets this file run from any folder.
# It finds the project folder, makes the core code in src/ importable, and works from the project folder,
# so paths such as models/... and results/... mean the same as before. ---
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
# --- end of project setup ---
import random
from astar_agent import is_unsafe, ego_next, speed_to_index, CAR_LENGTH, MARGIN_PER_SECOND, DT

N_CASES = 100_000
rng = random.Random(579)        # fixed seed -> the same cases every run


def reference_unsafe(ego_before, ego_after, others_0, t):
    """Independent check, written differently on purpose: look at 1000 moments inside the second
    (both cars moving in a straight line between start and end) and flag any overlap; then apply
    the margin rule to a car ahead at the end of the second."""
    lanes = {ego_before['lane'], ego_after['lane']}
    for car in others_0:
        if not ({car['lane'], car.get('target_lane', car['lane'])} & lanes):
            continue
        car_start = car['pos'] + car['speed'] * (t - DT)
        car_end = car['pos'] + car['speed'] * t
        for k in range(0, 1001):
            s = k / 1000
            car_pos = car_start + (car_end - car_start) * s
            ego_pos = ego_before['pos'] + (ego_after['pos'] - ego_before['pos']) * s
            if abs(car_pos - ego_pos) < CAR_LENGTH:
                return True                                   # overlap at some moment
        gap_end = car_end - ego_after['pos']
        if 0 <= gap_end < CAR_LENGTH + MARGIN_PER_SECOND * t:
            return True                                       # car ahead inside the margin
    return False


def random_case():
    speed = rng.uniform(20.0, 30.0)
    ego_before = {'pos': 0.0, 'lane': rng.randint(0, 3), 'speed': speed, 'speed_index': speed_to_index(speed)}
    ego_after = ego_next(ego_before, rng.randint(0, 4))
    t = rng.randint(1, 4)
    lanes = {ego_before['lane'], ego_after['lane']}
    others_0 = []
    for i in range(rng.randint(0, 6)):
        lane = rng.randint(0, 3)
        car_speed = rng.uniform(15.0, 35.0)
        start = rng.uniform(-60.0, 80.0)                      # position at the START of this second
        if lane == ego_before['lane'] and abs(start - ego_before['pos']) < CAR_LENGTH:
            start += 2 * CAR_LENGTH     # no overlap in OUR lane at the start (that would already be a crash)
        target = lane
        if rng.random() < 0.2:                                # 20% of cars are changing lanes
            target = min(3, max(0, lane + rng.choice((-1, 1))))
        others_0.append({'id': i, 'pos': start - car_speed * (t - DT), 'lane': lane, 'speed': car_speed,
                         'target_lane': target})
    return ego_before, ego_after, others_0, t


mismatches = 0
unsafe_count = 0
for _ in range(N_CASES):
    case = random_case()
    ours = is_unsafe(*case)
    ref = reference_unsafe(*case)
    unsafe_count += ours
    if ours != ref:
        mismatches += 1
        if mismatches <= 5:
            print("MISMATCH:", case, "ours =", ours, "reference =", ref)

print(f"{N_CASES} random cases | unsafe: {unsafe_count} | safe: {N_CASES - unsafe_count} | mismatches: {mismatches}")
assert mismatches == 0, "is_unsafe disagrees with the reference check"
print("Random test: is_unsafe agrees with the independent check on every case")
