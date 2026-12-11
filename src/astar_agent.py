import gymnasium as gym
import highway_env
import time
import pygame
import utils
import heapq
import itertools


def get_snapshot(env, max_distance=100):
    # Return the ego car and near by car in real units (metres, m/s, lane number)
    ego = env.unwrapped.vehicle
    road = env.unwrapped.road

    # utils.show_types(ego, 'ego')
    # utils.show_types(road, 'road')

    ego_state = {
        "pos": float(ego.position[0]),
        "lane": int(ego.lane_index[2]),
        "speed": float(ego.speed),
        "speed_index": int(ego.speed_index),
    }

    other_vehicles = []

    for vehicle in road.vehicles:
        if vehicle is ego:
            continue
        if abs(vehicle.position[0] - ego_state["pos"]) <= max_distance:
            other_vehicles.append(
                {
                    "id": id(vehicle), # full id() is a valid key within one episode
                    "pos": float(vehicle.position[0]),
                    "lane": int(vehicle.lane_index[2]),
                    "speed": float(vehicle.speed),
                    "target_lane": int(vehicle.target_lane_index[2])
                }
            )

    return ego_state, other_vehicles

# Goal: predict where each nearby car will be t seconds from now..
# Return a new list of new dicts, and leave the input unchanged.
def predict_other_vehicles(others, t):
    return [{**car, 'pos': car['pos'] + (car['speed'] * t)} for car in others]

LEFT, IDLE, RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
TARGET_SPEEDS = [20.0, 25.0, 30.0]   # printed from env.unwrapped.vehicle.target_speeds
N_LANES = 4
DT = 1.0                             # seconds per planning step (1 env.step)

def speed_to_index(speed):
    # Index of the nearest target speed: same rule as highway-env's MDPVehicle.speed_to_index
    x = (speed - TARGET_SPEEDS[0]) / (TARGET_SPEEDS[-1] - TARGET_SPEEDS[0])   # 20 -> 0.0, 30 -> 1.0
    index = round(x * (len(TARGET_SPEEDS) - 1))                               # 0.0 -> 0, 0.5 -> 1, 1.0 -> 2
    return max(0, min(len(TARGET_SPEEDS) - 1, index))                                            # clip to 0..2

# test_ego_next.py
def ego_next(ego, action):
    # Predict OUR car 1 s ahead for one action. Returns a NEW dict (input unchanged).
    lane = ego['lane']
    speed_index = ego['speed_index']

    # 1. Apply the action, clipped at the road edges and at the speed limits
    if action == LEFT:
        lane = max(0, lane - 1)                                            # lowest lane is 0
    elif action == RIGHT:
        lane = min(N_LANES - 1, lane + 1)                                          # highest lane is N_LANES - 1
    elif action == FASTER:
        speed_index = min(len(TARGET_SPEEDS) - 1, speed_to_index(ego['speed']) + 1)   # start from ACTUAL speed
    elif action == SLOWER:
        speed_index = max(0, speed_to_index(ego['speed']) - 1)                        # start from ACTUAL speed
    # IDLE: nothing changes

    # 2. Move: average of current speed and target speed, for DT seconds
    target = TARGET_SPEEDS[speed_index]
    distance = (ego['speed'] + target) / 2 * DT

    # 3. Return a new dict (same idea as predict_other_vehicles)
    return {**ego, 'pos': ego['pos'] + distance, 'lane': lane, 'speed': target, 'speed_index': speed_index}

CAR_LENGTH = 5.0           # printed from env.unwrapped.vehicle.LENGTH
MARGIN_PER_SECOND = 4.25   # smallest k with k * t >= max prediction error at every t (Step 3.2 table)


# test_collision.py
def is_unsafe(ego_before, ego_after, others_0, t):
    # True if our move from ego_before (time t - DT) to ego_after (time t) gets too close to any car.
    # others_0 = the snapshot at time 0.  t = seconds since the snapshot at the END of this move.

    # 1. Lanes we occupy during this second (both lanes during a lane change)
    lanes = {ego_before['lane'], ego_after['lane']}

    # 2. Safety margin for the car AHEAD, growing with how far ahead we are planning
    margin = MARGIN_PER_SECOND * t

    # 3. Where every other car is at the start and at the end of this second
    cars_before = predict_other_vehicles(others_0, t - DT)
    cars_after = predict_other_vehicles(others_0, t)

    for car_b, car_a in zip(cars_before, cars_after):
        car_lanes = {car_a['lane'], car_a.get('target_lane', car_a['lane'])}  
        if not (car_lanes & lanes):
            continue                                  

        gap_before = car_b['pos'] - ego_before['pos']    # + means the car is ahead of us
        gap_after = car_a['pos'] - ego_after['pos']

        # Rule D: at the START of the move, a car is right beside us in a lane we will occupy
        if abs(gap_before) < CAR_LENGTH:
            return True

        # Rule A: we passed through the car (ahead before, behind after, or the reverse)
        if (gap_before >= 0) != (gap_after >= 0):
            return True
        # Rule B: car ahead, closer than a car length plus the margin
        if gap_after >= 0 and gap_after < CAR_LENGTH + margin:
            return True
        # Rule C: car behind, overlapping us
        if gap_after < 0 and -gap_after < CAR_LENGTH:
            return True

    return False                                         # no car was too close

LANE_CHANGE_COST = 0.1     # seconds; small, to avoid needless lane changes


def successor(node, action, others_0):
    # Imagine taking `action` from `node`. Return the child node, or None if it is unsafe.
    # node = {'ego': {pos, lane, speed, speed_index}, 't': seconds since snapshot, 'g': cost so far}

    # 1. Where our car will be after this 1-second step
    ego_after = ego_next(node['ego'], action)                 # hint: the action we are imagining

    # 2. Time at the END of this step (seconds since the snapshot)
    t_after = node['t'] + DT                              # hint: length of one step

    # 3. Unsafe -> no child
    if is_unsafe(node['ego'], ego_after, others_0, t_after):   # hint: the time at the END of this step
        return None

    # 4. Step cost: 1 s, plus a penalty if we actually changed lane
    cost = DT
    if ego_after['lane'] != node['ego']['lane']:              # hint: which key holds the lane?
        cost += LANE_CHANGE_COST

    return {'ego': ego_after, 't': t_after, 'g': node['g'] + cost}   # hint: this step's cost


GOAL_DISTANCE = 100.0                          # D on slide 2: plan until we are 100 m further
MAX_SPEED = TARGET_SPEEDS[-1]                  # 30 m/s, the fastest our car can go
ACTIONS = (IDLE, LEFT, RIGHT, FASTER, SLOWER)  # IDLE first: preferred when costs tie

def h_zero(node, goal_pos):
     # h = 0 -> A* becomes uniform-cost search (correctness baseline on slide 4)
    return 0.0

def h_distance(node, goal_pos):
    # remaining distance / top speed: never more than the real remaining time (admissible)
    return max(0.0, goal_pos - node['ego']['pos']) / MAX_SPEED

def extract_plan(node):
    # Walk back from the goal node to the root, collecting actions, then reverse them
    actions = []
    while node['parent'] is not None:
        actions.append(node['action'])
        node = node['parent']
    actions.reverse()
    return actions

def astar(ego_state, others_0, heuristic, goal_distance=GOAL_DISTANCE, start_t=0.0, goal_pos=None):
    if goal_pos is None:
        goal_pos = ego_state['pos'] + goal_distance
    root = {'ego': ego_state, 't': start_t, 'g': 0.0, 'parent': None, 'action': None}

    counter = itertools.count()                                     # 0, 1, 2, ... to break ties
    frontier = [(heuristic(root, goal_pos), next(counter), root)]   # entries: (f, tie-breaker, node)
    expanded = set()
    nodes_expanded = 0

    while frontier:
        _, _, node = heapq.heappop(frontier)        # the node with the SMALLEST f

        # Goal test when a node is taken OUT of the frontier (keeps A* optimal)
        if node['ego']['pos'] >= goal_pos:
            return extract_plan(node), node['g'], nodes_expanded

        # Skip a situation we have already expanded
        key = (node['t'], node['ego']['lane'], node['ego']['speed_index'], round(node['ego']['pos'], 6))
        if key in expanded:
            continue
        expanded.add(key)
        nodes_expanded += 1

        for action in ACTIONS:
            child = successor(node, action, others_0)
            if child is None:
                continue                            # unsafe -> no child

            # If this step crosses the goal, pay only for the part of the second before crossing
            if child['ego']['pos'] >= goal_pos:
                step_distance = child['ego']['pos'] - node['ego']['pos']
                remaining = goal_pos - node['ego']['pos']
                child['g'] -= DT * (1 - remaining / step_distance)

            child['parent'] = node
            child['action'] = action
            f = child['g'] + heuristic(child, goal_pos)
            heapq.heappush(frontier, (f, next(counter), child))

    return None, None, nodes_expanded               # frontier empty: no safe plan

STATS = {'decisions': 0, 'fallbacks': 0, 'no_safe_action': 0, 'nodes': 0}   # counters for the report
FALLBACK_ORDER = (SLOWER, IDLE, LEFT, RIGHT, FASTER)                        # try in this order


def fallback_action(ego_state, others):
    # Used only when A* finds no plan: pick the first action whose NEXT 1 second is safe.
    root = {'ego': ego_state, 't': 0.0, 'g': 0.0}
    for action in FALLBACK_ORDER:
        if successor(root, action, others) is not None:
            return action, True          # found a safe action
    return SLOWER, False                    # nothing is safe: slow down anyway


def astar_policy(env, obs):
    # Same shape as idle_policy(env, obs) in evaluate.py. Called once per second.
    ego_state, others = get_snapshot(env)                     # fresh snapshot every second
    plan, cost, nodes = astar(ego_state, others, h_distance)         # use the distance heuristic
    STATS['decisions'] += 1
    STATS['nodes'] += nodes

    if plan is not None:
        return plan[0]                                       # execute ONLY the first action

    STATS['fallbacks'] += 1
    action, found_safe = fallback_action(ego_state, others)
    if not found_safe:
        STATS['no_safe_action'] += 1
    return action

# Compare predicted and actual positions after 1 s
# Goal: run one real step and measure how far off the constant-velocity prediction was for each car.
def compare(predicted, actual, label):
    actual_by_id = {car['id']: car for car in actual}

    errors = []
    lane_changes = 0

    print(f"\n -- {label} --")
    for pred in predicted:
        car_id = pred['id']

        if car_id not in actual_by_id:
            print(f"car {car_id}: no longer within +-100 m, skipped")
            continue

        real = actual_by_id[car_id]

        error = real['pos'] - pred['pos'] 
        errors.append(abs(error))

        if real['lane'] != pred['lane']:
            lane_changes += 1

        print(f"car {car_id}: predicted pos={pred['pos']:.1f}  real pos={real['pos']:.1f}  "
              f"error={error:+.1f} m  lane {pred['lane']}->{real['lane']}")

    if len(errors) == 0:
        print("no cars matched")
        return

    mean_error = sum(errors) / len(errors)
    max_error = max(errors)

    print(f"matched {len(errors)} of {len(predicted)} | mean |error| {mean_error:.2f} m | "
        f"max |error| {max_error:.2f} m | lane changes {lane_changes}")





if __name__ == "__main__":
    env = gym.make("highway-v0", render_mode="human", config={
        'screen_width': 900,
        'screen_height': 350,
        'scaling': 6
    })
    env.reset(seed=1000)

    ego = env.unwrapped.vehicle
    print("LENGTH:", ego.LENGTH, " WIDTH:", ego.WIDTH)
    print("target speeds:", ego.target_speeds)

    ego_state, other_vehicles = get_snapshot(env)
    print("EGO:", ego_state)
    for vehicle in other_vehicles:
        print(vehicle)

    # print("env.unwrapped.vehicle.LENGTH -",env.unwrapped.vehicle.LENGTH)

      # ---- Step 4.1: A* on this frozen snapshot ----
    for h in (h_zero, h_distance):
        plan, cost, n = astar(ego_state, other_vehicles, h)
        print(f"{h.__name__:10} plan={plan}  cost={cost:.4f}  nodes={n}")


    predicted_1t = predict_other_vehicles(other_vehicles, 1)
    predicted_3t = predict_other_vehicles(other_vehicles, 3)
    # for vehicle in predicted_1t:
    #      print(vehicle)
    predicted_0t = predict_other_vehicles(other_vehicles, 0)

    assert len(predicted_0t) == len(other_vehicles) , "prediction changed the number of cars"

    for before, after in zip(other_vehicles, predicted_0t):
        assert after['id'] == before['id'], "cars are out of order"
        assert after["pos"] == before['pos'], f"t=0 moved car {before['id']}: {before['pos']} -> {after['pos']}"


    for before, after in zip(other_vehicles, predicted_3t):
        assert after['lane'] == before['lane'], "prediction changed a lane"
        assert after is not before, "prediction returned the same dict, not a copy"

    print("TODO 1: all sanity checks passed")

    compare(predicted_0t, other_vehicles, "self-check: t=0 vs snapshot")

    # Run the real simulator and compare 
    IDLE = 1
    # 1 real step = 1 simulated second
    obs, reward, terminated, truncated, info = env.step(IDLE)
    assert not terminated, "episode ended early (crash) - comparison not valid"
    _, other_vehicle_1 = get_snapshot(env)
    compare(predicted_1t, other_vehicle_1, "after 1s")

    for _ in range(2,4):
        obs, reward, terminated, truncated, info = env.step(IDLE)
        assert not terminated, "episode ended early (crash) - comparison not valid"
    _, other_vehicle_3 = get_snapshot(env)
    compare(predicted_3t, other_vehicle_3, "after 3s")

    print('Close the window to exit')
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        env.render()
        time.sleep(0.05)
    env.close()
