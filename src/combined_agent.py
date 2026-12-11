from astar_agent import (get_snapshot, successor, astar, h_distance, fallback_action, GOAL_DISTANCE, LEFT, IDLE, RIGHT, FASTER, SLOWER)

RULE = "B"     # "A" = 1-second check only;  "B" = 1-second check + trap check

def decide(dqn_action, ego_state, others):
    # Returns (final_action, reason). reason: 'accepted', 'unsafe_now', 'trap', or '...+fallback'
    root = {'ego': ego_state, 't': 0.0, 'g': 0.0}
    goal_pos = ego_state['pos'] + GOAL_DISTANCE

     # ---- Check 1: is the DQN's action safe for the next 1 second? ----
    child = successor(root, dqn_action, others)

    if child is None:
        reason = "unsafe_now"
    elif RULE == "A":
        return dqn_action, "accepted"              # Rule A: 1 second safe is enough 
    else:
     # ---- Check 2 (Rule B): from that child, can A* still reach the goal safely? ----
        plan_after, _, _ = astar(child['ego'], others, h_distance, GOAL_DISTANCE, child['t'], goal_pos)
        if plan_after is not None:
            return dqn_action, "accepted"
        reason = "trap"

     # ---- The DQN's action was rejected: ask A* what to do from where we are NOW ----
    plan, _, _ = astar(ego_state, others, h_distance)
    if plan is not None:
        return plan[0], reason

    action, _ = fallback_action(ego_state, others)                   
    return action, reason + "+fallback"


def passes_check(action, ego_state, others):
    # Rule B's check as its own function:
    # True if `action` is safe for 1 s AND A* can still find a safe plan after it
    root = {'ego': ego_state, 't': 0.0, 'g': 0.0}
    goal_pos = ego_state['pos'] + GOAL_DISTANCE

    child = successor(root, action, others)

    if child is None:
        return False

    plan_after, _, _ = astar(child['ego'], others, h_distance, GOAL_DISTANCE, child['t'], goal_pos)
    return plan_after is not None

def decide_qmask(q_values, ego_state, others):
    ranked = sorted(range(5), key=lambda a: q_values[a], reverse=True)   # actions, highest Q first

    for rank, action in enumerate(ranked, start=1):
        if passes_check(action, ego_state, others):
            return action, f"rank{rank}"

    action, _ = fallback_action(ego_state, others)
    return action, "fallback"