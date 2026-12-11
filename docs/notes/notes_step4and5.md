## Step 4 – A* search agent

### 4.1 A* on one frozen snapshot (done)

**Search problem (as implemented in `astar_agent.py`)**

| Part | Definition |
|---|---|
| State (node) | Our car (`pos`, `lane`, `speed`, `speed_index`), time `t` since the snapshot, cost so far `g` |
| Actions | LEFT 0, IDLE 1, RIGHT 2, FASTER 3, SLOWER 4 (highway-env codes) |
| Transition | `successor(node, action, others_0)` = `ego_next` (our car 1 s ahead) + `is_unsafe` (collision check with margin). Unsafe → no child |
| Step cost | 1 s per step, +0.1 s if the lane actually changes; on the step that crosses the goal, only the fraction of the second needed |
| Goal test | Our car ≥ snapshot position + **100 m** (`GOAL_DISTANCE`), tested when a node is taken out of the frontier |
| Heuristics | `h_zero` = 0 (uniform-cost search); `h_distance` = remaining distance ÷ 30 m/s (admissible: our speed never exceeds 30 m/s) |
| Duplicates | Closed set keyed on (t, lane, speed_index, pos rounded to 6 decimals) |

**Why the last step costs only a fraction of a second:** with whole seconds, IDLE (25+25+25+25 m) and FASTER (27.5+30+30+30 m) both need 4 steps to cover 100 m → equal cost, so A* could not prefer speeding up. With the fraction: FASTER reaches 100 m after 3.42 s, IDLE after 4.00 s.

**Unit tests (`test_astar.py`)**

| Situation | Plan | Cost | Nodes h=0 | Nodes h=dist/30 |
|---|---|---|---|---|
| No other cars | [FASTER, IDLE, IDLE, IDLE] | 3.4167 s | 66 | 4 |
| Slow car 20 m ahead in our lane | [LEFT, FASTER, IDLE, IDLE] | 3.6833 s | 41 | 9 |
| Slow cars 12 m ahead in every lane | no plan | – | 2 | 2 |

Seed 1000 real snapshot: plan [FASTER, IDLE, IDLE, IDLE], cost 3.4167 s, **44 vs 4 nodes**.

**Optimality check (`test_astar_random.py`)**
- 300 random traffic snapshots; A* cost compared with an **exhaustive search of every action sequence**.
- Plan found 299, no plan 1, **cost mismatches 0** for both heuristics.
- Nodes expanded in total: h=0 → 13,760; h=distance/30 → 1,572 (**about 8.8× fewer**).
- Test of the test: a deliberately inadmissible heuristic (distance ÷ 10) gave 13 non-optimal costs → the check can detect errors.

### 4.2 A* driving agent (done; tuning pending)

**How it drives:** every second → fresh snapshot (`get_snapshot`) → `astar(..., h_distance)` → execute **only the first action** → replan next second.

**Fallback when A* finds no plan:** try SLOWER, IDLE, LEFT, RIGHT, FASTER in that order and take the first whose next 1 s is safe; if none is safe, SLOWER anyway. Simplified version of the SAE J3016 idea of a DDT fallback towards a minimal risk condition. Limitation: in highway-env our car cannot stop (lowest target speed 20 m/s).

Fallback tests (`test_fallback.py`): 4/4 passed (no cars → SLOWER; cars 12 m ahead → SLOWER still safe; cars 10 m ahead → nothing safe, SLOWER; car close behind → IDLE).

**Validation result (seeds 600–699, 100 episodes)**

| Metric | A* |
|---|---|
| Crash rate | **20%** |
| Mean steps (max 40) | 36.65 |
| Mean distance | 1,035.84 m |
| Mean speed | 28.148 m/s |
| Mean total reward | 33.553 |
| Mean decision time | 0.339 ms |
| Decisions | 3,665 |
| No plan → fallback | 82 (2.2%) |
| Nothing safe at all | 4 |
| Mean nodes per decision | 9.5 |

**Still open**
- Why A* still crashes (diagnostic of each crash).
- Baselines (IDLE/FASTER/RANDOM) on the same validation seeds.
- Optional tuning on validation only: goal distance (60/80/100 m), margin, fallback order.

### Q&A practice – A*

**Q: Why A* and not plain uniform-cost search?**
A: Both find the cheapest plan; A* uses the heuristic to expand far fewer nodes. Measured: 1,572 vs 13,760 nodes on 300 snapshots, with identical plan costs.

**Q: Why is your heuristic admissible?**
A: It assumes driving the remaining distance at 30 m/s, the fastest our car can go (target speeds 20/25/30, never exceeded in my measurements). So it can never overestimate the remaining time.

**Q: You only trust the prediction about 1 s ahead. Why plan 3–5 s ahead?**
A: Only the first action is executed; the plan is redone every second with a fresh snapshot. Looking further ahead avoids traps that look safe for 1 s (example: slow car 20 m ahead – IDLE is safe at 1 s, unsafe at 2 s). Longer horizons get a larger safety margin.

**Q: What happens if A* finds no plan?**
A: A fallback picks an action that is safe for the next second (SLOWER first); this happened in 2.2% of decisions, and only 4 times was nothing safe.

**Q: Why does A* still crash 20% of the time?**
A: (To answer after the crash diagnostic.) Known limits: other cars' lane changes are not predicted; the car behind only gets a 5 m check; prediction errors can exceed the margin.

---

## Step 5 – DQN agent (Stable-Baselines3)

### 5.1 Setup

- Stable-Baselines3 **2.9.2**, PyTorch **2.15.0+cpu**, 8 logical CPU cores.
- Observation: `Box(-inf, inf, (5, 5), float32)` – our car + 4 nearest cars × (presence, x, y, vx, vy). Action space: `Discrete(5)` (same actions as A*).

**highway-v0 vs highway-fast-v0 (printed from each environment's config)**

| Setting | highway-v0 (test) | highway-fast-v0 |
|---|---|---|
| Lanes | 4 | 3 |
| Vehicles | 50 | 20 |
| Episode length | 40 s | 30 s |
| Simulation frequency | 15 Hz | 5 Hz |
| Policy frequency | 1 Hz | 1 Hz |

**Decision: train on highway-v0.** The fast version has different traffic and road width. My reading of the observations (consistent with the numbers, not verified in the source) is that lateral position is scaled by road width, so the same input value would mean a different lane. Training and testing on the same environment avoids this mismatch.

### 5.2 Training speed

| Setup | Speed |
|---|---|
| 1 simulator | 4.2 steps/s (1,000 steps in 238.7 s) |
| 4 parallel simulators (`SubprocVecEnv`) | 16.7 steps/s (2,000 steps in 119.7 s) |

The almost exact 4× speed-up shows the simulator, not the neural network, is the bottleneck. In the real runs the average was lower (about 8 steps/s).

### 5.3 Training

**Hyperparameters** (from the highway-env documentation example, plus seed and parallel settings)

| Setting | Value | Meaning |
|---|---|---|
| Network | MLP [256, 256] | 25 inputs → 256 → 256 → 5 Q-values |
| learning_rate | 5e-4 | size of each weight update |
| buffer_size | 15,000 | replay buffer capacity |
| learning_starts | 200 | steps collected before training |
| batch_size | 32 | experiences per update |
| gamma | 0.8 | discount (mostly the next few seconds count) |
| train_freq / gradient_steps | 1 / −1 | one update per collected step |
| target_update_interval | 50 | target network refresh |
| Exploration | SB3 defaults; observed `exploration_rate` 0.05 from about 10% of training |
| Seeds | training 10000+ (run 1), 20000+ (continuation) – separate from validation and test |

**Run 1 (0 → 50k steps):** about 6,143 s ≈ 1 h 43 min. Training progress (average over recent training episodes):

| Training steps | ep_len_mean | ep_rew_mean |
|---|---|---|
| ~13,000 | 20.1–21.3 | 17.9–19.1 |
| ~36,700 | 26.4–26.7 | 24.2–24.4 |
| ~49,500 | 28.6–29.9 | 26.5–27.8 |


| Run | Steps | Episodes | Steps per episode | Time | Speed |
|---|---|---|---|---|---|
| 1 (0 → 50k) | 49,942 | 2,356 | 21.2 | 1.73 h | ~8 steps/s (other programs running) |
| 2 (50k → 250k) | 199,943 | 6,535 | 30.6 | 3.41 h | ~16.3 steps/s |

Source: SB3 monitor logs (`logs/<run>/*.csv`), read with `read_training_logs.py`; run 1 cross-checked against the terminal (6,143 s).

### 5.4 Validation results (seeds 600–699, 100 episodes each)

| Model | Crash rate | Steps | Distance | Speed | Reward |
|---|---|---|---|---|---|
| DQN 50k | 55% | 31.79 | 932.5 m | 29.21 m/s | 29.91 |
| DQN 150k | 42% | 31.17 | 910.2 m | 29.08 m/s | 29.89 |
| **DQN 250k** | **32%** | **33.31** | **977.2 m** | 29.04 m/s | **31.65** |
| A* (reference) | 20% | 36.65 | 1,035.8 m | 28.15 m/s | 33.55 |

- The 50k result reproduced exactly when re-evaluated → the evaluation is deterministic and consistent.
- More training reduced crashes (55% → 42% → 32%) without reducing speed.
- **Selected model: DQN 250k** (chosen on validation seeds only; test seeds untouched).
- Still improving at 250k → more training may help (optional, before the Nov 29 freeze).

### Q&A practice – DQN

**Q: What does your DQN learn?**
A: A Q-value for each of the 5 actions: the expected total (discounted) reward of taking that action in the current situation. It drives by picking the action with the highest Q-value.

**Q: What is the learning target?**
A: reward + γ × (highest Q-value in the next situation), using the target network. After a crash there is no future, so the target is just the reward.

**Q: Why the replay buffer and the target network?**
A: Consecutive steps are very similar; training on random samples from a buffer is more stable. The target network is a slowly refreshed copy used for the targets, so the network is not chasing a target that moves with every update.

**Q: What does γ = 0.8 mean?**
A: A reward 1 s away counts 80%, 2 s away 64%, 5 s away about 33% – the agent mainly cares about the next few seconds.

**Q: How do you know it learned?**
A: Training episodes got longer (about 20 → 29 steps), and on fixed validation seeds the crash rate fell from 55% (50k) to 42% (150k) to 32% (250k).

**Q: Why Stable-Baselines3 instead of your own implementation?**
A: A tested implementation of the same algorithm; it removes the risk that a hidden bug, not the method, explains the results, and fits the project timeline. Described in the report as "trained with Stable-Baselines3".

**Q: Why train on highway-v0 and not the faster version?**
A: The fast version has 3 lanes, 20 cars and a different observation scaling, so it is a different task. With 4 parallel simulators, training on highway-v0 was affordable.

**Q: Why does the DQN crash more than A*?**
A: (Hypotheses, not verified.) It sees only the 4 nearest cars and few behind it, while A* sees every car within ±100 m; it optimises reward (which values speed) rather than guaranteeing safety; and it was trained for a limited number of steps.