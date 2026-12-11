Observation: What is the shape of obs? What does each row mean, and what does each column mean? (Hint: print env.unwrapped.config["observation"].)
Actions: How many actions are there? What does each number mean? (Hint: look at env.unwrapped.action_type.actions.)
Reward: What range of values do you see? What seems to raise or lower it? (Hint: print info and look for reward-related keys.)
Episode end: What ended your episode, a crash or the time limit? How many steps did it last?
Config: Print env.unwrapped.config. Find the settings for number of lanes, number of other vehicles, and episode duration.

----------------------------------------------------------------

# Step 1 — Exploring highway-env (highway-v0)

## Q1. Observation
The agent observes a **Kinematics** observation: a 5 × 5 array.

- **Rows = vehicles.** Row 0 is the ego vehicle (our car); rows 1–4 are up to
  4 of the closest other vehicles within the perception distance (200 m),
  sorted by distance. Vehicles more than about 10 m behind the ego are NOT
  included (`see_behind = False`). Unused rows are filled with zeros.
- **Columns = features:** `presence`, `x`, `y`, `vx`, `vy`.
  - `presence`: 1 if a real vehicle occupies the row, 0 if the row is empty.
  - `x`: longitudinal position (along the road).
  - `y`: lateral position (across the road, i.e. which lane).
  - `vx`: longitudinal speed. `vy`: lateral speed (non-zero during lane changes).
- **Ego row is absolute; other rows are relative to the ego vehicle.**
  Positive `x` = ahead, negative `x` = behind (only up to ~10 m behind);  `y = 0` = same lane,
  negative = lanes to the left, positive = lanes to the right;
  negative `vx` = slower than the ego vehicle.
- **Values are normalized and clipped** to [-1, 1]: x over ±200 m, y over ±16 m
  (4 lanes × 4 m), vx and vy over ±80 m/s; `presence` is not rescaled. Example from my first
  observation: ego `vx = 0.3125` → 0.3125 × 80 m/s = 25 m/s (the default start
  speed); ego `y = 0.75` → rightmost of 4 lanes (lanes at 0, 0.25, 0.5, 0.75).

## Q2. Actions
Discrete meta-actions (5): the agent chooses *what* to do, and a built-in
controller handles steering and throttle.

| Index | Action     | Effect                         |
|-------|------------|--------------------------------|
| 0     | LANE_LEFT  | Change to the left lane        |
| 1     | IDLE       | Keep current target lane and target speed |
| 2     | LANE_RIGHT | Change to the right lane       |
| 3     | FASTER     | Target speed = one level above the current actual speed (max 30 m/s) |
| 4     | SLOWER     | Target speed = one level below the current actual speed (min 20 m/s) |

Speed levels are [20, 25, 30] m/s. The new level is computed from the car's
actual speed rounded to the nearest level. The car then approaches the target
gradually: after one step it has made about 83% of the change (e.g. 20 → ~24.1 m/s).

An action that is impossible in the current state (e.g. LANE_RIGHT in the
rightmost lane) has no effect.

## Q3. Reward
Each step's reward combines four components, reported in `info["rewards"]`
as indicators between 0 and 1:

- `collision_reward`: 1 if a collision occurred (negative weight → penalty)
- `high_speed_reward`: scales with speed inside the range [20, 30] m/s
  (`reward_speed_range`); 0 below 20 m/s, maximum at 30 m/s and above
- `right_lane_reward`: lane / (lanes − 1): 0 in lane 0 (top), 1 in lane 3 (bottom, "right-most") 
    <!-- lane / max(len(neighbours) - 1, 1) -->
- `on_road_reward`: 1 while the car stays on the road; the final reward is multiplied by it
    <!-- reward *= rewards["on_road_reward"] -->

The weighted sum (weights: collision −1, right lane 0.1, high speed 0.4) is
mapped from [−1, 0.5] to [0, 1] per step. In practice, the reward is close to 1
when driving fast in the right lane without crashing and drops when slowing down.
A crash step still gives 0 to 0.33, not a negative reward (e.g. 1.000 at step 9
vs. 0.067 on the crash step in my random run). The main cost of a crash is that
the episode ends and no further reward is collected.

**Key observation:** the reward encourages speed, but speed increases
crash risk. FASTER had the highest average reward per step (0.863) but
survived only 7 steps. Total reward and survival matter more than
per-step reward.

## Q4. Episode termination  --- NEED VERIFICATION
- `terminated = True`: the episode ended because of an event (a collision;
  `info["crashed"] = True`).
- `truncated = True`: the time limit was reached.
- My random run ended at step 11 (12 steps) due to a crash.
- **Not all crashes are the ego vehicle's fault:** in the IDLE run, a vehicle
  from behind hit our car. Other vehicles follow simple driving models (IDM
  for car-following, MOBIL for lane changes) and can collide with a slower
  ego vehicle. The crash metric counts every collision.

## Q5. Configuration (defaults)
| Setting          | Value | Meaning                                  |
|------------------|-------|------------------------------------------|
| lanes_count      | 4     | Number of lanes                          |
| vehicles_count   | 50    | Number of other vehicles                 |
| duration         | 40    | Episode length in seconds                |
| policy_frequency | 1     | Decisions per second                     |

→ Maximum episode length = 40 s × 1 decision/s = **40 steps**.

## Simple-policy experiments (seed = 0)
| Policy | Steps survived (max 40) | Avg reward/step | Crashed |
|--------|-------------------------|-----------------|---------|
| IDLE   | 13                      | 0.805           | Yes     |
| FASTER | 7                       | 0.863           | Yes     |
| RANDOM | 15                      | 0.742           | Yes     |

All simple policies crash by step 15 of 40 (within the first 40% of the
episode), so driving well requires actual decision-making.

## Reproducibility (seeding)
- `env.reset(seed=s)` fixes the traffic; `env.action_space.seed(s)` fixes
  random action choices. Both are needed for repeatable results.
- With neither seed, RANDOM survived 7 steps; with only the traffic seed
  (`reset(seed=0)`), two runs gave 12 and 36 steps. With both seeds it gave
  15 steps every time.
- With both, repeated runs give identical results (verified).
- **Conclusion:** one episode is not a reliable comparison. All agents will
  be evaluated on the same 100 seeds (1000–1099), separate from any seeds
  used for training.

  ----------------------------------------------------------------------------------------------------

# Step 2 — Evaluation harness and baseline results

## The harness
- `run_episode(env, policy, seed)`: runs one episode with any policy and
  returns its measurements as a dictionary.
- `evaluate(policy, name, n_episodes=100, seed_start=1000)`: runs the policy
  on seeds 1000–1099 and returns a table (one row per episode).
- `summarize(df)`: averages the table into one summary row per policy.
- Every policy has the same interface: `policy(env, obs) -> action`, so the
  same harness will evaluate A*, DQN and the combined agent.
- All policies face the **same 100 traffic situations** (same seeds), which
  makes the comparison fair.

## Metrics (per episode)
| Metric             | How it is computed                                   |
|--------------------|------------------------------------------------------|
| steps              | Number of decisions before the episode ended (max 40) |
| crashed            | `info["crashed"]` on the last step                    |
| total_reward       | Sum of the step rewards                               |
| avg_speed          | Mean of `info["speed"]` (m/s), speed at the end of each step |
| distance           | Sum of `info["speed"]` × 1 s; approximate metres (uses end-of-step speed) |
| avg_decision_time  | Mean time per policy call (`time.perf_counter()`)     |

## Verification
`run_episode` reproduced the Step 1 single-episode results exactly
(seed 0: IDLE 13, FASTER 7, RANDOM 15 steps), and the 5-episode averages
were checked by hand.

## Baseline results (100 episodes each, seeds 1000–1099)
| Policy | Crash rate | Mean steps | Mean distance (m) | Mean speed (m/s) | Mean total reward | Decision time (ms) |
|--------|------------|------------|-------------------|------------------|-------------------|--------------------|
| IDLE   | 94%        | 20.68      | 509.1             | 24.44            | 16.60             | 0.001              |
| FASTER | 100%       | 10.14      | 293.3             | 28.55            | 8.95              | 0.001              |
| RANDOM | 99%        | 14.11      | 330.3             | 23.78            | 10.73             | 0.021              |

## Observations - NEED VERIFICATION SPECIAlly for 4th step
1. **IDLE is the strongest baseline.** It has the lowest crash rate (94%) and
   the highest survival, distance and total reward. It survives the full 40
   steps in 6% of episodes (RANDOM in 1%, FASTER never).
2. **The single-episode ranking was wrong.** With seed 0 alone, RANDOM
   (15 steps) looked better than IDLE (13 steps). Over 100 episodes, IDLE is
   clearly better (20.7 vs. 14.1 mean steps). One episode is not a reliable
   comparison.
3. **The "best" policy depends on the metric.** FASTER has the highest speed
   (28.6 m/s) but crashes in every episode and survives half as long as IDLE.
4. **Speed vs. safety trade-off:** driving faster without reacting to traffic
   leads to earlier crashes. FASTER averages 28.6 m/s rather than 30 m/s
   because the speed approaches 30 m/s gradually (about 29.1 m/s after the
   first step) and the average also includes the slowdown on the crash step.
5. **All three are open-loop baselines.** They ignore the observation, so they
   cannot react to traffic. This explains the 94–100% crash rates.
6. **Decision times are effectively zero** (≤ 0.021 ms). This is the lower
   bound for comparing the decision time of A* and DQN.

## Targets for the agents
- **Useful:** crash rate well below 94% and mean steps well above 20.7
  (the IDLE baseline).
- **Good:** survive most of the 40 steps while keeping speed near
  28–30 m/s.

## Files
- `results/idle.csv`, `results/faster.csv`, `results/random.csv`
  (per-episode results)
- `results/baseline_summary.csv` (the summary table above)

# Step 3.1 — Snapshot of the traffic (A* world model)

## Purpose
A* needs real positions and speeds (metres, m/s, lane numbers) rather than
the normalized observation. `get_snapshot(env, max_distance=100)` reads them
directly from the simulator:
- ego vehicle: `env.unwrapped.vehicle`
- all vehicles: `env.unwrapped.road.vehicles`
- the ego vehicle is skipped with `vehicle is ego` (object identity)
- only vehicles within ±100 m (longitudinally) are kept

**Assumption:** A* has exact positions and speeds of nearby vehicles
(perfect perception). Real vehicles have noisy sensors.

## Snapshot at reset (seed = 1000)
| Vehicle | x (m) | Lane | Speed (m/s) | Gap to ego (m) |
|---------|-------|------|-------------|----------------|
| Ego     | 180.5 | 0    | 25.0        | —              |
| Car A   | 200.1 | 2    | 22.4        | +19.6          |
| Car B   | 221.7 | 1    | 21.8        | +41.2          |
| Car C   | 244.6 | 0    | 23.6        | +64.1          |
| Car D   | 267.1 | 3    | 24.0        | +86.7          |

## Q1. Lane numbering
- Lane 0 is the **top** lane on screen; lane 3 is the bottom lane.
- `LANE_LEFT` **decreases** the lane number; `LANE_RIGHT` **increases** it.
- At the edges, an impossible action is **ignored**: `LANE_LEFT` in lane 0
  (or `LANE_RIGHT` in lane 3) does nothing. The car keeps its lane; it
  does not crash.
- **Implication for A\*:** the successor function must keep the lane
  unchanged for these edge cases.

## Q2. Speed
- Ego speed = **25.0 m/s**, matching the value decoded from the
  normalized observation in Step 1.
- `speed_index = 1` → middle level of `target_speeds = [20, 25, 30]` m/s.
  FASTER → index 2 (30 m/s); SLOWER → index 0 (20 m/s).

## Q3. Vehicle ahead in the ego lane
- Car C is in the ego lane (lane 0), **64.1 m ahead**.
- Car C is **1.4 m/s slower** (23.6 vs. 25.0 m/s).
- Vehicle length = 5 m, so the cars touch when the centre-to-centre gap
  reaches 5 m:
  time to contact = (64.1 − 5) / 1.4 ≈ **42 s**
- Under a constant-speed, same-lane prediction, IDLE would therefore
  **not** reach Car C within the 40-second episode.

## Key finding: the simple prediction was wrong
- At reset (seed 1000), a constant-speed, same-lane prediction expected the
  ego vehicle (IDLE) to reach Car C only after ~42 s, i.e. no crash within
  the 40-second episode.
- In the Step 2 harness, **IDLE crashed after 12 steps on seed 1000.**
- **Observed cause** (diagnostic run printing the vehicle ahead each step):
  the vehicle ahead in lane 0 stayed the same vehicle (Car C) throughout,
  but it **braked** from 23.6 m/s to about 19.3 m/s within 4 seconds and
  stayed near 19.5–20 m/s. The reason for Car C's braking is not yet confirmed:
  under IDM, a car brakes when its leader in the same lane is slower or closer
  than the desired gap (10 m + 1.5 s × speed ≈ 45 m at 23.6 m/s).
  [To check: print Car C's leader in lane 0 (gap and speed) at step 0.]
  The ego vehicle kept 25 m/s, so the gap closed
  at about 5 m/s instead of 1.4 m/s:
  64.1 m (step 0) → 7.8 m (step 11) → collision (step 12).
  Check: (64.1 − 5) / ~5.3 ≈ 11–12 s, matching the observed crash.

| Step | Gap (m) | Car C speed (m/s) | Ego speed (m/s) |
|------|---------|-------------------|-----------------|
| 0    | 64.1    | 23.6              | 25.0            |
| 1    | 61.2    | 20.9              | 25.0            |
| 2    | 56.6    | 19.9              | 25.0            |
| 4    | 45.6    | 19.3              | 25.0            |
| 8    | 23.4    | 19.7              | 25.0            |
| 11   | 7.8     | 20.0              | 25.0            |
| 12   | crash   |                   |                 |

### Implications for A*
1. A constant-velocity prediction is only reliable for a few seconds: here
   it was wrong within 1 s (Car C was already at 20.9 m/s).
2. A* must **replan every step** with a fresh snapshot. At step 2, a new
   prediction would have given contact in ~10 s, enough time to slow down
   or change lanes.
3. A **safety-gap penalty** in the A* cost helps absorb sudden braking
   that cannot be predicted.
4. Prediction error is a key limitation to discuss in the report.

### Note on vehicle IDs
`id(vehicle)` is a memory address: it is stable within one run (used to
confirm that the vehicle ahead never changed) but differs between runs, so
it must not be used to compare vehicles across runs.

## Q4. Position in traffic
- All nearby vehicles are **ahead** of the ego vehicle; none are within
  100 m behind.
- Immediate risk comes from **slower vehicles ahead** and **vehicles
  changing into the ego lane**, not from behind. Faster vehicles can still
  arrive from beyond 100 m later, so the snapshot is refreshed every step.

## Q5. Vehicle size
- `LENGTH` = **5.0 m**, `WIDTH` = **2.0 m**
  (diagonal = √(5² + 2²) ≈ 5.39 m).
- The collision check in Step 3.4 uses the length: two vehicles in the
  same lane collide when their centre-to-centre gap is below 5 m.

## Display settings used while developing
- `screen_width = 900`, `screen_height = 350`, `scaling = 6`
  → about 150 m of road visible (display only; no effect on the simulation).
- The pygame window must keep processing events (`pygame.event.get()`)
  or Windows marks it "Not Responding"; `input()` blocks event handling.


----------------------------------------------

**Prediction accuracy (Step 3.2).** The constant-speed, constant-lane prediction was
measured on 10 validation seeds (600–609), with the ego car driving IDLE and all cars
within ±100 m (40 car observations at 1–3 s, 32 at 4 s). Mean position error was
0.67 m at 1 s, 2.13 m at 2 s, 4.00 m at 3 s and 6.03 m at 4 s (max 2.84, 7.77, 11.80
and 16.89 m). Errors were essentially all in one direction: cars ended up behind their
predicted position. For a car ahead of the ego, this means the prediction overestimates
the gap, which is the unsafe direction. About 10% of cars changed lane within 3 s.

**Robustness check.** Repeating the measurement with the ego driving FASTER and RANDOM
gave nearly the same mean error (2.04–2.13 m at 2 s, 4.00–4.14 m at 3 s), identical
maximum errors, and the same one-directional bias. Differences at 3–4 s reflect
different numbers of surviving episodes (24–40 car observations), not the policy.

**Decision.** A* replans every step and trusts the prediction about 1 s ahead; for
longer horizons it requires a gap margin to the car ahead that grows with time.

**Limitations.** The 40 observations come from only 10 episodes, so they are not
independent; the measurement will be repeated with A* driving (Step 4.2).

---------------------------

Step 3.3 – successor (done). ego_next, is_unsafe and successor passed their unit tests (12, 14 and 8 cases). is_unsafe agreed with an independent reference check on 100,000 random scenarios (0 mismatches), and 4 deliberately injected bugs were each caught by the tests. On the real simulator (validation seeds 600–699, random actions, 1,256 decisions), the ego model predicted lane and speed level correctly in all 1,160 non-crash steps; position error was at most 0.023 m without a lane change and 0.46 m with one. The one-step safety check flagged 94 of 96 crashes beforehand (2 missed) and flagged 14% of all steps, which reflects a deliberately cautious margin.

"Under random driving on 100 validation episodes, the one-step safety check flagged 94 of 96 crashes before they occurred."

Step 4.1 – A* on a frozen snapshot (done). Goal: 100 m ahead. Cost: seconds (1 s per step, only the needed fraction of the last step, +0.1 s per lane change). Unsafe children are pruned by is_unsafe.

Unit tests: no traffic → [FASTER, IDLE, IDLE, IDLE], cost 3.4167 s; blocked lane → changes lane first, cost 3.6833 s; every lane blocked → no plan. Both heuristics gave identical costs.
Optimality: on 300 random snapshots, A* with h = 0 and with h = distance ÷ 30 m/s returned the same cost as an exhaustive search of all action sequences (0 mismatches). A deliberately inadmissible heuristic (÷ 10) produced 13 non-optimal plans, so the test can detect errors.
Efficiency: h = distance ÷ 30 expanded 1,572 nodes in total versus 13,760 for h = 0 (about 8.8× fewer). On the seed-1000 snapshot: 4 vs 44 nodes, same plan.

Step 4.2 – A* agent, validation (seeds 600–699, 100 episodes). Crash rate 20%, mean 36.65 of 40 steps, about 1,036 m, 28.1 m/s, reward 33.6, 0.34 ms per decision (about 9.5 nodes). A* found no plan in 2.2% of decisions; the fallback found a safe action in all but 4. Baselines on the same seeds are still to be run; crash causes are still to be analysed.

Step 5 – DQN (SB3), validation. Trained 50,000 steps on highway-v0 (4 parallel environments, about 1 h 42 min). The training curve rose from about 20 to about 29 steps per episode. On seeds 600–699: 55% crashes, 31.79 steps, 932 m, 29.2 m/s, reward 29.9. It is faster than A* (28.1 m/s) but crashes far more (A*: 20%).

decide takes the DQN's proposed action and checks it with A*. Under Rule A, the action is accepted if the next 1 second is safe. Under Rule B, it must also leave a safe way to reach the goal, which catches actions that are safe now but lead into a trap. If the action is rejected, A*'s own first action is used, or the fallback if A* has no plan. The reason for every override is recorded.

### Step 6 – How the combined agent decides (Rule A and Rule B)

**The idea in one sentence:** the DQN drives, and A* acts as a safety supervisor that can
take over the steering when it predicts trouble.

**An everyday picture:** a learner driver (the DQN) with a driving instructor (A*) in the
passenger seat. The learner chooses what to do; the instructor only steps in when they see
danger. Rule A and Rule B are two kinds of instructor.

---

**Every second, the same three steps happen:**

1. **The DQN proposes an action** (for example "speed up"), based on what it learned in training.
2. **A* checks the proposal** – this is where Rule A and Rule B differ (below).
3. **Accept or take over:**
   - If the proposal passes the check → the car does what the DQN proposed.
   - If it fails → A* plans from the car's current position and the car does the first
     action of A*'s plan. Only if A* cannot find any safe plan, a simple fallback is used
     (slow down if that is safe, otherwise another safe action, otherwise slow down anyway).

---

**Rule A – the short-sighted instructor**

- Asks one question: *"If we do this, will we be safe one second from now?"*
- Yes → accept. No → take over.
- **Catches:** actions that are dangerous right away (for example speeding up when a slow car
  is just ahead).
- **Misses:** actions that look fine for one second but leave no way out afterwards.

**Rule B – the far-sighted instructor**

- Asks two questions:
  1. *"Will we be safe one second from now?"* (the same as Rule A), and
  2. *"From where we would be after that second, is there still a safe way to keep driving
     forward?"* – A* searches for a safe plan starting from that future position.
- Accept only if both answers are yes; otherwise take over.
- **Catches:** everything Rule A catches, **plus traps** – actions that are safe now but lead
  into a situation where every option is dangerous.
- **Cost:** it checks more, so it may take over more often (possibly a bit slower driving) and
  needs more computation per decision.

---

**Example (one of our tests):** a slow car is 20 m ahead in our lane (20 m/s; we drive 25 m/s),
and the DQN proposes "keep going" (IDLE).

| | One second later | After that | Decision |
|---|---|---|---|
| Rule A | 15 m gap – safe | not checked | **accept** IDLE |
| Rule B | 15 m gap – safe | no safe continuation (too close by the next second, too late to change lane) → a trap | **take over**: change lane left now |

---

**Why we test both:** Rule B is the main design (slide 3: "A* looks a few seconds ahead and
overrides it if a crash is predicted"). Rule A is a simpler comparison (an *ablation*): running
both shows whether looking further ahead really prevents more crashes, and what it costs in
speed, number of take-overs and decision time.

**What we measure for each rule (validation seeds 600–699):** crash rate, distance, speed,
reward, decision time, how often A* took over, and why (unsafe right away vs. trap vs.
fallback needed).


------------------------------------------------------

### Step 6.3 – My predictions (written before the runs)

| Question | Rule A guess | Rule B guess | Why I think so |
|---|---|---|---|
| Crash rate (DQN alone 32%, A* alone 20%) | __approx 30_ % | _15__ % | DQN + A* safety checks|
| Speed (A* 28.1, DQN 29.0 m/s) | _28__ m/s | _27__ m/s | |
| How often A* overrides the DQN | __32_ % | _50__ % | |
| Which rule will crash less, and by how much? | | | |   - Rule B will crash less by 80%

**Actual results (fill in after the runs):**

| Question | Rule A | Rule B | What surprised me? |
|---|---|---|---|
| Crash rate | | | |
| Speed | | | |
| Override rate | | | |
| Reasons for overrides | | | |

-----------------------------------------------------------------
## Step 7 — T3: Shield during training

### 7.0 Where T3 fits

| Agent | DQN model used | What A* does | Retrained? |
|---|---|---|---|
| DQN alone | plain DQN, 250k | nothing | no |
| T1 (override, Rule B) | plain DQN, 250k | checks the DQN's action at run time, replaces it if unsafe | no |
| T2 (Q-masking) | plain DQN, 250k | picks the DQN's best action that passes the check | no |
| **T3 (shield in training)** | **new DQN, 250k, trained with the shield** | **checks and replaces actions during training and adds a penalty** | **yes** |

Plain DQN training progress (validation seeds 600–699, DQN alone):

| Checkpoint | Crash rate |
|---|---|
| 50k | 55% |
| 150k | 42% |
| 250k | 32% (977 m, 29.04 m/s, reward 31.65) |

- Training reduced crashes 55% → 32% (learning).
- Adding A* at run time (T1/T2) reduced them further to 4% / 3% with the same weights (no retraining).
- T3's question: if the DQN trains with the shield, does it learn to propose fewer unsafe actions?

### 7.1 highway-env reward (highway-v0 defaults)

| Term | Config key | Value | Meaning |
|---|---|---|---|
| Collision | collision_reward | −1 | when the ego crashes |
| Speed | high_speed_reward | 0.4 | × speed scaled from [20, 30] m/s to [0, 1] |
| Right lane | right_lane_reward | 0.1 | × lane index ÷ (lanes − 1); rightmost lane = full 0.1 |
| Normalization | normalize_reward | True | normalized = (raw + 1) ÷ 1.5, so values lie in [0, 1] |

| Situation in one step | Raw | Normalized |
|---|---|---|
| Normal driving | 0 to 0.5 | 0.67 to 1.0 |
| Crash | −1 to −0.5 | 0 to 0.33 |
| Collision term alone | −1 | 0.67 of the scale |

Cross-check: A* earned 35.7 reward in about 39.4 steps, about 0.91 per step, inside the normal range.

### 7.2 How the shield penalizes the DQN

1. The DQN proposes an action (greedy, or random during ε-exploration).
2. The wrapper runs `decide()` (Rule B: 1 s check + trap check with A*).
3. If it was overridden, the safe action runs and the wrapper subtracts PENALTY from that step's reward.
4. SB3 stores (s, proposed action, reward − PENALTY, s′). The swap is invisible to SB3.

Worked example: the DQN proposes LEFT, the shield runs SLOWER, and the env gives 0.84. Stored: (s, LEFT, 0.84 − 0.5 = 0.34, s′).

### 7.3 Decision: PENALTY = 0.5

| Option | Value | Reason for/against |
|---|---|---|
| No penalty (Alshiekh option 2) | 0 | DQN gets no signal that the proposal was unsafe |
| **Chosen** | **0.5** | cancels most of a normal step (0.67–1.0); less than the collision term (0.67) because no crash happened |
| Collision-equivalent | 0.67 | also defensible; treats an override like a crash |

- Literature: Alshiekh et al. (2018) only require a punishment for the proposed action; no value is given. Values depend on each paper's reward scale.
- Why any value > 0 works: the overridden and safe actions lead to the same s′, so their Bellman targets differ by exactly PENALTY. The size sets signal strength, not direction.
- Scale (rough estimate): γ = 0.8 → horizon ≈ 5 steps → Q ≈ 0.91 × 5 ≈ 4.5. One override ≈ 11% of Q. A crash loses ≈ 4.5 → about 9× worse than one override.

### 7.4 Decision: train T3 with the shield from step 0

| Stage | Plain DQN (done) | T3 |
|---|---|---|
| 1: 50k from scratch | train_dqn.py | train_t3_stage1.py = train_dqn.py + shield |
| 2: 200k more | continue_dqn.py | train_t3.py, loads T3's own 50k model |
| Total | 250k | 250k |

- Same hyperparameters, seeds, 4 parallel environments and two-stage schedule. The only difference is the shield, from the first step.
- Rejected alternative: warm start (the shared unshielded 50k model, then 200k shielded). It answers a different question (adding a shield mid-training) and would probably understate the shield's effect, because the first 20% of training would be unshielded.
- Cost: actual training time 1.49 h (stage 1) + 3.80 h (stage 2) = 5.29 h, vs 5.14 h for the plain DQN. Training speed varied between ~7 and ~17 steps/s for both DQNs with PC load, so the time difference does not measure the shield's cost.

### 7.5 Smoke test (2,000 steps, before the full run)

| Check | Result |
|---|---|
| Runs inside SB3 with 4 processes | yes, no errors; 0.07 h |
| Speed with the shield | ≈ 8.8 steps/s in the smoke test; speeds varied 7–17 steps/s during training for both DQNs (PC load), so no fair speed comparison |
| Shield log (10 episodes) | all 40 steps, 1–9 overrides each, 0 crashes |

- The smoke test used the warm-start setup and was deleted. It only verified that the code runs and logs correctly; its numbers are not results.
- SB3's make_vec_env applies Monitor first, then our ShieldWrapper on top (verified in the current SB3 source, env_util.py; assumed the same in the installed 2.9.2). So ep_rew_mean and monitor.csv show highway-env's true reward without the penalty. Override counts are logged separately in shield_*.csv.

### 7.6 Limitations

- The DQN never sees the true outcome of an unsafe proposal; s′ comes from the safe action. So the shield must stay on at deployment (Alshiekh et al.).
- PENALTY was not tuned (time). A sensitivity check (0 vs 0.5) is future work.
- Risk: a penalty may make the DQN timid (more SLOWER/IDLE). Watch speed and distance in the T3 results.
- One training run per agent (one seed) because of time, so differences between training runs are not measured.

### 7.7 Results (to fill in after training)

| Agent | Crash % | Distance (m) | Speed (m/s) | Reward | Overrides |
|---|---|---|---|---|---|
| Plain DQN alone | 32% | 977 | 29.04 | 31.65 | – |
| T1 (plain DQN + shield at run time) | 4% | 1,062 | 27.15 | 34.9 | 33.1% |
| T3 with the shield | 1% (95% CI 0.2–5.4%) | 1,098 | 27.58 | 35.95 | 3.8% (150 / 3,975) |
| T3 without the shield | 20% (95% CI 13.3–28.9%) | 1,013 | 28.00 | 33.0 | – |

- Main T3 finding: overrides fell from 33.1% (T1, plain DQN) to 3.8% (T3) with the same checker and seeds. The shield-trained DQN learned to propose actions A* accepts.
- T3's crash rate (1%) is not significantly different from A* (2%), T1 (4%) or T2 (3%): 95% CIs overlap with 100 episodes. All are clearly below the plain DQN (32%, CI 23.7–41.7%).
- T3's speed (27.58 m/s) ≈ A* (27.65); the hypothesis "combined agents are faster than A*" is still not supported.
- Reasons: 194 decisions flagged, 150 actions changed. The 44 unchanged (verified by counting): 41 trap+fallback and 3 unsafe_now+fallback, all with the DQN proposing SLOWER. The fallback tries SLOWER first, so in trap cases it kept SLOWER; in the 3 unsafe_now cases no action was safe and the fallback returned SLOWER as the last resort ("no safe action" moments, the 20 m/s minimum-speed limitation).
- Reproducibility: a second run on the same seeds gave identical results (only decision time differs).
- T3 alone crashes less than the plain DQN alone (20% vs 32%), but with 100 unpaired episodes the difference is borderline (z-test p ≈ 0.05, Fisher's exact p ≈ 0.08); paired test pending.
- The shield remains essential: T3 crashes 1% with it, 20% without it. Consistent with Alshiekh et al. (shield must stay active after training).

### 7.8 Q&A practice

**Q: What is the reward function?**
A: highway-env's default: −1 for a collision, up to 0.4 for speed (scaled 20–30 m/s), up to 0.1 for the right lane, normalized to [0, 1] by (r + 1) ÷ 1.5.

**Q: How do you penalize the DQN when the shield overrides it?**
A: The wrapper subtracts 0.5 from that step's reward, and SB3 stores it with the action the DQN proposed, not the one that ran.

**Q: Why 0.5?**
A: The literature gives no value. 0.5 cancels most of a normal step's reward but is less than a collision, since no crash happened. Any value above 0 teaches the right direction, because both actions lead to the same next state and their targets differ by exactly the penalty.

**Q: Then why not 100?**
A: Very large penalties dominate the reward. The DQN may avoid anything near a shield intervention and become overly cautious. Keeping it within the env's own reward scale avoids that.

**Q: Does the DQN learn that the unsafe action would crash?**
A: No. It only learns that the action is worse by the penalty. That's why the shield stays on, and why we also test T3 without the shield.

**Q: Is the comparison between T3 and the plain DQN fair?**
A: Yes. Both use identical hyperparameters, seeds, environments and a 250k-step budget in the same two stages. The only difference is that T3 trains with the shield on from the first step.

**Q: Why didn't you retrain the DQN for T1 and T2?**
A: T1 and T2 only filter the DQN's actions at run time, so the plain 250k model is used as-is. Only T3 changes training.

**Q: Did the plain DQN actually improve with training?**
A: Yes: crashes fell from 55% at 50k to 42% at 150k and 32% at 250k. Adding the A* shield at run time cut that to 3–4% without retraining.

**Q: Why is T3 different from T1?**
A: T1 shields a DQN trained without a shield. T3 trains with the shield, so the DQN sees the penalty and should learn to need fewer overrides.

**Q: Is the logged training reward the true reward or the penalized one?**
A: The true one. In SB3's make_vec_env, Monitor sits inside our wrapper (checked in the current SB3 source), so it records the reward before the penalty. Overrides are logged separately.

### Decision: replicate training runs (2026-11-27)
- Each DQN (plain and T3) is trained 3 times with different training seeds: 10000/20000 (run 0, done), 11000/21000 (run 1), 12000/22000 (run 2) for stage 1 / stage 2. Seeds are spaced 1,000 apart because SB3 seeds the 4 parallel environments' action spaces with seed + 0…3 (and, I believe, their traffic the same way), so consecutive seeds could overlap. Plain and T3 share seeds within each run. Training, validation (600–699) and test (1000–1299) seeds never overlap.
- Purpose: check that the conclusions (override drop, T3 alone vs plain DQN alone) hold across training runs, not just one (Henderson et al., 2018; Agarwal et al., 2021: 3–10 runs typical).
- Script: train_replicate.py (both stages per call; same settings as the original scripts; only seeds and folder names differ).
- Results reported as mean and range across the 3 runs.
- Open question (unverified): DQN.load may reseed the environments with the model's stored stage-1 seed, so the stage-2 seed might not take effect. It affects plain and T3 identically, so the comparison stays fair.

| Run | Plain DQN (stage 1 + 2) | T3 (stage 1 + 2) |
|---|---|---|
| 0 (seeds 10000/20000) | 1.73 + 3.41 = 5.14 h | 1.49 + 3.80 = 5.29 h |
| 1 (seeds 11000/21000) | 2.00 + 5.37 = 7.37 h | 1.03 + 4.11 = 5.14 h |
| 2 (seeds 12000/22000) | | |

- Training times depend mostly on PC load (run 1's plain DQN ran during heavy daytime use), so they do not measure the shield's computational cost.

Run 2 is complete. Here are all three runs:

Run	Plain DQN (stage 1 + 2)	T3 (stage 1 + 2)
0	1.73 + 3.41 = 5.14 h	1.49 + 3.80 = 5.29 h
1	2.00 + 5.37 = 7.37 h	1.03 + 4.11 = 5.14 h
2	0.90 + 3.28 = 4.18 h	0.82 + 3.29 = 4.11 h

Run 2 ran overnight with the PC otherwise idle, and both DQNs took almost the same time (4.18 vs 4.11 h). That fits the point that the other differences came from PC load. Fill in the run-2 row of your notes table.

## Step 8 — Validation results (seeds 600–699; 3 training runs per DQN)

All 32 reproduction checks matched earlier results exactly (script: run_all_validation.py, 5.09 h, results/validation/).

| Agent | Crashes/100 (range over runs) | Distance (m) | Speed (m/s) | Reward | A* changed action |
|---|---|---|---|---|---|
| IDLE | 94 | 521 | 24.44 | 16.95 | – |
| FASTER | 100 | 312 | 28.34 | 9.56 | – |
| RANDOM | 97 | 326 | 24.27 | 10.44 | – |
| A* | 2 | 1,092 | 27.65 | 35.66 | – |
| DQN alone | 27.3 (25–32) | 1,015 | 29.06 | 33.06 | – |
| T1a (Rule A) | 56.0 (47–61) | 721 | 27.00 | 23.61 | 21.7% |
| T1 (Rule B) | 4.0 (4–4) | 1,054 | 27.04 | 34.76 | 30.5% |
| T2 (Q-masking) | 3.7 (3–4) | 1,031 | 26.42 | 34.33 | 36.0% |
| T3 alone | 12.3 (6–20) | 1,044 | 27.70 | 34.22 | – |
| T3 (+A*, Rule B) | 2.0 (1–3) | 1,080 | 27.38 | 35.54 | 3.6% |

### Key paired tests (exact McNemar, same seeds; pooled = 300 paired episodes over 3 runs)
| Comparison | Only A crashed | Only B crashed | p (pooled) | Per-run p |
|---|---|---|---|---|
| DQN alone vs T3 alone | 72 | 27 | < 0.0001 | 0.088, 0.0003, 0.016 |
| DQN alone vs T1 | 80 | 10 | < 0.0001 | all < 0.001 |
| Rule A vs Rule B | 159 | 3 | < 0.0001 | all < 0.0001 |
| T1 vs T3 | 9 | 3 | 0.146 | 0.375, 1.0, 0.625 |
| T2 vs T3 | 8 | 3 | 0.227 | 0.625, 1.0, 0.625 |
| T1 vs T2 | 1 | 0 | 1.0 | all 1.0 |
| A* vs T3 | – | – | – | 1.0 in every run |

### Findings
- All combinations (T1, T2, T3) are far safer than the DQN alone; they are equally safe as each other and as A*.
- Training with the shield makes the DQN itself safer (27.3% → 12.3%; better in all 3 runs; pooled p < 0.0001) and cuts overrides ~9× (30.5% → 3.6%).
- Rule A (1 s check only) is worse than no checker (56% vs 27%); the trap check is essential. Likely cause (unverified): the DQN reaches states with no safe continuation; ~500–560 decisions per run ended in unsafe_now+fallback.
- No combination is faster than A*; the DQN alone remains fastest (29.06 m/s).
- Large variation between training runs (T3 alone 6–20%) confirms the need for replicates (Henderson et al., 2018).

### Limitations / honesty notes
- The replicate runs were decided after run 0's p = 0.088; the number of runs (3) was fixed in advance and all results are reported. The planned test-seed run is the confirmatory check.
- Pooled McNemar treats the 300 paired episodes as independent across runs (an approximation).
- 3 training runs is the low end of common practice (Agarwal et al., 2021: 3–10).