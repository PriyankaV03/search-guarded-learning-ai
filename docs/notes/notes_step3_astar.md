# CIS 579 – Step 3 write-up (prediction model + ego model)

Covers Step 3 only (3.2 done, 3.3 preparation). A → `notes.md`, B → report, C → references.
All numbers come from runs on 2026-11-24.

---

## A. For `notes.md`

### Step 3.2 – Predicting other vehicles (done)

- **Model:** constant speed and lane, `pos(t) = pos(0) + speed × t` (`predict_other_vehicles`).
- **Code checks passed** (count, t = 0, lane, copies); each assert was also shown to fail on a deliberate bug.
- **Measurement:** validation seeds 600–609, cars within ±100 m (`check_prediction.py`).
  Seed 1000 (development) gave similar numbers: 0.77 m at 1 s, 4.52 m at 3 s.

| t | mean abs error IDLE / FASTER / RANDOM | max abs error | lane changed (IDLE) |
|---|---|---|---|
| 1 s | 0.67 / 0.67 / 0.67 m | 2.84 m | 8% |
| 2 s | 2.13 / 2.04 / 2.13 m | 7.77 m | 10% |
| 3 s | 4.00 / 4.14 / 4.01 m | 11.80 m | 10% |
| 4 s | 6.03 / 6.20 / 5.58 m | 16.89 m | 9% |

IDLE: 40 car observations at 1–3 s, 32 at 4 s. Under other policies, 24–40 (episodes ended early: 2 / 3 / 4).

- **Findings:** error grows faster than time (about 6× from 1 s to 3 s). It is one-directional: cars
  end up behind the prediction, so the **gap to a car ahead is overestimated** (unsafe). The ego
  policy barely matters.
- **Decision:** replan every step; trust the prediction about 1 s ahead; for longer horizons, use a gap
  margin to the car ahead that grows with time (about 3 / 8 / 12 m at 1 / 2 / 3 s, from the max errors).
- **Limits:** 10 episodes, not independent; repeat with A* driving in Step 4.2.

### Step 3.3 preparation – Our own car (measured, `check_ego.py`, seed 600)

- LENGTH 5.0 m, WIDTH 2.0 m, target speeds [20, 25, 30] m/s, lane width 4 m (y = 0, 4, 8).
  LEFT lowers the lane number.
- FASTER / SLOWER: `speed_index` changes at once; speed is 29.15 / 20.85 after 1 s and settles in about 3 s.
- LEFT / RIGHT: the lane number switches within 1 s, but the move is about 85% done (y = 0.59 of 4 m).
- Speed stayed within 20–30 m/s → h = distance ÷ 30 is admissible.
- **Ego model:** distance in 1 s = (current speed + target speed) ÷ 2, then speed = target.
  Matches within 0.01 m per step for speed changes, 0.26 m for a lane change, 0.5 m over 3 s.
- **Proposed `successor()`:** speed_index ±1 (clip 0–2); lane ±1 (clip 0–3); the distance rule above;
  during a lane change, check both lanes; apply the gap margin to the car ahead.
- **To check:** clipping at the edges (rerun with SEED = 1000, ego starts in lane 0).

**Reminder:** `successor` = RESULT(s, a) + step cost and builds the tree; `h` only orders the frontier.

**GenAI log (2026-11-24):** slide review, novelty/literature search, skeletons for the Step 3.2
checks, `compare`, `check_prediction.py`, `check_ego.py`, result interpretation, references.
Code written and run by me.

---

## B. Report text (adapt in your own words)

**Prediction of other vehicles.** The A* planner predicts each vehicle within ±100 m with a
constant-speed, constant-lane model. On 10 validation seeds, mean position error was 0.67 m at 1 s,
2.13 m at 2 s and 4.00 m at 3 s (maximum 2.84, 7.77 and 11.80 m). The error was one-directional
(vehicles ended up behind their predicted positions, so the gap to a vehicle ahead is
overestimated) and nearly unchanged when the ego drove IDLE, FASTER or RANDOM. We therefore replan
every step and add a gap margin to the vehicle ahead that grows with the planning horizon.

**Ego transition model.** RESULT(s, a) [1] predicts the ego vehicle 1 s ahead for each meta-action,
similar in spirit to motion-primitive expansion in Hybrid A* [3] but at the lane level. Using the
average of the current and target speed as the distance per second matched the simulator within
0.5 m over 3 s. Because the ego speed never exceeded 30 m/s, h(n) = remaining distance ÷ 30 m/s is
admissible [2]. During a lane change, both lanes are checked for collisions.

**Related work.** Overriding a learned policy's unsafe actions is known as shielding [4], and
related safety checks have been combined with deep Q-learning for highway driving [5] and computed
for the highway-env simulator [6]. Building on this idea, this project uses an A* planner that
replans every step as the safety check, and provides a controlled comparison of A*, DQN and the
A*-guarded DQN on the same 100 test episodes of highway-env [7], including how often A* overrides
the DQN and whether those overrides prevent crashes.

> Before submitting: open each source and confirm your sentence matches what it says.

---

## C. References

[1] S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2020.
    (Use the edition your course uses.)

[2] P. E. Hart, N. J. Nilsson and B. Raphael, "A Formal Basis for the Heuristic Determination of
    Minimum Cost Paths," *IEEE Trans. Systems Science and Cybernetics*, 4(2):100–107, 1968.
    doi:10.1109/TSSC.1968.300136. https://ieeexplore.ieee.org/document/4082128

[3] D. Dolgov, S. Thrun, M. Montemerlo and J. Diebel, "Practical Search Techniques in Path Planning
    for Autonomous Driving," AAAI 2008 Workshop (WS-08-10).
    https://cdn.aaai.org/Workshops/2008/WS-08-10/WS08-10-006.pdf

[4] M. Alshiekh, R. Bloem, R. Ehlers, B. Könighofer, S. Niekum and U. Topcu, "Safe Reinforcement
    Learning via Shielding," *Proc. AAAI*, vol. 32, 2018. doi:10.1609/aaai.v32i1.11797.
    https://ojs.aaai.org/index.php/AAAI/article/view/11797

[5] A. Baheri, S. Nageshrao, H. E. Tseng, I. Kolmanovsky, A. Girard and D. Filev, "Deep
    Reinforcement Learning with Enhanced Safety for Autonomous Highway Driving," arXiv:1910.12905,
    2019. https://arxiv.org/abs/1910.12905

[6] S. Rieder, S. Pranger, D. Chakraborty, J. Křetínský and B. Könighofer, "Explainably Safe
    Reinforcement Learning," arXiv:2606.04634, 2026. https://arxiv.org/abs/2606.04634

[7] E. Leurent, "An Environment for Autonomous Driving Decision-Making," GitHub, 2018.
    https://github.com/eleurent/highway-env (docs: https://highway-env.farama.org)