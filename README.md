# Search-Guarded Learning for Self-Driving Cars (CIS 579, Fall 2026)

A DQN driver on highway-env (`highway-v0`), guarded by an A* safety check, compared with A* alone,
the DQN alone and three simple baselines. Three ways of combining them: T1 (override), T2 (Q-masking)
and T3 (DQN trained with the check, then driving with it).

## Start here

```
python main.py            # list every command
python main.py tests      # run all unit tests (fast, no simulator window)
python main.py watch t3 1001   # watch an agent drive live (astar, dqn, t1, t2, t3, ...)
```

Run everything from this folder, inside the project's `.venv`. The six DQNs used in the final results are `models/dqn_v0_250k*/final.zip` (plain) and `models/dqn_t3_250k*/final.zip` (shield-trained).

## Folders

| Folder | What is in it |
|---|---|
| `src/` | The core code every script imports: A* planner, the A* checker (T1/T2), the training shield (T3), the evaluation harness |
| `scripts/01_explore_env/` | First look at highway-env and its settings |
| `scripts/02_astar/` | Building and checking the A* planner |
| `scripts/03_train/` | Training the plain DQN and the shield-trained DQN (3 runs each) |
| `scripts/04_dev_evaluations/` | Single evaluations used while developing (validation seeds 600-699) |
| `scripts/05_final_results/` | The validation run, the final test run, statistics and the demo |
| `tests/` | Unit tests of A*, the collision check, the checker and Q-masking |
| `models/` | Trained DQNs (`dqn_v0_*` = plain, `dqn_t3_*` = shield-trained; `_r1`, `_r2` = runs 1 and 2) |
| `logs/` | Training logs (rewards per episode, shield overrides) |
| `results/` | All results; `results/test/` = final test, `results/validation/` = validation, `results/demo/` = GIFs |
| `docs/notes/` | Development notes, version list and bug notes |

## Order the project was run in

1. `smoke-test`, `explore`, `baselines`
2. `check-prediction`, `validate-successor`, `astar`, `diagnose-crashes`
3. `train-dqn` -> `continue-dqn`; `train-t3-stage1` -> `train-t3`; `train-replicate plain|t3 1|2`
4. `all-validation` (seeds 600-699)
5. `final-test` (seeds 1000-1299), then `speed-test results/test`, `paired-test`, `demo`

## Requirements

Python 3.14 (the models were trained with Python 3.14.6, Stable-Baselines3 2.9.2 and PyTorch 2.15.0, CPU). Install with `pip install -r requirements.txt`.
`requirements-lock.txt` lists the exact version of every installed package (from `python -m pip freeze`).
