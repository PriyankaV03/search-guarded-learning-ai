"""
main.py - one place to start every step of the project.

    python main.py                 -> shows the list of commands below
    python main.py <command> [...] -> runs that step (extra words are passed on to the script)

Examples:
    python main.py tests                     run all unit tests (no simulator needed)
    python main.py final-test                the final test run on seeds 1000-1299 (takes hours)
    python main.py paired-test results/test/astar.csv results/test/r0_t1.csv
    python main.py demo 1001                 record the demo clips for test seed 1001
    python main.py watch t3 1001             watch T3 drive the demo scenario live in a window

Each command simply runs the script listed next to it, from the project folder,
exactly as if you had typed  python <script>  yourself.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# command: (script, what it does).  Grouped in the order the project was built.
COMMANDS = {
    # 1. Explore the environment
    "smoke-test":        ("scripts/01_explore_env/smoke_test.py",        "Open highway-fast-v0 in a window for 10 steps (checks the install)"),
    "explore":           ("scripts/01_explore_env/explore.py",           "Drive one episode with a simple policy in a window"),
    "baselines":         ("src/evaluate.py",                             "Run IDLE, FASTER, RANDOM on 100 episodes -> results/*.csv"),
    # 2. A* planner
    "check-prediction":  ("scripts/02_astar/check_prediction.py",        "Measure the constant-speed prediction error at 1-4 s"),
    "validate-successor":("scripts/02_astar/validate_successor.py",      "Compare A*'s 1 s car model with the real simulator"),
    "astar":             ("scripts/02_astar/run_astar.py",               "Evaluate A* alone on the validation seeds"),
    "diagnose-crashes":  ("scripts/02_astar/diagnose_crashes.py",        "Replay crashed episodes and record what happened"),
    "measure-gaps":      ("scripts/02_astar/measure_gaps.py",            "Measure real gaps and check them against RSS"),
    # 3. Train the DQNs
    "train-dqn":         ("scripts/03_train/train_dqn.py",               "Plain DQN, run 0, stage 1 (50k steps)"),
    "continue-dqn":      ("scripts/03_train/continue_train_dqn.py",      "Plain DQN, run 0, stage 2 (+200k steps)"),
    "train-t3-stage1":   ("scripts/03_train/train_t3_stage1.py",         "Shield-trained DQN (T3), run 0, stage 1 (50k)"),
    "train-t3":          ("scripts/03_train/train_t3.py",                "Shield-trained DQN (T3), run 0, stage 2 (+200k)"),
    "train-replicate":   ("scripts/03_train/train_replicate.py",         "Runs 1 and 2: e.g.  train-replicate plain 1  or  train-replicate t3 2"),
    "training-logs":     ("scripts/03_train/read_training_logs.py",      "Summarize the training log files"),
    # 4. Development evaluations (validation seeds 600-699)
    "eval-replicates":   ("scripts/04_dev_evaluations/eval_replicates.py", "Evaluate training runs 0-2 with and without A*"),
    # 5. Final results
    "all-validation":    ("scripts/05_final_results/run_all_validation.py", "Every evaluation on validation seeds 600-699 + statistics"),
    "final-test":        ("scripts/05_final_results/run_final_test.py",     "The final test run on seeds 1000-1299 + statistics"),
    "paired-test":       ("scripts/05_final_results/paired_test.py",        "Exact McNemar test between two result files"),
    "speed-test":        ("scripts/05_final_results/analyze_speed.py",      "Paired speed test vs A* (add results/test for the test seeds)"),
    "demo":              ("scripts/05_final_results/demo.py",               "Record the demo GIFs and still frames"),
    "watch":             ("scripts/05_final_results/watch_agent.py",        "Watch one agent drive live: watch t3 1001  (astar, dqn, t1, t1a, t2, t3, t3alone)"),
}


def run_tests():
    folder = os.path.join(ROOT, "tests")
    failed = []
    for name in sorted(f for f in os.listdir(folder) if f.startswith("test_") and f.endswith(".py")):
        print(f"\n===== {name} =====", flush=True)
        if subprocess.call([sys.executable, os.path.join(folder, name)], cwd=ROOT) != 0:
            failed.append(name)
    print("\nAll tests passed." if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


def show_menu():
    print(__doc__)
    print("Commands:")
    print(f"  {'tests':20s} Run every file in tests/ (unit tests of A*, the checker and Q-masking)")
    for name, (script, what) in COMMANDS.items():
        print(f"  {name:20s} {what}")
    print("\nOther scripts (one-off checks) are run directly, e.g.  python scripts/01_explore_env/check_ego.py")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        show_menu()
        sys.exit(0)
    command, extra = sys.argv[1], sys.argv[2:]
    if command == "tests":
        sys.exit(run_tests())
    if command not in COMMANDS:
        print(f"Unknown command: {command}\n")
        show_menu()
        sys.exit(1)
    script = os.path.join(ROOT, COMMANDS[command][0])
    sys.exit(subprocess.call([sys.executable, script, *extra], cwd=ROOT))
