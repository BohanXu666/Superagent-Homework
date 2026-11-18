"""Run a predeclared matrix without changing the agent between tasks."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--tasks", nargs="+", default=["numeric_binary", "small_multiclass", "mixed_missing", "synthetic_text", "digits_image"])
    parser.add_argument("--strategies", nargs="+", default=["aide", "evidence"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--config", default=str(ROOT / "configs/reliable.yaml"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for task in args.tasks:
        for strategy in args.strategies:
            for seed in args.seeds:
                out = ROOT / "runs/experiments" / f"{args.tag}-{task}-{strategy}-{seed}"
                command = [sys.executable, "-m", "superagent", "run", "--task", str(ROOT / f"data/development/{task}/task.yaml"),
                           "--out", str(out), "--config", args.config,
                           "--strategy", strategy, "--seed", str(seed), "--steps", str(args.steps)]
                if args.offline:
                    command.append("--offline")
                print(json.dumps({"task": task, "strategy": strategy, "seed": seed, "command": command}), flush=True)
                process = subprocess.run(command, cwd=ROOT)
                print(json.dumps({"run": str(out), "exit_code": process.returncode}), flush=True)


if __name__ == "__main__":
    main()
