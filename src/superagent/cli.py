"""Unified entry point; test evaluation is deliberately a separate command."""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from superagent.controller.orchestrator import run_agent
from superagent.data.task import Task
from superagent.finalization.predictor import evaluate_test, predict_features
from superagent.llm.client import ModelClient
from superagent.tracking.run_logger import RunLogger
from superagent.util import load_env


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Autonomous classification engineering agent")
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run")
    run.add_argument("--task", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    run.add_argument("--offline", action="store_true", help="Deterministic plumbing control; NOT an LLM experiment")
    run.add_argument("--steps", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--strategy", choices=["aide", "evidence"])
    run.add_argument("--model")
    test = subs.add_parser("evaluate-test")
    test.add_argument("--task", required=True)
    test.add_argument("--run", required=True)
    predict = subs.add_parser("predict")
    predict.add_argument("--run", required=True)
    predict.add_argument("--input", required=True, help="Feature-only CSV")
    predict.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "run":
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        for name in ["seed", "strategy", "model"]:
            if getattr(args, name) is not None:
                config[name] = getattr(args, name)
        if args.steps is not None:
            config["max_steps"] = args.steps
        if config["max_steps"] < 0 or not 0 < config["search_fraction"] < 1 or config["shortlist_size"] < 1:
            raise ValueError("Invalid step, split or shortlist configuration")
        load_env(ROOT / ".env")
        out = Path(args.out)
        if out.exists() and any(out.iterdir()):
            raise ValueError("Output directory already contains a run")
        client = None
        if not args.offline:
            price_config = yaml.safe_load((ROOT / config["pricing_file"]).read_text(encoding="utf-8"))
            price = price_config["models"][config["model"]]
            if not price.get("historical_verification", "").startswith("official_dated"):
                raise ValueError("Historical official pricing has not been verified for this model")
            client = ModelClient(config, price, out.resolve(), RunLogger(out))
        # Logger initializes logs/; run_agent's empty-directory check permits only this empty directory.
        result = run_agent(Task.read(args.task), config, out, client)
    elif args.command == "evaluate-test":
        result = evaluate_test(Task.read(args.task), args.run)
    else:
        output = predict_features(args.run, pd.read_csv(args.input))
        pd.DataFrame({"prediction": output["labels"]}).to_csv(args.output, index=False)
        result = {"rows": len(output["labels"]), "output": args.output}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

