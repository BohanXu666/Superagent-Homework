"""Aggregate validation-only evidence, costs, failures and example pointers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from superagent.util import dump


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT / "runs/experiments"))
    parser.add_argument("--out", default=str(ROOT / "docs/experiment-results.json"))
    args = parser.parse_args()
    rows = []
    for folder in sorted(Path(args.root).iterdir()):
        if not folder.is_dir():
            continue
        summary_path = folder / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"status": "running_or_interrupted"}
        provenance_path = folder / "provenance.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
        journal_path = folder / "journal.json"
        nodes = json.loads(journal_path.read_text(encoding="utf-8")) if journal_path.exists() else []
        calls_path = folder / "logs/model_calls.jsonl"
        calls = [json.loads(l) for l in calls_path.read_text(encoding="utf-8").splitlines() if l.strip()] if calls_path.exists() else []
        interrupted = json.loads((folder / "interruption.json").read_text(encoding="utf-8")).get("pending_calls", []) if (folder / "interruption.json").exists() else []
        failures = Counter()
        for node in nodes:
            if node["status"] != "success":
                error = node.get("error", "")
                category = next((k for k in ["Duplicate", "import is not permitted", "truncated", "serialize", "Probability", "shape", "timeout"] if k.lower() in error.lower()), "other")
                failures[category] += 1
        rows.append({"run": folder.name, **summary, "strategy": provenance.get("config", {}).get("strategy"),
                     "training_hash": provenance.get("training_hash"), "failure_categories": dict(failures),
                     "input_tokens": sum(c.get("input_tokens") or 0 for c in calls),
                     "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
                     "resolved_cost_rmb": sum(c.get("cost_rmb") or 0 for c in calls),
                     "unresolved_requests": sum(c.get("cost_rmb") is None for c in calls) + len(interrupted),
                     "examples": str(folder / "confirmation" / summary.get("selected_candidate", "") / "diagnostics.json")})
    report = {"scope": "development validation results only; no course test scores", "runs": rows,
              "total_resolved_cost_rmb": sum(r["resolved_cost_rmb"] for r in rows),
              "unresolved_requests": sum(r["unresolved_requests"] for r in rows)}
    dump(args.out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
